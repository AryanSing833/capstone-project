"""Tests for src/preprocessing/tcir_atln_stream.py on small synthetic archives."""
import gzip
import io
import json
import pickle
import tarfile

import h5py
import numpy as np
import pandas as pd
import pytest

from src.preprocessing import tcir_atln_stream as ts

MEMBER = ts.MEMBER


def _rows():
    rows = []
    for k, h in enumerate((0, 3, 6, 9)):
        rows.append(dict(data_set="WPAC", ID="200301W", time=f"20030101{h:02d}", lon=130.0 + 0.1 * k,
                         lat=15.0, Vmax=30.0 + 5 * k, R35_4qAVG=0.0, MSLP=1000.0 - k))
    rows.append(dict(data_set="ATLN", ID="200302L", time="2003060100", lon=290.0, lat=25.0,
                     Vmax=50.0, R35_4qAVG=40.0, MSLP=990.0))
    rows.append(dict(data_set="EPAC", ID="200301E", time="2003070112", lon=250.0, lat=14.0,
                     Vmax=65.0, R35_4qAVG=60.0, MSLP=980.0))
    return rows


def _images(n, h=9):
    return np.random.default_rng(0).normal(250, 20, size=(n, h, h, 4)).astype(np.float32)


def _write_tcir_h5(path, rows, images):
    """TCIR layout: contiguous /matrix plus pandas 'fixed' /info with a pickled string block."""
    num = np.array([[r["lon"], r["lat"], r["Vmax"], r["R35_4qAVG"], r["MSLP"]] for r in rows], float)
    strs = np.array([[r["data_set"], r["ID"], r["time"]] for r in rows], dtype=object)
    with h5py.File(path, "w") as f:
        f["matrix"] = images
        g = f.create_group("info")
        g["axis0"] = np.array([b"data_set", b"ID", b"lon", b"lat", b"time", b"Vmax", b"R35_4qAVG", b"MSLP"])
        g["axis1"] = np.arange(len(rows), dtype=np.int64)
        g["block0_items"] = np.array([b"lon", b"lat", b"Vmax", b"R35_4qAVG", b"MSLP"])
        g["block0_values"] = num
        g["block1_items"] = np.array([b"data_set", b"ID", b"time"])
        ds = g.create_dataset("block1_values", (1,), dtype=h5py.vlen_dtype(np.uint8))
        # protocol 3: see the note in tests/test_tcir_io_inspection.py
        ds[0] = np.frombuffer(pickle.dumps(strs, protocol=3), np.uint8)


def _archive(tmp_path, rows, images, member=MEMBER):
    h5 = tmp_path / "src" / member
    h5.parent.mkdir()
    _write_tcir_h5(h5, rows, images)
    arc = tmp_path / "archive" / (member + ".tar.gz")
    arc.parent.mkdir()
    # GNU format, like the real archive: its first 512-byte header is the regular member itself.
    # Python's default PAX format would put an extended header ('x') first, which the streamer refuses.
    with tarfile.open(arc, "w:gz", format=tarfile.GNU_FORMAT) as tar:
        tar.add(h5, arcname=member)
    return arc, h5


def _local(tmp_path):
    lab = np.array([
        ["WPAC", "200301W", 130.0, 15.0, "2003010100", 30.0, 0.0, 1000.0],
        ["WPAC", "200301W", 130.2, 15.0, "2003010106", 40.0, 0.0, 998.0],
        ["ATLN", "200302L", -70.0, 25.0, "2003060100", 50.0, 40.0, 990.0],
        ["EPAC", "200399E", -110.0, 14.0, "2003070112", 65.0, 60.0, 980.0],  # no TCIR row
    ], dtype=object)
    lp = tmp_path / "local.npy"
    np.save(lp, lab, allow_pickle=True)  # synthetic fixture only
    imgs = tmp_path / "local.h5"
    with h5py.File(imgs, "w") as f:
        f["Images"] = np.zeros((4, 8, 8, 4), np.float32)
        f["original_index"] = np.array([0, 2, 5, 9], np.int64)
    return lp, imgs


def test_stream_member_integrity_and_bytes(tmp_path):
    arc, h5 = _archive(tmp_path, _rows(), _images(6))
    got = bytearray()
    res = ts.stream_member(arc, lambda o, d: got.extend(d) if o == len(got) else pytest.fail("gap"),
                           block=997, log=lambda *_: None)
    assert bytes(got) == h5.read_bytes()
    assert res["tar_member"]["name"] == MEMBER and res["tar_member"]["size"] == h5.stat().st_size
    assert res["tar_end_of_archive_zero_blocks"] and res["gzip_trailer_valid"]
    import hashlib
    assert res["archive_sha256"] == hashlib.sha256(arc.read_bytes()).hexdigest()


def test_stream_member_rejects_truncated_and_wrong_member(tmp_path):
    arc, _ = _archive(tmp_path, _rows(), _images(6))
    cut = tmp_path / "cut.tar.gz"
    cut.write_bytes(arc.read_bytes()[:-40])
    with pytest.raises(ValueError):
        ts.stream_member(cut, lambda o, d: None, log=lambda *_: None)
    with pytest.raises(ValueError, match="unexpected tar member"):
        ts.stream_member(arc, lambda o, d: None, expected_member="other.h5", log=lambda *_: None)


def test_sparse_member_refuses_unbuffered_reads():
    sm = ts.SparseMember(100, [(0, b"a" * 10), (90, b"z" * 10)])
    assert sm.read(10) == b"a" * 10
    sm.seek(92)
    assert sm.read(8) == b"z" * 8
    sm.seek(40)
    with pytest.raises(OSError):
        sm.read(5)
    assert sm.refused == [(40, 5)]


def test_head_tail_keeps_head_and_tail():
    ht = ts.HeadTail(head=5, tail=6)
    data = bytes(range(30))
    for i in range(0, 30, 4):
        ht(i, memoryview(data[i:i + 4]))
    (h0, head), (t0, tail) = ht.regions()
    assert h0 == 0 and head == data[:5]
    assert len(tail) >= 6 and tail == data[t0:] and data.endswith(tail)


def test_index_and_extract_end_to_end(tmp_path):
    rows, X = _rows(), _images(6)
    arc, _ = _archive(tmp_path, rows, X)
    lp, imgs = _local(tmp_path)
    out = tmp_path / "out"
    before = {p: p.read_bytes() for p in (arc, lp, imgs)}

    res = ts.run_index(arc, lp, imgs, out, block=1000, log=lambda *_: None)
    assert res["inputs_unchanged"] is True
    assert res["sparse_reads_refused"] == []
    assert res["matrix"]["shape"] == [6, 9, 9, 4] and res["matrix"]["contiguous_unfiltered"]
    m = res["match"]
    assert (m["local_samples"], m["matched"], m["unmatched"]) == (4, 3, 1)
    assert m["unmatched_by_basin"] == {"EPAC": 1} and m["basin_equals_data_set"] == 3
    assert m["label_agreement"]["Vmax"]["exact"] == 3
    assert m["label_agreement"]["lon"]["abs_le_0p05"] == 3   # 0-360 vs -180..180 handled

    mt = pd.read_csv(out / ts.MATCH_NAME, dtype={"local_id": str, "local_time": str})
    assert mt["tcir_row"].tolist()[:3] == [0, 2, 4] and pd.isna(mt["tcir_row"].iloc[3])
    assert pd.isna(mt["tcir_Vmax"].iloc[3]) and pd.isna(mt["tcir_data_set"].iloc[3])  # left empty
    assert mt["original_index"].tolist() == [0, 2, 5, 9]
    assert len(pd.read_csv(out / ts.INFO_NAME)) == 6

    cache = tmp_path / "cache" / "matched.h5"
    ex = ts.run_extract(arc, out, cache, block=700, log=lambda *_: None)
    assert ex["frames"] == 3 and ex["archive_unchanged"]
    with h5py.File(cache, "r") as f:
        assert f["tcir_row"][()].tolist() == [0, 2, 4]
        assert f["matrix"][()].tobytes() == X[[0, 2, 4]].tobytes()   # byte-identical
    assert {p: p.read_bytes() for p in (arc, lp, imgs)} == before


def test_index_with_small_head_reads_metadata_from_tail(tmp_path):
    rows, X = _rows(), _images(6, h=31)          # matrix ~92 KB, info written after it
    arc, h5 = _archive(tmp_path, rows, X)
    with h5py.File(h5, "r") as f:
        moff = f["matrix"].id.get_offset()
    lp, imgs = _local(tmp_path)
    res = ts.run_index(arc, lp, imgs, tmp_path / "out", head=moff, tail=h5.stat().st_size - moff - 40000,
                       block=4096, log=lambda *_: None)
    assert res["match"]["matched"] == 3 and res["sparse_reads_refused"] == []


def test_refuses_overwrite(tmp_path):
    arc, _ = _archive(tmp_path, _rows(), _images(6))
    lp, imgs = _local(tmp_path)
    out = tmp_path / "out"
    ts.run_index(arc, lp, imgs, out, log=lambda *_: None)
    with pytest.raises(FileExistsError):
        ts.run_index(arc, lp, imgs, out, log=lambda *_: None)
    ts.run_index(arc, lp, imgs, out, force=True, log=lambda *_: None)
    cache = tmp_path / "c.h5"
    ts.run_extract(arc, out, cache, log=lambda *_: None)
    with pytest.raises(FileExistsError):
        ts.run_extract(arc, out, cache, log=lambda *_: None)
