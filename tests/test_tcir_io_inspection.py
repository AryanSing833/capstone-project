"""Tests for src/preprocessing/tcir_io_inspection.py on small synthetic files."""
import io
import json
import pickle

import h5py
import numpy as np
import pandas as pd
import pytest

from src.preprocessing import tcir_io_inspection as ti


def _write_tcir(path, info_rows, images):
    """Mimic the pandas 'fixed' layout used by TCIR: numeric block + pickled string block."""
    num = np.array([[r["lon"], r["lat"], r["Vmax"], r["R35_4qAVG"], r["MSLP"]] for r in info_rows], float)
    strs = np.array([[r["data_set"], r["ID"], r["time"]] for r in info_rows], dtype=object)
    with h5py.File(path, "w") as f:
        g = f.create_group("info")
        g["axis0"] = np.array([b"data_set", b"ID", b"lon", b"lat", b"time", b"Vmax", b"R35_4qAVG", b"MSLP"])
        g["axis1"] = np.arange(len(info_rows), dtype=np.int64)
        g["block0_items"] = np.array([b"lon", b"lat", b"Vmax", b"R35_4qAVG", b"MSLP"])
        g["block0_values"] = num
        g["block1_items"] = np.array([b"data_set", b"ID", b"time"])
        ds = g.create_dataset("block1_values", (1,), dtype=h5py.vlen_dtype(np.uint8))
        # Protocol 3 pickles bytes natively. Under Python 3, protocol 2 would route numpy's
        # reconstruct bytes through _codecs.encode, which the numpy-only unpickler blocks
        # (correctly). The real TCIR file is a Python 2 protocol-2 pickle that uses no such call.
        ds[0] = np.frombuffer(pickle.dumps(strs, protocol=3), np.uint8)
        f["matrix"] = images


def _rows():
    rows = []
    for k, h in enumerate((0, 3, 6)):
        rows.append(dict(data_set="IO", ID="200701I", time=f"20070601{h:02d}", lon=88.0 + 0.1 * k,
                         lat=15.0, Vmax=30.0 + 5 * k, R35_4qAVG=0.0, MSLP=1000.0 - k))
    rows.append(dict(data_set="IO", ID="200702I", time="2007060300", lon=65.0, lat=18.0,
                     Vmax=50.0, R35_4qAVG=40.0, MSLP=990.0))
    rows.append(dict(data_set="SH", ID="200701S", time="2007010100", lon=200.0, lat=-15.0,
                     Vmax=40.0, R35_4qAVG=10.0, MSLP=995.0))
    return rows


def _images(n, h=9):
    rng = np.random.default_rng(0)
    X = rng.integers(0, 256, size=(n, h, h, 4)).astype(np.float32)
    X[1, :, :, 2] = np.nan          # one unavailable channel
    X[2, 0, 0, 3] = np.inf          # one partial channel
    return X


def _ibtracs(path):
    hdr = ["SID", "NAME", "BASIN", "SUBBASIN", "WMO_AGENCY", "USA_ATCF_ID", "TRACK_TYPE", "ISO_TIME",
           "LAT", "LON", "WMO_WIND", "USA_WIND", "USA_PRES", "DIST2LAND"]
    rows = [["2007152N15088", "AAA", "NI", "BB", "newdelhi", "IO012007", "main",
             f"2007-06-01 {h:02d}:00:00", "15.0", f"{88.0 + 0.1 * k:.1f}", "", f"{30 + 5 * k}", "", "300"]
            for k, h in enumerate((0, 3, 6))]
    rows.append(["2007154N18065", "BBB", "NI", "AS", "newdelhi", "IO022007", "main",
                 "2007-06-03 00:00:00", "18.2", "65.0", "45", "55", "", "500"])
    pd.DataFrame([hdr[:0] or [" "] * len(hdr)] + rows, columns=hdr).to_csv(path, index=False)


def _imd(path):
    pd.DataFrame({"storm_id": ["2007_1.0_AAA"], "year": [2007], "basin": ["BOB"], "name": ["AAA"],
                  "timestamp": ["2007-06-01 03:00:00"], "latitude": [15.1], "longitude": [88.1],
                  "wind_kt": [30.0], "pressure_hpa": [None], "grade": ["DD"]}).to_csv(path, index=False)


def _local(tmp_path):
    imgs = tmp_path / "local.h5"
    with h5py.File(imgs, "w") as f:
        f["Images"] = np.random.default_rng(1).integers(0, 256, size=(4, 8, 8, 4)).astype(np.float32)
    lab = np.array([["WPAC", "200301W", 130.0, 15.0, f"20030101{h:02d}", 30 + h, 0, 1000] for h in (0, 3, 6, 9)],
                   dtype=object)
    lp = tmp_path / "local.npy"
    np.save(lp, lab, allow_pickle=True)
    return imgs, lp


@pytest.fixture
def env(tmp_path):
    rows = _rows()
    h5 = tmp_path / "tcir.h5"
    _write_tcir(h5, rows, _images(len(rows)))
    ib, imd = tmp_path / "ib.csv", tmp_path / "imd.csv"
    _ibtracs(ib)
    _imd(imd)
    li, ll = _local(tmp_path)
    return dict(h5=h5, ib=ib, imd=imd, li=li, ll=ll, out=tmp_path / "out", rows=rows)


def _run(env, **kw):
    return ti.run(tcir_h5=env["h5"], archive=None, ibtracs=env["ib"], imd=env["imd"], nio_storms=None,
                  local_images=env["li"], local_labels=env["ll"], out_dir=env["out"], batch=2,
                  log=lambda m: None, **kw)


def test_read_info_roundtrip(env):
    with h5py.File(env["h5"], "r") as f:
        df = ti.read_info(f)
    assert list(df.columns) == ["data_set", "ID", "lon", "lat", "time", "Vmax", "R35_4qAVG", "MSLP"]
    assert len(df) == len(env["rows"])
    assert df["ID"].iloc[3] == "200702I" and df["Vmax"].iloc[3] == 50.0


def test_read_info_blocks_non_numpy_pickle(tmp_path):
    p = tmp_path / "evil.h5"
    with h5py.File(p, "w") as f:
        g = f.create_group("info")
        g["axis0"] = np.array([b"a"])
        g["axis1"] = np.arange(1)
        g["block0_items"] = np.array([b"a"])
        ds = g.create_dataset("block0_values", (1,), dtype=h5py.vlen_dtype(np.uint8))
        ds[0] = np.frombuffer(pickle.dumps(io.StringIO("x"), protocol=2), np.uint8)
    with h5py.File(p, "r") as f, pytest.raises(pickle.UnpicklingError):
        ti.read_info(f)


def test_expected_atcf_and_lon():
    assert ti.expected_atcf("200501I") == "IO012005"
    assert ti.expected_atcf("200501S") == ""
    assert np.allclose(ti.lon180([200.0, 88.0, 360.0]), [-160.0, 88.0, 0.0])


def test_centre_window_is_slice_not_resample():
    s = ti.centre_window(201)
    assert (s.start, s.stop) == (36, 164) and s.stop - s.start == 128
    assert ti.centre_window(128) == slice(0, 128)


def test_run_outputs_and_inputs_unchanged(env):
    before = env["h5"].read_bytes()
    s = _run(env)
    assert env["h5"].read_bytes() == before
    assert s["inputs_unchanged"] is True
    assert s["samples"] == 5 and s["image_dimensions"] == [9, 9] and s["channels"] == 4
    q = s["quality"]
    assert q["frames_with_any_non_ok_channel"] == 2
    assert q["per_data_set_channel_status"]["IO"][2] == {0: 3, 2: 1}
    assert q["per_data_set_channel_status"]["IO"][3] == {0: 3, 1: 1}
    n = s["nio_verification"]
    assert n["frames"] == 4 and n["storms"] == 2
    assert n["frames_by_region"] == {"Bay of Bengal": 3, "Arabian Sea": 1}
    assert n["storms_atcf_agree"] == 2
    assert n["frames_matched_imd"] == 1
    st = pd.read_csv(env["out"] / ti.STORMS_NAME, dtype=str)
    assert set(st["tcir_id"]) == {"200701I", "200702I", "200701S"}  # all storms kept, nothing dropped
    fr = pd.read_csv(env["out"] / ti.FRAMES_NAME)
    assert len(fr) == 4
    assert fr.loc[fr.tcir_id == "200701I", "vmax_minus_usa_wind"].eq(0).all()
    assert fr.loc[fr.tcir_id == "200702I", "vmax_minus_usa_wind"].iloc[0] == -5
    ch = pd.read_csv(env["out"] / ti.CHANNELS_NAME)
    assert {"TCIR-CPAC_IO_SH", "local_cyclone_images_unique"} <= set(ch["dataset"])
    js = json.loads((env["out"] / ti.SUMMARY_NAME).read_text())
    assert js["documented_channel_order_tcir_readme"] == ["IR1", "WV", "VIS", "PMW"]
    assert js["channel_names_stored_in_file"] is False


def test_unmatched_left_empty(env, tmp_path):
    ib = tmp_path / "ib_empty.csv"
    pd.read_csv(env["ib"]).iloc[:1].to_csv(ib, index=False)  # units row only, no fixes
    env = {**env, "ib": ib}
    s = _run(env)
    assert s["nio_verification"]["frames_matched_ibtracs"] == 0
    fr = pd.read_csv(env["out"] / ti.FRAMES_NAME, dtype=str, keep_default_na=False)
    assert (fr["ibtracs_sid"] == "").all() and (fr["region"] == "Unmatched").all()


def test_refuses_overwrite(env):
    _run(env)
    with pytest.raises(FileExistsError):
        _run(env)
    _run(env, force=True)
