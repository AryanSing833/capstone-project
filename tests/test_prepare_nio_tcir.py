"""Tests for src/preprocessing/prepare_nio_tcir.py (added 2026-11-27). Synthetic data only."""
import h5py
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("cv2")
from src.preprocessing import prepare_nio_tcir as pn  # noqa: E402
from src.preprocessing import tcir_resize_pipeline as rp  # noqa: E402

FILL = np.float32(9.96921e36)


def _info():
    rows = []
    # 2 SH rows first (must be excluded), then IO storms in 5 seasons, 4 frames each at 6 h
    for k in range(2):
        rows.append(dict(data_set="SH", ID="200301S", lon=150.0, lat=-15.0, time=f"20030101{6 * k:02d}",
                         Vmax=30.0, R35_4qAVG=0.0, MSLP=1000.0))
    for y in range(2003, 2008):
        sid = f"{y}01I"
        for t in range(5):
            rows.append(dict(data_set="IO", ID=sid, lon=85.0 + 0.2 * t + (y - 2003), lat=12.0 + 0.1 * t,
                             time=f"{y}0501{6 * t:02d}" if t < 4 else f"{y}050200",
                             Vmax=30.0 + (8.0 * t if y == 2004 else 2.0 * t), R35_4qAVG=0.0, MSLP=1000.0 - t))
    return pd.DataFrame(rows)


def _fixture(tmp_path):
    info = _info()
    n = len(info)
    rng = np.random.default_rng(1)
    m = (250 + 3 * rng.normal(size=(n, 201, 201, 4)).cumsum(1).cumsum(2)).astype(np.float32)
    m[3, ..., 3] = 0.0              # constant channel  -> status 3, kept
    m[4, 200, :, 3] = FILL          # fill row          -> status 1, fill must not leak
    m[5, ..., 2] = np.nan           # all missing       -> status 2
    m[6, 50:60, :, 1] = np.nan      # partial
    p = tmp_path / "tcir.h5"
    with h5py.File(p, "w") as f:
        f["matrix"] = m
    return p, info, m


def _run(tmp_path, **kw):
    p, info, m = _fixture(tmp_path)
    r = pn.run(p, None, None, tmp_path / "out", tmp_path / "rep", info_reader=lambda f: info, log=None, **kw)
    return r, p, info, m


def test_channel_status_and_fill_does_not_leak():
    a = np.zeros((201, 201), np.float32)
    assert pn.derive_channel(a)[1] == pn.STATUS_CONSTANT
    b = np.random.default_rng(0).normal(250, 5, (201, 201)).astype(np.float32)
    b[200] = FILL
    img, st, frac = pn.derive_channel(b)
    assert st == pn.STATUS_PARTIAL and frac == pytest.approx(200 / 201)
    assert np.nanmax(img) < 1e3                       # fill value never enters the derived field
    assert np.isnan(img[-1]).all() and np.isfinite(img[:-2]).all()
    c = np.full((201, 201), np.nan, np.float32)
    img, st, _ = pn.derive_channel(c)
    assert st == pn.STATUS_UNAVAILABLE and np.isnan(img).all()
    d = np.full((201, 201), FILL, np.float32); d[0] = np.nan
    assert pn.derive_channel(d)[1] == pn.STATUS_UNAVAILABLE


def test_ok_channel_equals_verified_resize_in_physical_units():
    b = np.random.default_rng(2).normal(250, 5, (201, 201)).astype(np.float32)
    img, st, _ = pn.derive_channel(b)
    assert st == pn.STATUS_OK
    np.testing.assert_array_equal(img, rp.PIPELINES[rp.DEFAULT_BEST](b))


def test_run_selects_io_only_keeps_alignment_and_inputs(tmp_path):
    r, p, info, m = _run(tmp_path)
    before = p.read_bytes()
    assert r["inputs_unchanged"] is True
    io = info[info.data_set == "IO"]
    assert r["selected"]["frames"] == len(io) == 25
    with h5py.File(tmp_path / "out" / pn.H5_NAME, "r") as f:
        assert f["images"].shape == (25, 128, 128, 4)
        idx = f["original_index"][...]
        assert idx.tolist() == io.index.tolist()
        assert [s.decode() for s in f["storm_id"][...]] == io.ID.tolist()
        assert [s.decode() for s in f["time"][...]] == io.time.tolist()
        st = f["channel_status"][...]
        k = {int(v): i for i, v in enumerate(idx)}
        assert st[k[3], 3] == pn.STATUS_CONSTANT and st[k[4], 3] == pn.STATUS_PARTIAL
        assert st[k[5], 2] == pn.STATUS_UNAVAILABLE and st[k[6], 1] == pn.STATUS_PARTIAL
        assert not f["valid_mask"][k[5], ..., 2].any()
        np.testing.assert_array_equal(f["images"][k[2], ..., 0], rp.PIPELINES[rp.DEFAULT_BEST](m[2, ..., 0]))
    assert p.read_bytes() == before
    lab = pd.read_csv(tmp_path / "out" / pn.LABELS_CSV, dtype={"time": str})
    assert lab.tcir_row.tolist() == io.index.tolist() and lab.vmax_kt.tolist() == io.Vmax.tolist()


def test_split_is_storm_disjoint_and_chronological(tmp_path):
    r, *_ = _run(tmp_path)
    assert r["split"]["status"].startswith("created")
    assert r["leakage_checks"]["storm_ids_in_more_than_one_split"] == []
    assert r["split"]["first_years_strictly_increase_across_splits"] is True
    lab = pd.read_csv(tmp_path / "out" / pn.LABELS_CSV, dtype={"time": str})
    yrs = {s: lab[lab.split == s].time.str[:4].astype(int) for s in ("train", "validation", "test")}
    assert yrs["train"].max() < yrs["validation"].min() <= yrs["validation"].max() < yrs["test"].min()
    assert r["train_split_normalisation_statistics_tcir_units"]["0"]["valid_pixels"] > 0


def test_dv24_only_where_frame_24h_later_exists(tmp_path):
    _run(tmp_path)
    lab = pd.read_csv(tmp_path / "out" / pn.LABELS_CSV, dtype={"time": str})
    first = lab[lab.time.str.endswith("050100")]
    assert first.dv24_kt.notna().all() and lab.dv24_kt.notna().sum() == 5
    s04 = first[first.storm_id == "200401I"]
    assert s04.dv24_kt.iloc[0] == 32.0 and s04.ri_24h_ge30kt.iloc[0] == 1


def test_refuses_overwrite(tmp_path):
    p, info, _ = _fixture(tmp_path)
    args = (p, None, None, tmp_path / "out", tmp_path / "rep")
    pn.run(*args, info_reader=lambda f: info, log=None)
    with pytest.raises(FileExistsError):
        pn.run(*args, info_reader=lambda f: info, log=None)
    pn.run(*args, info_reader=lambda f: info, log=None, force=True)
