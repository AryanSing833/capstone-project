"""Tests for src/preprocessing/tcir_local_transform.py: a known transform must be recovered."""
import json

import h5py
import numpy as np
import pandas as pd
import pytest

from src.preprocessing import tcir_local_transform as lt


def _smooth(rng, n, h):
    x = rng.normal(size=(n, h, h, 4)).cumsum(1).cumsum(2)
    return (250 + 3 * x).astype(np.float32)


def _fixture(tmp_path, n=6, rule="crop"):
    rng = np.random.default_rng(3)
    tc = _smooth(rng, n, 201)
    tc[1, :5, :, 2] = np.nan                       # a TCIR gap inside the crop region? (rows 0-4: outside)
    tc[2, 100:110, 100:110, 2] = np.nan            # a TCIR gap inside the centre crop
    s = lt.centre(201, 128)
    crop = tc[:, s, s, :].astype(np.float64)
    ref = crop if rule == "crop" else tc.astype(np.float64)
    lo = np.nanmin(ref, axis=(1, 2), keepdims=True)
    hi = np.nanmax(ref, axis=(1, 2), keepdims=True)
    local = np.floor((crop - lo) / (hi - lo) * 255.0)
    local = np.where(np.isfinite(local), local, 0).astype(np.float32)   # local stores 0 where TCIR is NaN

    cache = tmp_path / "cache.h5"
    rows = np.arange(10, 10 + n)
    with h5py.File(cache, "w") as f:
        f["matrix"] = tc
        f["tcir_row"] = rows
    imgs = tmp_path / "local.h5"
    with h5py.File(imgs, "w") as f:
        f["Images"] = local
    mt = pd.DataFrame({"local_row": np.arange(n), "original_index": np.arange(n), "local_basin": "WPAC",
                       "local_id": "200301W", "local_time": [f"20030101{3 * i:02d}" for i in range(n)],
                       "tcir_row": rows})
    mcsv = tmp_path / "matches.csv"
    mt.to_csv(mcsv, index=False)
    return mcsv, cache, imgs


@pytest.mark.parametrize("rule", ["crop", "full"])
def test_recovers_centre_crop_and_minmax_floor(tmp_path, rule):
    mcsv, cache, imgs = _fixture(tmp_path, rule=rule)
    before = {p: p.read_bytes() for p in (mcsv, cache, imgs)}
    res = lt.run(mcsv, cache, imgs, tmp_path / "out", sample=None, geom_sample=4, log=lambda *_: None)
    assert res["inputs_unchanged"] is True
    assert res["geometry"]["best_orientation"] == "rot0"
    assert res["geometry"]["best_geometry"] == "crop:36,36"
    for ch in ("0", "1", "3"):
        d = res["per_channel"][ch]
        assert d["best_value_rule"] == f"minmax_{rule}_normal_floor"
        assert d["best_value_rule_maxabs_max"] == 0.0
    assert res["per_channel"]["2"]["frames_with_tcir_nan"] == 1
    assert res["per_channel"]["2"]["local_at_tcir_nan_frac_zero_median"] == 1.0
    assert {p: p.read_bytes() for p in (mcsv, cache, imgs)} == before
    fr = pd.read_csv(tmp_path / "out" / lt.FRAMES_NAME)
    assert len(fr) == 6 * 4


def test_detects_flip(tmp_path):
    mcsv, cache, imgs = _fixture(tmp_path, n=4)
    with h5py.File(imgs, "r") as f:
        X = f["Images"][()]
    flipped = tmp_path / "flipped.h5"
    with h5py.File(flipped, "w") as f:
        f["Images"] = X[:, ::-1, :, :]
    res = lt.run(mcsv, cache, flipped, tmp_path / "out", sample=None, geom_sample=4, log=lambda *_: None)
    assert res["geometry"]["best_orientation"] != "rot0"
    assert res["per_channel"]["0"]["best_value_rule_maxabs_max"] == 0.0


def test_crop_corr_map_peak():
    rng = np.random.default_rng(0)
    t = rng.normal(size=(40, 40))
    m = lt.crop_corr_map(t, t[7:23, 11:27])
    assert np.unravel_index(np.nanargmax(m), m.shape) == (7, 11)
    assert m[7, 11] == pytest.approx(1.0)


def test_refuses_overwrite(tmp_path):
    mcsv, cache, imgs = _fixture(tmp_path, n=3)
    lt.run(mcsv, cache, imgs, tmp_path / "out", sample=None, geom_sample=3, log=lambda *_: None)
    with pytest.raises(FileExistsError):
        lt.run(mcsv, cache, imgs, tmp_path / "out", sample=None, geom_sample=3, log=lambda *_: None)
