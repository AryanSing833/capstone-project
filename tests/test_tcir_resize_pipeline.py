"""Tests for src/preprocessing/tcir_resize_pipeline.py (added 2026-11-27). Synthetic data only."""
import json

import h5py
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("cv2")
from src.preprocessing import tcir_resize_pipeline as rp  # noqa: E402

FILL = np.float32(9.96921e36)


def _smooth(rng, n, h):
    x = rng.normal(size=(n, h, h, 4)).cumsum(1).cumsum(2)
    return (250 + 3 * x).astype(np.float32)


def _fixture(tmp_path, n=5):
    rng = np.random.default_rng(4)
    tc = _smooth(rng, n, 201)
    tc[1, ..., 3] = 0.0                 # constant TCIR channel
    tc[2, 200, :, 3] = FILL             # one fill-value row, as seen in TCIR
    local = np.stack([np.stack([np.round(rp.expected(tc[i, ..., ch], rp.DEFAULT_BEST)) for ch in range(4)], -1)
                      for i in range(n)]).astype(np.float32)
    cache = tmp_path / "cache.h5"
    rows = np.arange(20, 20 + n)
    with h5py.File(cache, "w") as f:
        f["matrix"] = tc
        f["tcir_row"] = rows
    imgs = tmp_path / "local.h5"
    with h5py.File(imgs, "w") as f:
        f["Images"] = local
    mt = pd.DataFrame({"local_row": np.arange(n), "local_id": "200301L",
                       "local_time": [f"20030101{3 * i:02d}" for i in range(n)], "tcir_row": rows})
    mcsv = tmp_path / "matches.csv"
    mt.to_csv(mcsv, index=False)
    return mcsv, cache, imgs, local


def test_constant_channel_gives_nan_and_fill_row_gives_inf():
    a = np.zeros((201, 201), np.float32)
    assert np.isnan(rp.expected(a, rp.DEFAULT_BEST)).all()
    b = np.random.default_rng(0).normal(size=(201, 201)).astype(np.float32)
    b[200] = FILL
    e = np.round(rp.expected(b, rp.DEFAULT_BEST, "f32_mul_first"))
    assert np.isposinf(e[127]).all() and np.isfinite(e[:127]).all()
    assert np.unique(e[:127]).tolist() == [0.0]
    e64 = rp.expected(b, rp.DEFAULT_BEST, "f64_div_first")
    assert np.isfinite(e64).all()          # the float64 mode does not reproduce the inf row


def test_recovers_known_pipeline_and_patterns(tmp_path):
    mcsv, cache, imgs, local = _fixture(tmp_path)
    before = {p: p.read_bytes() for p in (mcsv, cache, imgs)}
    out = tmp_path / "out"
    r = rp.run(mcsv, cache, imgs, out, log=lambda s: None)
    assert r["inputs_unchanged"] is True
    assert {p: p.read_bytes() for p in (mcsv, cache, imgs)} == before
    assert r["best_pipeline"] == rp.DEFAULT_BEST
    assert r["exact_mean_ok_by_pipeline"][rp.DEFAULT_BEST] == 1.0
    s3 = r["per_pipeline_channel"][rp.DEFAULT_BEST]["3"]
    assert s3["nonfinite_pattern_equal_all"] == s3["channels_scored"] == 5
    assert set(s3["non_ok_states"]) == {"constant", "some_missing"}
    fr = pd.read_csv(out / rp.FRAMES_NAME)
    assert len(fr) == 5 * 4 * len(rp.PIPELINES)
    assert json.loads((out / rp.RESULT_NAME).read_text())["best_pipeline"] == rp.DEFAULT_BEST
    assert np.isnan(local[1, ..., 3]).all() and np.isposinf(local[2, 127, :, 3]).all()


def test_refuses_overwrite(tmp_path):
    mcsv, cache, imgs, _ = _fixture(tmp_path, n=3)
    out = tmp_path / "out"
    rp.run(mcsv, cache, imgs, out, pipelines=[rp.DEFAULT_BEST], log=lambda s: None)
    with pytest.raises(FileExistsError):
        rp.run(mcsv, cache, imgs, out, pipelines=[rp.DEFAULT_BEST], log=lambda s: None)
    rp.run(mcsv, cache, imgs, out, pipelines=[rp.DEFAULT_BEST], force=True, log=lambda s: None)


def test_single_stage_reference_is_worse(tmp_path):
    mcsv, cache, imgs, _ = _fixture(tmp_path, n=3)
    r = rp.run(mcsv, cache, imgs, tmp_path / "o", pipelines=[rp.DEFAULT_BEST, "pil_bilinear128"], log=lambda s: None)
    sc = r["exact_mean_ok_by_pipeline"]
    assert sc[rp.DEFAULT_BEST] > sc["pil_bilinear128"]
