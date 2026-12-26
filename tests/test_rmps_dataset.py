"""Tests for the read-only NIO sequence dataset, on a small synthetic h5 / CSV / report in tmp_path."""

try:  # TensorFlow before torch on this machine
    import tensorflow  # noqa: F401
except Exception:  # pragma: no cover
    pass

import hashlib
import json

import h5py
import numpy as np
import pandas as pd
import pytest

from src.rmps.config import RMPSConfig
from src.rmps.dataset import NIOSequenceDataset, build_windows

HW = 16


def _times(start_h, n, step=3, gap_at=None):
    out, h = [], start_h
    for i in range(n):
        if gap_at is not None and i == gap_at:
            h += 9
        out.append(h)
        h += step
    return [(np.datetime64("2010-05-01T00") + np.timedelta64(t, "h")).astype(object).strftime("%Y%m%d%H") for t in out]


def make_files(tmp_path):
    # storm A (train): 6 frames with a 12 h gap before frame 4; storm B (train): 4 frames; storm C (test): 3 frames
    storms = ["A"] * 6 + ["B"] * 4 + ["C"] * 3
    times = _times(0, 6, gap_at=4) + _times(100, 4) + _times(300, 3)
    split = ["train"] * 10 + ["test"] * 3
    n = len(storms)
    rng = np.random.default_rng(0)
    img = rng.normal(250, 10, (n, HW, HW, 4)).astype(np.float32)
    vm = np.ones((n, HW, HW, 4), bool)
    status = np.zeros((n, 4), np.uint8)
    status[1, 2] = 2
    vm[1, :, :, 2] = False
    status[2, 2] = 3                                     # constant VIS (finite)
    img[2, :, :, 2] = 0.0
    vm[3, :4, :4, 0] = False
    img[3, :4, :4, 0] = np.nan
    h5 = tmp_path / "nio.h5"
    with h5py.File(h5, "w") as f:
        f["images"], f["valid_mask"], f["channel_status"] = img, vm, status
        f["valid_fraction_201"] = vm.mean((1, 2)).astype(np.float32)
        f["storm_id"] = np.array([s.encode() for s in storms], dtype="S7")
        f["time"] = np.array([t.encode() for t in times], dtype="S10")
    vmax = np.linspace(20, 80, n).astype(np.float32)
    fut = vmax + 10
    fut[5] = np.nan
    ri = np.where(np.isfinite(fut), (fut - vmax >= 30).astype(float), np.nan)
    pd.DataFrame({"row": range(n), "storm_id": storms, "time": [int(t) for t in times], "vmax_kt": vmax,
                  "vmax_t_plus_24h_kt": fut, "dv24_kt": fut - vmax, "ri_24h_ge30kt": ri,
                  "split": split}).to_csv(tmp_path / "labels.csv", index=False)
    stats = {str(i): {"mean": 250.0, "std": 10.0} for i in range(4)}
    (tmp_path / "rep.json").write_text(json.dumps({"train_split_normalisation_statistics_tcir_units": stats}))
    return h5, tmp_path / "labels.csv", tmp_path / "rep.json"


def ds(tmp_path, split="train", seq_len=3, **data_kw):
    cfg = RMPSConfig()
    cfg.data.seq_len = seq_len
    for k, v in data_kw.items():
        setattr(cfg.data, k, v)
    h5, csv, rep = make_files(tmp_path)
    return NIOSequenceDataset(cfg, split, h5, csv, rep), h5


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_windows_respect_storm_split_and_gaps():
    storms = np.array(["A"] * 5 + ["B"] * 3)
    t = np.array([0, 3, 6, 18, 21, 0, 3, 6], dtype="datetime64[h]").astype("datetime64[s]")
    w, unc = build_windows(storms, t, np.array(["train"] * 8), 2, 1, 3.0)
    assert [list(x) for x in w] == [[0, 1], [1, 2], [3, 4], [5, 6], [6, 7]]
    assert len(unc) == 0
    w, unc = build_windows(storms, t, np.array(["train"] * 8), 3, 1, 3.0)
    assert [list(x) for x in w] == [[0, 1, 2], [5, 6, 7]] and list(unc) == [3, 4]


def test_dataset_items(tmp_path):
    d, h5 = ds(tmp_path)
    assert [list(w) for w in d.windows] == [[0, 1, 2], [1, 2, 3], [6, 7, 8], [7, 8, 9]]
    assert list(d.uncovered_frames) == [4, 5]                       # reported, not silently dropped
    it = d[0]
    assert it["x"].shape == (3, 4, HW, HW) and it["valid"].dtype.is_floating_point is False
    assert not it["avail"][1, 2] and not it["valid"][1, 2].any()    # status 2
    assert not it["avail"][2, 2]                                    # status 3 under the 'unavailable' policy
    it1 = d[1]
    assert not it1["valid"][2, 0, :4, :4].any() and it1["valid"][2, 0, 4:, 4:].all()
    assert np.isfinite(it1["x"].numpy()).all() and (it1["x"][~it1["valid"]] == 0).all()
    assert it["y"].shape == (3, 2)
    assert d.summary()["frames_not_in_any_window"] == 2


def test_constant_policy_observed(tmp_path):
    d, _ = ds(tmp_path, constant_channel_policy="observed")
    assert d[0]["avail"][2, 2]


def test_missing_labels_stay_nan(tmp_path):
    d, _ = ds(tmp_path, seq_len=2)
    k = [i for i, w in enumerate(d.windows) if 5 in list(w)]
    assert k == [] or np.isnan(d[k[0]]["y"][-1, 1])
    assert np.isnan(d.y_raw[5, 1]) and np.isnan(d.ri[5])


def test_files_unchanged_and_read_only(tmp_path):
    h5, csv, rep = make_files(tmp_path)
    before = [_sha(p) for p in (h5, csv, rep)]
    cfg = RMPSConfig()
    cfg.data.seq_len = 3
    d = NIOSequenceDataset(cfg, "train", h5, csv, rep)
    _ = [d[i] for i in range(len(d))]
    assert d._file().mode == "r"
    d._file().close()
    assert [_sha(p) for p in (h5, csv, rep)] == before


def test_refusals(tmp_path):
    cfg = RMPSConfig()
    cfg.model.use_age = True
    h5, csv, rep = make_files(tmp_path)
    with pytest.raises(ValueError, match="age"):
        NIOSequenceDataset(cfg, "train", h5, csv, rep)
    for kw in ({"horizons_hours": [48]}, {"ri_window_hours": 12.0}):
        cfg = RMPSConfig()
        for k, v in kw.items():
            setattr(cfg.data, k, v)
        with pytest.raises(ValueError):
            NIOSequenceDataset(cfg, "train", h5, csv, rep)
    with pytest.raises(ValueError):
        NIOSequenceDataset(RMPSConfig(), "nonexistent", h5, csv, rep)
    lab = pd.read_csv(csv)
    lab.loc[3, "time"] = 1999010100
    bad = tmp_path / "bad.csv"
    lab.to_csv(bad, index=False)
    with pytest.raises(ValueError, match="match"):
        NIOSequenceDataset(RMPSConfig(), "train", h5, bad, rep)


def test_ri_alternative_threshold_from_dv24(tmp_path):
    d, _ = ds(tmp_path, ri_threshold_kt=10.0)
    assert d.ri[0] == 1.0 and np.isnan(d.ri[5])
