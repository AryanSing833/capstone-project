import csv
import hashlib
import json
from datetime import datetime, timedelta

import h5py
import numpy as np
import pytest

from src.preprocessing import missing_channel_masks as mcm


def _labels(n):
    out = np.empty((n, 8), dtype=object)
    for i in range(n):
        sid = "200301L" if i < n // 2 else "200302L"
        stamp = (datetime(2003, 7, 1 if sid.endswith("1L") else 20) + timedelta(hours=3 * i)).strftime("%Y%m%d%H")
        out[i] = ["ATLN", sid, -60.0 - 0.1 * i, 20.0 + 0.1 * i, stamp, 30.0 + i, 0.0, 1000.0 - i]
    return out


def _make(tmp_path, n=6):
    rng = np.random.default_rng(1)
    images = rng.integers(0, 256, size=(n, 8, 8, 4)).astype(np.float32)
    images[1, ..., 3] = np.nan                       # all-NaN channel -> unavailable
    images[2, ..., 3] = 0.0
    images[2, -1, :, 3] = np.inf                     # fill value + inf stripe -> unavailable
    images[3, 4, 5, 2] = np.nan                      # one NaN in a varying field -> partial
    images[4, ..., 0] = 7.0                          # constant, finite -> ok, audit only
    h5_path = tmp_path / "images.h5"
    with h5py.File(h5_path, "w") as handle:
        handle.create_dataset("Images", data=images)
        handle.create_dataset("original_index", data=np.arange(n, dtype=np.int64))
    npy_path = tmp_path / "labels.npy"
    np.save(npy_path, _labels(n), allow_pickle=True)
    return h5_path, npy_path, images


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(tmp_path, h5_path, npy_path, **kwargs):
    return mcm.run(h5_path, npy_path, tmp_path / "out" / "masks.h5", tmp_path / "reports",
                   split_path=None, chunk=2, log=None, **kwargs)


def test_classify_channel_rules():
    x = np.arange(16, dtype=np.float32).reshape(4, 4)
    assert mcm.classify_channel(x)["status"] == mcm.STATUS_OK
    y = np.full((4, 4), np.nan, dtype=np.float32)
    info = mcm.classify_channel(y)
    assert info["status"] == mcm.STATUS_UNAVAILABLE and info["finite_constant_value"] is None
    z = np.zeros((4, 4), dtype=np.float32)
    z[-1] = np.inf
    info = mcm.classify_channel(z)
    assert info["status"] == mcm.STATUS_UNAVAILABLE
    assert info["finite_constant_value"] == 0.0 and info["nonfinite_full_rows"] == [3]
    w = x.copy()
    w[1, 2] = np.nan
    info = mcm.classify_channel(w)
    assert info["status"] == mcm.STATUS_PARTIAL and info["nan"] == 1
    assert np.isnan(w[1, 2]) and w[0, 0] == 0  # input not modified


def test_masks_flag_but_never_delete_or_edit(tmp_path):
    h5_path, npy_path, images = _make(tmp_path)
    before = (_digest(h5_path), _digest(npy_path))
    report = _run(tmp_path, h5_path, npy_path)

    assert report["inputs_unchanged"] is True
    assert (_digest(h5_path), _digest(npy_path)) == before
    assert report["samples"] == 6
    assert report["samples_with_any_nonfinite"] == 3
    assert report["channel_status_counts"]["ch3"] == {"ok": 4, "partial": 0, "unavailable": 2}
    assert report["channel_status_counts"]["ch2"] == {"ok": 5, "partial": 1, "unavailable": 0}
    assert report["channels_constant_without_nonfinite"] == [(4, 0)] or \
        report["channels_constant_without_nonfinite"] == [[4, 0]]

    with h5py.File(tmp_path / "out" / "masks.h5", "r") as f:
        status = f["channel_status"][...]
        avail = f["channel_available"][...]
        idx = f["spatial_mask_index"][...].tolist()
        sm = f["spatial_valid_mask"][...]
        assert f["original_index"][...].tolist() == list(range(6))
    assert status.shape == (6, 4)                          # every sample kept
    assert status[1, 3] == status[2, 3] == mcm.STATUS_UNAVAILABLE
    assert status[3, 2] == mcm.STATUS_PARTIAL
    assert (avail == (status != mcm.STATUS_UNAVAILABLE)).all()
    assert idx == [1, 2, 3]
    assert sm[0, ..., 3].sum() == 0                        # sample 1, all invalid
    assert sm[1, ..., 3].sum() == 0                        # sample 2: fill values also invalid
    assert sm[2, ..., 2].sum() == 63 and not sm[2, 4, 5, 2]
    assert sm[:2, ..., :3].all() and sm[2, ..., [0, 1, 3]].all()

    with h5py.File(h5_path, "r") as f:                     # image values untouched
        np.testing.assert_array_equal(f["Images"][...], images)

    with (tmp_path / "reports" / mcm.INDICES_CSV).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [(r["retained_index"], r["channel"], r["channel_status"]) for r in rows] == [
        ("1", "3", "unavailable"), ("2", "3", "unavailable"), ("3", "2", "partial")]
    assert rows[0]["duplicate_original_index"] == "7"
    assert rows[0]["previous_same_storm_index"] == "0"
    saved = json.loads((tmp_path / "reports" / mcm.REPORT_NAME).read_text())
    assert "deletion" in saved["not_done"]


def test_refuses_to_overwrite_masks(tmp_path):
    h5_path, npy_path, _ = _make(tmp_path)
    _run(tmp_path, h5_path, npy_path)
    with pytest.raises(FileExistsError):
        _run(tmp_path, h5_path, npy_path)
    _run(tmp_path, h5_path, npy_path, force=True)


def test_row_count_mismatch_stops(tmp_path):
    h5_path, _, _ = _make(tmp_path)
    npy_path = tmp_path / "short.npy"
    np.save(npy_path, _labels(4), allow_pickle=True)
    with pytest.raises(ValueError):
        _run(tmp_path, h5_path, npy_path)
    assert not (tmp_path / "out" / "masks.h5").exists()
