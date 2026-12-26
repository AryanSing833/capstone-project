import csv
import hashlib

import h5py
import numpy as np
import pytest

from src.inspect_cyclone_h5 import load_object_npy
from src.preprocessing import deduplicate_cyclone_data as dd


def _make(tmp_path, n_unique=4, duplicate=True):
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, size=(n_unique, 8, 8, 4)).astype(np.float32)
    images[1, ..., 3] = np.nan
    images[2, -1, :, 3] = np.inf
    labels = np.empty((n_unique, 8), dtype=object)
    for i in range(n_unique):
        labels[i] = ["ATLN", f"20030{i + 1}L", -60.0 - i, 20.0 + i, f"20030101{i:02d}",
                     30.0 + i, 0.0, 1000.0 - i]
    if duplicate:
        images = np.concatenate([images, images])
        labels = np.concatenate([labels, labels])
    h5_path = tmp_path / "images.h5"
    with h5py.File(h5_path, "w") as handle:
        handle.create_dataset("Images", data=images)
    npy_path = tmp_path / "labels.npy"
    np.save(npy_path, labels, allow_pickle=True)
    return h5_path, npy_path, images, labels


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(tmp_path, h5_path, npy_path, **kwargs):
    return dd.run(h5_path, npy_path, tmp_path / "processed", tmp_path / "reports",
                  chunk=3, log=None, **kwargs)


def test_exact_second_half_removed_and_alignment_preserved(tmp_path):
    h5_path, npy_path, images, labels = _make(tmp_path)
    before = (_digest(h5_path), _digest(npy_path))

    report = _run(tmp_path, h5_path, npy_path)

    assert (_digest(h5_path), _digest(npy_path)) == before
    assert report["originals_unchanged"] is True
    assert report["second_half_is_exact_copy_of_first_half"] is True
    assert report["duplicate_stats"]["duplicate_rows"] == 4
    assert report["output_verification"]["passed"] is True
    with h5py.File(tmp_path / "processed" / dd.UNIQUE_IMAGES_NAME, "r") as handle:
        out = handle["Images"][...]
        assert handle["original_index"][...].tolist() == [0, 1, 2, 3]
    assert out.dtype == np.float32 and out.shape == (4, 8, 8, 4)
    assert out.tobytes() == images[:4].tobytes()  # NaN / inf preserved bit-for-bit
    unique_labels, _ = load_object_npy(tmp_path / "processed" / dd.UNIQUE_LABELS_NAME)
    assert unique_labels.tolist() == labels[:4].tolist()

    with (tmp_path / "reports" / "duplicate_mapping.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8
    assert [r["duplicate_status"] for r in rows] == [dd.STATUS_RETAINED] * 4 + [dd.STATUS_EXCLUDED] * 4
    assert [r["duplicate_source_index"] for r in rows[4:]] == ["0", "1", "2", "3"]
    assert [r["retained_index"] for r in rows[4:]] == ["0", "1", "2", "3"]
    assert rows[1]["nonfinite_channels"] == "3" and rows[2]["nonfinite_channels"] == "3"
    nonfinite = report["retained_samples_with_nonfinite_values"]
    assert [e["original_index"] for e in nonfinite] == [1, 2]


def test_same_image_with_different_label_is_not_a_duplicate(tmp_path):
    h5_path, npy_path, _, labels = _make(tmp_path)
    labels[5, 5] = 99.0
    np.save(npy_path, labels, allow_pickle=True)

    report = _run(tmp_path, h5_path, npy_path)

    assert report["duplicate_stats"]["duplicate_rows"] == 3
    assert report["duplicate_stats"]["identical_image_with_different_labels_groups"] == 1
    assert report["output_verification"]["rows"] == 5


def test_float_label_difference_detected_bit_exactly(tmp_path):
    h5_path, npy_path, _, labels = _make(tmp_path)
    # cast to a Python float: the real labels hold Python floats, and the safe loader
    # deliberately does not whitelist numpy scalar reconstruction
    labels[4, 2] = float(np.nextafter(labels[4, 2], 0.0))
    np.save(npy_path, labels, allow_pickle=True)
    assert _run(tmp_path, h5_path, npy_path)["duplicate_stats"]["duplicate_rows"] == 3


def test_no_duplicates_keeps_every_row(tmp_path):
    h5_path, npy_path, _, _ = _make(tmp_path, duplicate=False)
    report = _run(tmp_path, h5_path, npy_path)
    assert report["mapping_status_counts"] == {dd.STATUS_UNIQUE: 4}
    assert report["second_half_is_exact_copy_of_first_half"] is False


def test_refuses_to_overwrite_outputs(tmp_path):
    h5_path, npy_path, _, _ = _make(tmp_path)
    _run(tmp_path, h5_path, npy_path)
    with pytest.raises(FileExistsError):
        _run(tmp_path, h5_path, npy_path)
    _run(tmp_path, h5_path, npy_path, force=True)


def test_count_mismatch_stops(tmp_path):
    h5_path, npy_path, _, labels = _make(tmp_path)
    np.save(npy_path, labels[:-1], allow_pickle=True)
    with pytest.raises(ValueError, match="alignment cannot be assumed"):
        _run(tmp_path, h5_path, npy_path)
    assert not (tmp_path / "processed" / dd.UNIQUE_IMAGES_NAME).exists()


def test_read_rows_handles_unordered_and_repeated_indices(tmp_path):
    h5_path, _, images, _ = _make(tmp_path)
    with h5py.File(h5_path, "r") as handle:
        got = dd._read_rows(handle["Images"], [5, 1, 5, 0])
    assert got.tobytes() == images[[5, 1, 5, 0]].tobytes()
