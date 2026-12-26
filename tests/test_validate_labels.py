import csv
from datetime import datetime, timedelta

import h5py
import numpy as np
import pytest

from src.preprocessing import validate_labels as vl


def _labels(storms=("200301L", "200302L", "200303E", "200304W"), per_storm=5):
    basin = {"L": "ATLN", "E": "EPAC", "W": "WPAC"}
    rows = []
    for k, sid in enumerate(storms):
        for t in range(per_storm):
            stamp = (datetime(int(sid[:4]), 7, 10) + timedelta(days=k, hours=3 * t)).strftime("%Y%m%d%H")
            rows.append([basin[sid[-1]], sid, -60.0 + 3 * k + 0.2 * t, 15.0 + 2 * k + 0.1 * t,
                         stamp, 30.0 + 5 * t, 0.0 if t < 1 else 50.0,
                         1005.0 - 4 * t])
    out = np.empty((len(rows), 8), dtype=object)
    for i, r in enumerate(rows):
        out[i] = r
    return out


def test_identifier_checks_accept_valid_ids():
    result = vl.identifier_checks(_labels())
    assert result["usable_as_group_key"] is True
    assert result["n_ids"] == 4
    assert result["suffix_basin_consistency"] == 1.0
    assert result["step_hours_within_id"] == {"3.0": 16}


@pytest.mark.parametrize("mutation", ["noncontiguous", "bad_pattern", "backwards_time", "two_basins"])
def test_identifier_checks_reject_invalid_ids(mutation):
    labels = _labels()
    if mutation == "noncontiguous":
        labels[[2, 7]] = labels[[7, 2]]
    elif mutation == "bad_pattern":
        labels[0, 1] = "storm-a"
    elif mutation == "backwards_time":
        labels[3, 4], labels[4, 4] = labels[4, 4], labels[3, 4]
    elif mutation == "two_basins":
        labels[0, 0] = "WPAC"
    assert vl.identifier_checks(labels)["usable_as_group_key"] is False


def test_group_split_is_deterministic_and_leak_free():
    storms = [f"2005{k:02d}{b}" for k in range(1, 21) for b in "LEW"]
    labels = _labels(storms, per_storm=3)
    group_of = vl.build_groups(labels[:, 1], [])
    a = vl.group_split(labels[:, 1], labels[:, 0], group_of, seed=7)
    b = vl.group_split(labels[:, 1], labels[:, 0], group_of, seed=7)
    assert a == b
    summary = vl.split_summary(labels, a, group_of)
    assert summary["ids_in_more_than_one_split"] == 0
    assert summary["groups_in_more_than_one_split"] == 0
    assert set(a) == set(vl.SPLITS)
    for basin in ("ATLN", "EPAC", "WPAC"):
        assert all(summary["rows_by_basin"][s].get(basin, 0) > 0 for s in vl.SPLITS)


def test_co_located_ids_are_grouped_together():
    labels = _labels(("200301L", "200302E"), per_storm=3)
    labels[3:, 2:5] = labels[:3, 2:5]  # same place and time under a different ID
    overlaps = vl.cross_id_overlaps(labels)
    assert [o["ids"] for o in overlaps] == [["200301L", "200302E"][::-1]] or \
        [o["ids"] for o in overlaps] == [sorted(["200301L", "200302E"])]
    group_of = vl.build_groups(labels[:, 1], overlaps)
    assert group_of["200301L"] == group_of["200302E"]
    split = vl.group_split(labels[:, 1], labels[:, 0], group_of)
    assert len(set(split)) == 1


def _storm_images(n_storms=6, per_storm=6, shift=0, size=16):
    rng = np.random.default_rng(1)
    images, ids = [], []
    for s in range(n_storms):
        base = rng.normal(size=(size, size, 4))
        for _ in range(per_storm):
            images.append(base + 0.1 * rng.normal(size=base.shape))
            ids.append(f"2003{s + 1:02d}L")
    images = np.asarray(images, dtype=np.float32)
    if shift:
        images = np.roll(images, shift, axis=0)
    return images, np.asarray(ids)


@pytest.mark.parametrize("shift", [0, 1, 2])
def test_alignment_offset_check_detects_shift(tmp_path, shift):
    images, ids = _storm_images(shift=shift)
    path = tmp_path / "img.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("Images", data=images)
    corr = vl.consecutive_image_corr(path, chunk=5)
    result = vl.alignment_offset_check(corr, ids)
    assert result["offset_with_lowest_boundary_corr"] == shift
    if shift == 0:
        assert result["boundaries_that_are_breaks_fraction"] == 1.0
        assert result["median_corr_within_storm"] > 0.9


def test_run_writes_outputs_and_split(tmp_path):
    storms = [f"2005{k:02d}{b}" for k in range(1, 11) for b in "LEW"]
    labels = _labels(storms, per_storm=3)
    npy = tmp_path / "labels.npy"
    np.save(npy, labels, allow_pickle=True)
    split_path = tmp_path / "split.csv"
    report = vl.run(npy, None, tmp_path / "rep", split_path, log=None)
    assert (tmp_path / "rep" / "label_analysis.csv").exists()
    assert report["split"]["ids_in_more_than_one_split"] == 0
    with split_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == labels.shape[0]
    with pytest.raises(FileExistsError):
        vl.run(npy, None, tmp_path / "rep", split_path, log=None)


def test_run_skips_split_when_ids_invalid(tmp_path):
    labels = _labels()
    labels[[2, 7]] = labels[[7, 2]]
    npy = tmp_path / "labels.npy"
    np.save(npy, labels, allow_pickle=True)
    split_path = tmp_path / "split.csv"
    report = vl.run(npy, None, tmp_path / "rep", split_path, log=None)
    assert report["split"]["status"] == "not created"
    assert not split_path.exists()
