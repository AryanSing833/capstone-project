import csv
import hashlib
import json
from datetime import datetime, timedelta

import numpy as np
import pytest

from src.preprocessing import chronological_split as cs


def _labels(years=range(2003, 2013), per_year=2, per_storm=3):
    rows = []
    lon = -40.0
    for y in years:
        for k in range(per_year):
            sid = f"{y}{k + 1:02d}L"
            start = datetime(y, 6 + 3 * k, 5)
            lon -= 5.0
            for t in range(per_storm):
                rows.append(["ATLN", sid, lon - 0.2 * t, 15.0 + 0.1 * t,
                             (start + timedelta(hours=3 * t)).strftime("%Y%m%d%H"),
                             30.0 + 10 * t, 0.0, 1005.0 - 3 * t])
    out = np.empty((len(rows), 8), dtype=object)
    for i, r in enumerate(rows):
        out[i] = r
    return out


def _save(tmp_path, labels):
    path = tmp_path / "labels.npy"
    np.save(path, labels, allow_pickle=True)
    return path


def _run(tmp_path, npy_path, **kwargs):
    return cs.run(npy_path, None, tmp_path / "reports", tmp_path / "split.csv", log=None, **kwargs)


def test_candidates_cover_all_cuts_and_rank_by_storm_error():
    group_year = {f"g{i}": 2000 + i // 2 for i in range(20)}
    rows = {g: 3 for g in group_year}
    cands = cs.year_boundary_candidates(group_year, rows)
    assert len(cands) == 36                                # C(9, 2) cuts over 10 years
    assert cands[0]["storms"]["train"] == 14
    errs = [round(c["storm_sq_error"], 12) for c in cands]
    assert errs == sorted(errs)
    with pytest.raises(ValueError):
        cs.year_boundary_candidates({"a": 2000, "b": 2001}, {"a": 1, "b": 1})


def test_split_is_storm_disjoint_chronological_and_reproducible(tmp_path):
    labels = _labels()
    npy_path = _save(tmp_path, labels)
    digest = hashlib.sha256(npy_path.read_bytes()).hexdigest()
    report = _run(tmp_path, npy_path)
    assert hashlib.sha256(npy_path.read_bytes()).hexdigest() == digest

    s = report["split"]
    assert s["status"].startswith("created")
    assert s["ids_in_more_than_one_split"] == 0
    assert s["groups_in_more_than_one_split"] == 0
    assert s["first_years_strictly_increase_across_splits"] is True
    yr = s["chosen_year_ranges"]
    assert yr["train"][1] < yr["validation"][0] and yr["validation"][1] < yr["test"][0]
    assert s["chosen_candidate"]["storms"]["train"] == 14

    with (tmp_path / "split.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == labels.shape[0]                    # no row dropped
    assert [r["storm_id"] for r in rows] == list(labels[:, 1])
    storm_split = {}
    for r in rows:
        assert storm_split.setdefault(r["storm_id"], r["split"]) == r["split"]
        assert cs.split_for_year(int(r["group_first_observation_year"]), yr) == r["split"]
    first = (tmp_path / "split.csv").read_bytes()

    _run(tmp_path, npy_path, force=True)
    assert (tmp_path / "split.csv").read_bytes() == first


def test_refuses_to_overwrite_split(tmp_path):
    npy_path = _save(tmp_path, _labels())
    _run(tmp_path, npy_path)
    with pytest.raises(FileExistsError):
        _run(tmp_path, npy_path)


def test_no_split_when_identifiers_fail(tmp_path):
    labels = _labels()
    labels[0, 1] = "storm-a"
    npy_path = _save(tmp_path, labels)
    report = _run(tmp_path, npy_path)
    assert report["split"]["status"] == "not created"
    assert not (tmp_path / "split.csv").exists()
    saved = json.loads((tmp_path / "reports" / cs.REPORT_NAME).read_text())
    assert saved["split"]["status"] == "not created"
