"""Storm-disjoint chronological train / validation / test split.

Decision recorded 2026-11-26 (project owner):
    * every storm group is assigned to exactly one partition;
    * groups are ordered by the calendar year of their FIRST observation;
    * oldest years -> train, intermediate years -> validation, newest -> test;
    * year boundaries are chosen from storm counts to be as close as possible
      to 70 / 15 / 15;
    * no random or image-level assignment.

The split is produced only when label column 1 passes every identifier check
in ``validate_labels.identifier_checks``. Otherwise the limitation is recorded
and no split file is written. Storm IDs that are co-located in space and time
are merged into one group first (none were found in this dataset).

Inputs (read-only):
    data/processed/cyclone_labels_unique.npy
    data/processed/cyclone_images_unique.h5    (only /original_index is read)
Outputs:
    data/processed/cyclone_split_chronological.csv
    outputs/inspection/chronological_split_report.json
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np

from src.inspect_cyclone_h5 import _py, load_object_npy
from src.preprocessing import validate_labels as vl

SPLIT_PATH = vl.PROCESSED_DIR / "cyclone_split_chronological.csv"
REPORT_NAME = "chronological_split_report.json"
TARGET_FRACTIONS = (0.70, 0.15, 0.15)
SPLITS = vl.SPLITS


def storm_groups(labels: np.ndarray):
    """Return ids, group mapping, overlaps and per-group first/last time and row count."""
    ids = labels[:, vl.ID_COL].astype(str)
    overlaps = vl.cross_id_overlaps(labels)
    group_of = vl.build_groups(ids, overlaps)
    times = vl.parse_times(labels[:, vl.TIME_COL])
    first: dict[str, datetime] = {}
    last: dict[str, datetime] = {}
    rows: Counter = Counter()
    for sid, t in zip(ids, times):
        if t is None:
            raise ValueError("unparseable timestamp; identifier checks should have failed")
        g = group_of[sid]
        rows[g] += 1
        first[g] = min(first.get(g, t), t)
        last[g] = max(last.get(g, t), t)
    return ids, group_of, overlaps, first, last, rows


def year_boundary_candidates(group_year: dict[str, int], group_rows: dict[str, int],
                             target=TARGET_FRACTIONS) -> list[dict[str, Any]]:
    """All (train | validation | test) year cuts, best first.

    Ranked by squared error of the STORM fractions against ``target``; ties are
    broken by the squared error of the ROW fractions.
    """
    if abs(sum(target) - 1) > 1e-9:
        raise ValueError("target fractions must sum to 1")
    years = sorted(set(group_year.values()))
    if len(years) < 3:
        raise ValueError("need at least three distinct first-observation years")
    storms = Counter(group_year.values())
    rows: Counter = Counter()
    for g, y in group_year.items():
        rows[y] += group_rows[g]
    n_s, n_r = sum(storms.values()), sum(rows.values())
    out = []
    for a in range(len(years) - 2):
        for b in range(a + 1, len(years) - 1):
            parts = (years[:a + 1], years[a + 1:b + 1], years[b + 1:])
            s = [sum(storms[y] for y in p) / n_s for p in parts]
            r = [sum(rows[y] for y in p) / n_r for p in parts]
            out.append({
                "year_ranges": {k: [p[0], p[-1]] for k, p in zip(SPLITS, parts)},
                "storms": {k: int(sum(storms[y] for y in p)) for k, p in zip(SPLITS, parts)},
                "rows": {k: int(sum(rows[y] for y in p)) for k, p in zip(SPLITS, parts)},
                "storm_fraction": dict(zip(SPLITS, s)),
                "row_fraction": dict(zip(SPLITS, r)),
                "storm_sq_error": float(sum((x - t) ** 2 for x, t in zip(s, target))),
                "row_sq_error": float(sum((x - t) ** 2 for x, t in zip(r, target))),
            })
    out.sort(key=lambda c: (round(c["storm_sq_error"], 12), c["row_sq_error"]))
    return out


def split_for_year(year: int, year_ranges: dict[str, list[int]]) -> str:
    for name in SPLITS:
        lo, hi = year_ranges[name]
        if lo <= year <= hi:
            return name
    raise ValueError(f"year {year} not covered by {year_ranges}")


def summarise(labels, split, ids, group_of, first, last) -> dict[str, Any]:
    out = vl.split_summary(labels, split, group_of)
    basin = labels[:, vl.BASIN_COL].astype(str)
    wind = labels[:, vl.WIND_LIKE_COL].astype(float)
    group_split = {group_of[s]: x for s, x in zip(ids, split)}
    out["storms_by_basin"] = {
        s: dict(Counter(b for b, sid in {(basin[i], ids[i]) for i in range(len(ids)) if split[i] == s}))
        for s in SPLITS}
    out["first_observation_year_range"] = {
        s: [min(first[g].year for g, x in group_split.items() if x == s),
            max(first[g].year for g, x in group_split.items() if x == s)] for s in SPLITS}
    out["observation_time_range"] = {
        s: [min(first[g] for g, x in group_split.items() if x == s).isoformat(),
            max(last[g] for g, x in group_split.items() if x == s).isoformat()] for s in SPLITS}
    out["col5_wind_kt_by_split"] = {
        s: {**vl._pct(wind[np.asarray(split) == s], qs=(5, 25, 50, 75, 95)),
            "max": float(wind[np.asarray(split) == s].max()),
            "rows_ge_64": int((wind[np.asarray(split) == s] >= 64).sum()),
            "rows_ge_96": int((wind[np.asarray(split) == s] >= 96).sum())} for s in SPLITS}
    overlap = {}
    for p, q in zip(SPLITS[:-1], SPLITS[1:]):
        q_start = min(first[g] for g, x in group_split.items() if x == q)
        late = sorted(g for g, x in group_split.items() if x == p and last[g] >= q_start)
        overlap[f"{p}_groups_ending_after_{q}_starts"] = {"count": len(late), "groups": late,
                                                          "next_split_first_time": q_start.isoformat()}
    out["temporal_overlap_between_adjacent_splits"] = overlap
    order_ok = all(
        out["first_observation_year_range"][p][1] < out["first_observation_year_range"][q][0]
        for p, q in zip(SPLITS[:-1], SPLITS[1:]))
    out["first_years_strictly_increase_across_splits"] = bool(order_ok)
    return out


def _original_index(images_path: Path | None, n: int) -> list:
    if images_path is None or not Path(images_path).exists():
        return [""] * n
    with h5py.File(images_path, "r") as handle:
        if "original_index" not in handle:
            return [""] * n
        idx = handle["original_index"][...]
    if idx.shape[0] != n:
        raise ValueError("original_index length does not match label rows")
    return [int(v) for v in idx]


def run(labels_path: Path = vl.LABELS_UNIQUE, images_path: Path | None = vl.IMAGES_UNIQUE,
        report_dir: Path = vl.REPORT_DIR, split_path: Path = SPLIT_PATH,
        target=TARGET_FRACTIONS, force: bool = False, log: Callable | None = print) -> dict[str, Any]:
    log = log or (lambda *_: None)
    report_path = Path(report_dir) / REPORT_NAME
    if split_path.exists() and not force:
        raise FileExistsError(f"refusing to overwrite {split_path}; pass --force")
    Path(report_dir).mkdir(parents=True, exist_ok=True)
    labels, npy_info = load_object_npy(Path(labels_path))
    idc = vl.identifier_checks(labels)
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "labels_file": str(labels_path),
        "method": "storm-disjoint chronological: groups ordered by first-observation year; "
                  "year cut chosen to minimise squared error of storm fractions vs target",
        "target_fractions": dict(zip(SPLITS, target)),
        "identifier_checks": {k: idc[k] for k in (
            "n_ids", "pattern_match_fraction", "ids_in_multiple_basins", "contiguous_ids",
            "duplicate_id_time_pairs", "non_increasing_steps_within_id", "timestamps_parsed",
            "usable_as_group_key")},
    }
    if not idc["usable_as_group_key"]:
        report["split"] = {"status": "not created",
                           "reason": "storm identifiers failed validation; a final split "
                                     "requires reliable cyclone identities"}
        report_path.write_text(json.dumps(_py(report), indent=2), encoding="utf-8")
        log("identifier checks failed; no split written")
        return report

    ids, group_of, overlaps, first, last, rows = storm_groups(labels)
    group_year = {g: t.year for g, t in first.items()}
    cands = year_boundary_candidates(group_year, rows, target)
    best = cands[0]
    split = [split_for_year(group_year[group_of[s]], best["year_ranges"]) for s in ids]
    summary = summarise(labels, split, ids, group_of, first, last)

    orig = _original_index(images_path, len(ids))
    tmp = split_path.with_name(split_path.name + ".partial")
    split_path.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["retained_index", "original_index", "basin", "storm_id", "timestamp_raw",
                         "split_group", "group_first_observation_year", "split"])
        for i, sid in enumerate(ids):
            g = group_of[sid]
            writer.writerow([i, orig[i], labels[i, vl.BASIN_COL], sid, labels[i, vl.TIME_COL], g,
                             group_year[g], split[i]])
    tmp.replace(split_path)

    report["split"] = {
        "status": "created (pending approval)",
        "path": str(split_path),
        "groups": len(set(group_of.values())),
        "groups_merged_by_co_location": len(overlaps),
        "chosen_year_ranges": best["year_ranges"],
        "chosen_candidate": best,
        "alternative_candidates_top10": cands[1:11],
        **summary,
    }
    report["supersedes"] = ("data/processed/cyclone_split_by_storm.csv (random basin-stratified "
                            "proposal); that file is left in place, unmodified, and must not be used")
    report_path.write_text(json.dumps(_py(report), indent=2), encoding="utf-8")
    log(f"wrote {split_path} and {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=vl.LABELS_UNIQUE)
    parser.add_argument("--images", type=Path, default=vl.IMAGES_UNIQUE)
    parser.add_argument("--report-dir", type=Path, default=vl.REPORT_DIR)
    parser.add_argument("--split-path", type=Path, default=SPLIT_PATH)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    report = run(args.labels, args.images, args.report_dir, args.split_path, force=args.force)
    s = report["split"]
    print(json.dumps(_py({k: s.get(k) for k in (
        "status", "chosen_year_ranges", "rows", "storm_ids", "row_fraction", "rows_by_basin",
        "ids_in_more_than_one_split", "groups_in_more_than_one_split",
        "first_years_strictly_increase_across_splits", "temporal_overlap_between_adjacent_splits")}),
        indent=2))


if __name__ == "__main__":
    main()
