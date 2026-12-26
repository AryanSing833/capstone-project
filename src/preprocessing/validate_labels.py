"""Validate cyclone label semantics, image-label alignment and group splitting.

Reads the deduplicated outputs of ``deduplicate_cyclone_data`` (read-only):
    data/processed/cyclone_labels_unique.npy
    data/processed/cyclone_images_unique.h5

Column meanings are NOT documented in the source files. This module only
collects evidence for candidate meanings; it never renames, edits or creates
labels, and it never fabricates identifiers or timestamps.

Grouped splitting: if label column 1 passes every identifier check, storms are
assigned whole to train / validation / test with a seeded, basin-stratified,
deterministic procedure. Distinct IDs that are co-located at the same time
(possible same physical storm) are kept in the same group. If the identifier
checks fail, no split is written and the limitation is recorded.

Outputs:
    outputs/inspection/label_analysis.csv
    outputs/inspection/label_validation.json
    data/processed/cyclone_split_by_storm.csv   (only if IDs are usable)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from src.inspect_cyclone_h5 import _py, load_object_npy, write_csv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "outputs" / "inspection"
LABELS_UNIQUE = PROCESSED_DIR / "cyclone_labels_unique.npy"
IMAGES_UNIQUE = PROCESSED_DIR / "cyclone_images_unique.h5"
SPLIT_PATH = PROCESSED_DIR / "cyclone_split_by_storm.csv"

BASIN_COL, ID_COL, LON_COL, LAT_COL, TIME_COL = 0, 1, 2, 3, 4
WIND_LIKE_COL, RADIUS_LIKE_COL, PRESSURE_LIKE_COL = 5, 6, 7
EXPECTED_COLUMNS = 8

ID_PATTERN = re.compile(r"^(\d{4})(\d{2})([A-Z])$")
TIME_FORMAT = "%Y%m%d%H"
SPLITS = ("train", "validation", "test")
DEFAULT_FRACTIONS = (0.70, 0.15, 0.15)
DEFAULT_SEED = 20261126
OVERLAP_KM = 100.0
EARTH_RADIUS_KM = 6371.0088
HORIZONS_H = (6, 12, 24)
WIND_BINS = [0, 34, 50, 64, 83, 96, 113, 137, np.inf]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def parse_times(values) -> list[datetime | None]:
    out: list[datetime | None] = []
    for value in values:
        try:
            out.append(datetime.strptime(str(value), TIME_FORMAT))
        except ValueError:
            out.append(None)
    return out


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlam = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _is_numeric(value) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _pct(arr: np.ndarray, qs=(1, 5, 25, 50, 75, 95, 99)) -> dict[str, float]:
    arr = arr[np.isfinite(arr)]
    return {f"p{q}": float(np.percentile(arr, q)) for q in qs} if arr.size else {}


def _rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def group_rows(ids: np.ndarray) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, sid in enumerate(ids):
        groups[str(sid)].append(i)
    return dict(groups)


# --------------------------------------------------------------------------- #
# label checks
# --------------------------------------------------------------------------- #
def column_profile(labels: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for j in range(labels.shape[1]):
        col = labels[:, j]
        row: dict[str, Any] = {
            "column_index": j,
            "python_types": dict(Counter(type(v).__name__ for v in col)),
            "count": int(col.size),
            "missing_none": int(sum(v is None for v in col)),
            "n_unique": len(set(col.tolist())),
        }
        if all(_is_numeric(v) for v in col):
            a = col.astype(float)
            fin = a[np.isfinite(a)]
            row.update({
                "value_kind": "numeric",
                "nan": int(np.isnan(a).sum()), "inf": int(np.isinf(a).sum()),
                "min": float(fin.min()), "max": float(fin.max()),
                "mean": float(fin.mean()), "std": float(fin.std()),
                **_pct(a),
                "integer_fraction": float(np.mean(fin == np.round(fin))),
                "multiple_of_5_fraction": float(np.mean(np.mod(fin, 5) == 0)),
                "zero_fraction": float(np.mean(fin == 0)),
            })
        else:
            s = [str(v) for v in col]
            row.update({
                "value_kind": "string",
                "empty_strings": int(sum(x.strip() == "" for x in s)),
                "string_lengths": dict(Counter(len(x) for x in s)),
                "all_digits": bool(all(x.isdigit() for x in s)),
                "example_values": sorted(set(s))[:5],
            })
        rows.append(row)
    return rows


def identifier_checks(labels: np.ndarray) -> dict[str, Any]:
    basin = labels[:, BASIN_COL].astype(str)
    ids = labels[:, ID_COL].astype(str)
    stamps = labels[:, TIME_COL].astype(str)
    times = parse_times(stamps)
    n = ids.size
    matches = [ID_PATTERN.match(s) for s in ids]
    groups = group_rows(ids)

    suffix_pairs = Counter((b, m.group(3)) for b, m in zip(basin, matches) if m)
    suffix_by_basin: dict[str, Counter] = defaultdict(Counter)
    for (b, s), c in suffix_pairs.items():
        suffix_by_basin[b][s] += c
    consistent = sum(cnt.most_common(1)[0][1] for cnt in suffix_by_basin.values())
    multi_basin = [s for s, idx in groups.items() if len(set(basin[idx])) > 1]
    contiguous = sum(1 for idx in groups.values() if idx[-1] - idx[0] + 1 == len(idx))
    year_offsets = Counter(times[i].year - int(m.group(1))
                           for i, m in enumerate(matches) if m and times[i])
    steps: Counter = Counter()
    non_increasing = 0
    for idx in groups.values():
        for a, b in zip(idx[:-1], idx[1:]):
            if times[a] and times[b]:
                hours = (times[b] - times[a]).total_seconds() / 3600
                steps[hours] += 1
                non_increasing += int(hours <= 0)
    sizes = np.array([len(v) for v in groups.values()])
    parsed = [t for t in times if t]
    result = {
        "rows": int(n),
        "n_ids": len(groups),
        "pattern": ID_PATTERN.pattern,
        "pattern_match_fraction": float(sum(m is not None for m in matches) / n),
        "suffix_by_basin": {b: dict(c) for b, c in suffix_by_basin.items()},
        "suffix_basin_consistency": float(consistent / n),
        "ids_in_multiple_basins": multi_basin,
        "contiguous_ids": int(contiguous),
        "year_offset_time_minus_id_prefix": {str(k): v for k, v in sorted(year_offsets.items())},
        "timestamps_parsed": int(len(parsed)),
        "timestamp_range": [min(parsed).isoformat(), max(parsed).isoformat()] if parsed else None,
        "timestamp_hours": {str(k): v for k, v in sorted(Counter(t.hour for t in parsed).items())},
        "duplicate_id_time_pairs": int(n - len(set(zip(ids, stamps)))),
        "non_increasing_steps_within_id": int(non_increasing),
        "step_hours_within_id": {str(k): v for k, v in sorted(steps.items())},
        "records_per_id": {"min": int(sizes.min()), "median": float(np.median(sizes)),
                           "mean": float(sizes.mean()), "max": int(sizes.max())},
        "ids_per_basin": {b: len({s for s, idx in groups.items() if basin[idx[0]] == b})
                          for b in sorted(set(basin))},
        "rows_per_basin": dict(Counter(basin)),
        "rows_per_year": {str(k): v for k, v in sorted(Counter(t.year for t in parsed).items())},
    }
    result["usable_as_group_key"] = bool(
        result["pattern_match_fraction"] == 1.0 and not multi_basin
        and contiguous == len(groups) and result["duplicate_id_time_pairs"] == 0
        and non_increasing == 0 and len(parsed) == n
        and set(year_offsets) <= {0, 1})
    return result


def track_checks(labels: np.ndarray) -> dict[str, Any]:
    basin = labels[:, BASIN_COL].astype(str)
    lon = labels[:, LON_COL].astype(float)
    lat = labels[:, LAT_COL].astype(float)
    times = parse_times(labels[:, TIME_COL])
    speeds = []
    for idx in group_rows(labels[:, ID_COL].astype(str)).values():
        i = np.asarray(idx)
        if i.size < 2:
            continue
        pairs = [(x, y) for x, y in zip(i[:-1], i[1:]) if times[x] and times[y]]
        if not pairs:
            continue  # unparseable timestamps are reported by identifier_checks
        a = np.array([p[0] for p in pairs])
        b = np.array([p[1] for p in pairs])
        dt = np.array([(times[y] - times[x]).total_seconds() / 3600 for x, y in pairs])
        dist = haversine_km(lat[a], lon[a], lat[b], lon[b])
        ok = dt > 0
        speeds.extend((dist[ok] / dt[ok]).tolist())
    s = np.asarray(speeds)
    return {
        "assumption": "col3 = latitude, col2 = longitude (evidence only)",
        "col2_range": [float(lon.min()), float(lon.max())],
        "col3_range": [float(lat.min()), float(lat.max())],
        "col2_within_minus180_180": bool(np.all((lon >= -180) & (lon <= 180))),
        "col3_within_minus90_90": bool(np.all((lat >= -90) & (lat <= 90))),
        "col2_range_by_col0": {b: [float(lon[basin == b].min()), float(lon[basin == b].max())]
                               for b in sorted(set(basin))},
        "col3_range_by_col0": {b: [float(lat[basin == b].min()), float(lat[basin == b].max())]
                               for b in sorted(set(basin))},
        "translation_speed_kmh": {**_pct(s), "max": float(s.max()) if s.size else None,
                                  "n_steps": int(s.size)},
        "steps_faster_than_80_kmh": int((s > 80).sum()),
    }


def numeric_relationships(labels: np.ndarray) -> dict[str, Any]:
    c5 = labels[:, WIND_LIKE_COL].astype(float)
    c6 = labels[:, RADIUS_LIKE_COL].astype(float)
    c7 = labels[:, PRESSURE_LIKE_COL].astype(float)
    ids = labels[:, ID_COL].astype(str)
    stamps = labels[:, TIME_COL].astype(str)
    times = parse_times(stamps)

    bins = []
    for lo, hi in zip(WIND_BINS[:-1], WIND_BINS[1:]):
        m = (c5 >= lo) & (c5 < hi)
        if m.any():
            bins.append({"col5_range": [lo, None if np.isinf(hi) else hi], "rows": int(m.sum()),
                         "col6_zero_fraction": float(np.mean(c6[m] == 0)),
                         "col6_median": float(np.median(c6[m])),
                         "col7_median": float(np.median(c7[m]))})
    col7_medians = [b["col7_median"] for b in bins]

    index = {(s, t): i for i, (s, t) in enumerate(zip(ids, times))}
    step_changes = []
    for idx in group_rows(ids).values():
        for a, b in zip(idx[:-1], idx[1:]):
            if (times[b] - times[a]) == timedelta(hours=3):
                step_changes.append(c5[b] - c5[a])
    step_changes = np.asarray(step_changes)
    horizons = {}
    for h in HORIZONS_H:
        pairs = [(i, index[(s, t + timedelta(hours=h))]) for i, (s, t) in enumerate(zip(ids, times))
                 if (s, t + timedelta(hours=h)) in index]
        delta = np.array([c5[j] - c5[i] for i, j in pairs]) if pairs else np.array([])
        horizons[f"{h}h"] = {"samples_with_target_available": len(pairs),
                             "col5_change": {**_pct(delta), "min": float(delta.min()) if delta.size else None,
                                             "max": float(delta.max()) if delta.size else None}}
        if h == 24 and delta.size:
            horizons[f"{h}h"]["count_col5_increase_ge_30"] = int((delta >= 30).sum())
            horizons[f"{h}h"]["note"] = ("Counted for feasibility only. It corresponds to the "
                                        "common RI definition only if col5 is max sustained wind "
                                        "in kt; no RI label was created.")
    return {
        "pearson_col5_col7": float(np.corrcoef(c5, c7)[0, 1]),
        "spearman_col5_col7": _rank_corr(c5, c7),
        "pearson_col5_col6": float(np.corrcoef(c5, c6)[0, 1]),
        "spearman_col5_col6": _rank_corr(c5, c6),
        "col7_median_monotonic_decreasing_over_col5_bins": bool(
            all(a >= b for a, b in zip(col7_medians[:-1], col7_medians[1:]))),
        "by_col5_bin": bins,
        "col5_change_per_3h_step": {**_pct(step_changes),
                                    "max_abs": float(np.abs(step_changes).max()) if step_changes.size else None,
                                    "n": int(step_changes.size)},
        "forecast_horizon_availability": horizons,
        "categorical_intensity_column_present": False,
    }


def cross_id_overlaps(labels: np.ndarray, max_km: float = OVERLAP_KM) -> list[dict[str, Any]]:
    """Pairs of different IDs at the same timestamp within ``max_km``."""
    ids = labels[:, ID_COL].astype(str)
    stamps = labels[:, TIME_COL].astype(str)
    lon = labels[:, LON_COL].astype(float)
    lat = labels[:, LAT_COL].astype(float)
    by_time: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(stamps):
        by_time[t].append(i)
    found: dict[tuple[str, str], dict[str, Any]] = {}
    for t, idx in by_time.items():
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                if ids[i] == ids[j]:
                    continue
                d = float(haversine_km(lat[i], lon[i], lat[j], lon[j]))
                if d <= max_km:
                    key = tuple(sorted((ids[i], ids[j])))
                    entry = found.setdefault(key, {"ids": list(key), "co_located_times": 0,
                                                   "first_time": t, "min_distance_km": d})
                    entry["co_located_times"] += 1
                    entry["min_distance_km"] = min(entry["min_distance_km"], d)
    return sorted(found.values(), key=lambda e: e["ids"])


def build_groups(ids, overlaps: list[dict[str, Any]]) -> dict[str, str]:
    parent = {s: s for s in set(map(str, ids))}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for entry in overlaps:
        a, b = (find(s) for s in entry["ids"])
        if a != b:
            parent[max(a, b)] = min(a, b)
    return {s: find(s) for s in parent}


def group_split(ids, basins, group_of: dict[str, str], seed: int = DEFAULT_SEED,
                fractions=DEFAULT_FRACTIONS) -> list[str]:
    """Deterministic, basin-stratified assignment of whole groups to splits."""
    if abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("fractions must sum to 1")
    ids = [str(s) for s in ids]
    sizes = Counter(group_of[s] for s in ids)
    group_basin: dict[str, str] = {}
    for s, b in zip(ids, basins):
        group_basin.setdefault(group_of[s], str(b))
    rng = np.random.default_rng(seed)
    assignment: dict[str, str] = {}
    for basin in sorted(set(group_basin.values())):
        members = sorted(g for g, b in group_basin.items() if b == basin)
        total = sum(sizes[g] for g in members)
        target = {s: f * total for s, f in zip(SPLITS, fractions)}
        filled = dict.fromkeys(SPLITS, 0)
        for p in rng.permutation(len(members)):
            g = members[p]
            split = max(SPLITS, key=lambda s: (target[s] - filled[s]) / target[s]
                        if target[s] > 0 else -np.inf)
            assignment[g] = split
            filled[split] += sizes[g]
    return [assignment[group_of[s]] for s in ids]


def split_summary(labels: np.ndarray, split: list[str], group_of: dict[str, str]) -> dict[str, Any]:
    ids = labels[:, ID_COL].astype(str)
    basin = labels[:, BASIN_COL].astype(str)
    years = [t.year if t else None for t in parse_times(labels[:, TIME_COL])]
    groups_in_split: dict[str, set] = defaultdict(set)
    for s, g in zip(split, (group_of[i] for i in ids)):
        groups_in_split[g].add(s)
    n = len(split)
    out = {
        "rows": dict(Counter(split)),
        "row_fraction": {s: c / n for s, c in Counter(split).items()},
        "storm_ids": {s: len({i for i, x in zip(ids, split) if x == s}) for s in SPLITS},
        "groups": {s: len({group_of[i] for i, x in zip(ids, split) if x == s}) for s in SPLITS},
        "rows_by_basin": {s: dict(Counter(b for b, x in zip(basin, split) if x == s)) for s in SPLITS},
        "rows_by_year": {s: {str(k): v for k, v in sorted(
            Counter(y for y, x in zip(years, split) if x == s).items(),
            key=lambda kv: (kv[0] is None, kv[0] or 0))} for s in SPLITS},
        "groups_in_more_than_one_split": int(sum(len(v) > 1 for v in groups_in_split.values())),
        "ids_in_more_than_one_split": int(sum(
            len(set(x for i2, x in zip(ids, split) if i2 == i)) > 1 for i in set(ids))),
    }
    return out


# --------------------------------------------------------------------------- #
# image-label alignment
# --------------------------------------------------------------------------- #
def _rowwise_corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    ok = np.isfinite(x).all(axis=1) & np.isfinite(y).all(axis=1)
    xm = x - x.mean(axis=1, keepdims=True)
    ym = y - y.mean(axis=1, keepdims=True)
    with np.errstate(all="ignore"):
        r = (xm * ym).sum(axis=1) / np.sqrt((xm ** 2).sum(axis=1) * (ym ** 2).sum(axis=1))
    r[~ok] = np.nan
    return r


def consecutive_image_corr(h5_path: Path, channels=(0, 1), stride: int = 2, chunk: int = 256) -> np.ndarray:
    """corr[i, c] = Pearson(image i, image i-1) for channel c; row 0 is NaN."""
    with h5py.File(h5_path, "r") as handle:
        dset = handle["Images"]
        n = dset.shape[0]
        out = np.full((n, len(channels)), np.nan)
        prev = None
        for start in range(0, n, chunk):
            block = dset[start:start + chunk, ::stride, ::stride, :][..., list(channels)]
            flat = block.reshape(block.shape[0], -1, len(channels)).astype(np.float64)
            for c in range(len(channels)):
                cur = flat[..., c]
                before = np.vstack([prev[None, :, c] if prev is not None
                                    else np.full((1, cur.shape[1]), np.nan), cur[:-1]])
                out[start:start + flat.shape[0], c] = _rowwise_corr(cur, before)
            prev = flat[-1]
    return out


def alignment_offset_check(corr: np.ndarray, ids, max_offset: int = 3,
                           break_threshold: float = 0.3) -> dict[str, Any]:
    """Label storm boundaries vs. image dissimilarity breaks at shifted offsets.

    If images are aligned with labels, consecutive-image correlation is lowest
    exactly at label boundaries (offset 0). A constant shift of k rows moves the
    minimum to offset k.
    """
    ids = np.asarray(ids).astype(str)
    n = ids.size
    c = np.nanmean(corr, axis=1) if corr.ndim == 2 else corr
    boundary = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    within = np.ones(n, dtype=bool)
    within[0] = False
    within[boundary] = False
    offsets = {}
    for k in range(-max_offset, max_offset + 1):
        pos = boundary + k
        pos = pos[(pos >= 1) & (pos < n)]
        offsets[str(k)] = {"median_corr": float(np.nanmedian(c[pos])) if pos.size else None,
                           "n": int(pos.size)}
    valid = {k: v for k, v in offsets.items() if v["median_corr"] is not None}
    best = min(valid, key=lambda k: valid[k]["median_corr"]) if valid else None
    breaks = set(np.flatnonzero(c < break_threshold).tolist())
    bset = set(boundary.tolist())
    interior = [b for b in boundary if 1 <= b - 1 and b + 1 < n]
    local_min = [b for b in interior if c[b] < c[b - 1] and c[b] < c[b + 1]]
    return {
        "storm_boundaries": int(boundary.size),
        "median_corr_within_storm": float(np.nanmedian(c[within])),
        "median_corr_at_boundary": float(np.nanmedian(c[boundary])) if boundary.size else None,
        "median_corr_by_offset": offsets,
        "offset_with_lowest_boundary_corr": int(best) if best is not None else None,
        "break_threshold": break_threshold,
        "image_breaks": len(breaks),
        "boundaries_that_are_breaks_fraction": len(bset & breaks) / len(bset) if bset else None,
        "breaks_that_are_boundaries_fraction": len(bset & breaks) / len(breaks) if breaks else None,
        "boundaries_that_are_local_minimum_fraction": len(local_min) / len(interior) if interior else None,
        "within_storm_breaks_examples": sorted(breaks - bset)[:20],
    }


# --------------------------------------------------------------------------- #
# semantics table
# --------------------------------------------------------------------------- #
def infer_roles(profile, idc, trk, rel) -> dict[int, dict[str, Any]]:
    p = {r["column_index"]: r for r in profile}
    z = {b["col5_range"][0]: b["col6_zero_fraction"] for b in rel["by_col5_bin"]}
    z_lt34 = z.get(0)
    z_ge34 = [v for k, v in z.items() if k >= 34]
    speed = trk["translation_speed_kmh"].get("p50")

    def role(meaning, category, evidence, confidence, use):
        return {"candidate_meaning": meaning, "label_category": category, "key_evidence": evidence,
                "confidence": confidence, "semantics_documented_in_file": False,
                "suggested_use_after_confirmation": use}

    return {
        0: role("basin code", "categorical metadata",
                f"{p[0]['n_unique']} distinct 4-char values {p[0].get('example_values')}; "
                f"basin-to-ID-suffix consistency {idc['suffix_basin_consistency']:.1%}",
                "high", "stratification / grouping; not a target"),
        1: role("storm identifier: 4-digit year + 2-digit sequence + basin letter", "identifier",
                f"pattern match {idc['pattern_match_fraction']:.1%}; IDs in >1 basin "
                f"{len(idc['ids_in_multiple_basins'])}; contiguous {idc['contiguous_ids']}/{idc['n_ids']}; "
                f"year offsets {idc['year_offset_time_minus_id_prefix']}",
                "high", "group key for splitting; not a target"),
        2: role("longitude, degrees east (-180..180)", "continuous metadata / track",
                f"range {trk['col2_range']}; per-basin ranges {trk['col2_range_by_col0']}; "
                f"median step speed {speed:.1f} km/h if (col3, col2) = (lat, lon)",
                "high", "track target or positional feature"),
        3: role("latitude, degrees north", "continuous metadata / track",
                f"range {trk['col3_range']}; never negative (all Northern Hemisphere basins)",
                "high", "track target or positional feature"),
        4: role("time stamp YYYYMMDDHH (time zone not documented)", "timestamp",
                f"{idc['timestamps_parsed']}/{idc['rows']} parse; hours {list(idc['timestamp_hours'])}; "
                f"non-increasing steps within ID {idc['non_increasing_steps_within_id']}",
                "high", "temporal ordering, sequence building, forecast horizons"),
        5: role("maximum sustained wind (units not documented; values consistent with kt)",
                "continuous intensity",
                f"integers {p[5]['min']:.0f}-{p[5]['max']:.0f}; {p[5]['multiple_of_5_fraction']:.1%} multiples of 5; "
                f"Pearson with col7 {rel['pearson_col5_col7']:.3f}",
                "medium-high", "primary intensity regression target"),
        6: role("wind-radius-like size metric (e.g. radius of 34-kt winds); undocumented",
                "continuous size",
                f"zero fraction {z_lt34:.1%} when col5<34 vs {min(z_ge34):.1%}-{max(z_ge34):.1%} when col5>=34; "
                f"{p[6]['integer_fraction']:.1%} integers",
                "medium", "auxiliary only"),
        7: role("minimum central / sea-level pressure (units not documented; values consistent with hPa)",
                "continuous intensity",
                f"integers {p[7]['min']:.0f}-{p[7]['max']:.0f}; Spearman with col5 {rel['spearman_col5_col7']:.3f}; "
                f"median decreases monotonically with col5: {rel['col7_median_monotonic_decreasing_over_col5_bins']}",
                "medium-high", "secondary intensity target"),
    }


SCHEMA_HYPOTHESIS = (
    "The 8-column layout (basin, ID, lon, lat, YYYYMMDDHH time, Vmax, wind-radius, MSLP), the "
    "ATLN/EPAC/WPAC basins, the 2003-2016 range and the 3-hourly sampling resemble the info table "
    "of the TCIR benchmark (Chen et al., 2018). This is an unverified hypothesis: it must be "
    "confirmed from the Kaggle dataset page or the original publication before any column is "
    "named or used as a target. It does not identify the image channels."
)


# --------------------------------------------------------------------------- #
def run(labels_path: Path = LABELS_UNIQUE, images_path: Path | None = IMAGES_UNIQUE,
        report_dir: Path = REPORT_DIR, split_path: Path = SPLIT_PATH, seed: int = DEFAULT_SEED,
        fractions=DEFAULT_FRACTIONS, make_split: bool = True, force: bool = False,
        log=print) -> dict[str, Any]:
    log = log or (lambda *_: None)
    report_dir.mkdir(parents=True, exist_ok=True)
    labels, npy_info = load_object_npy(labels_path)
    if labels.ndim != 2 or labels.shape[1] != EXPECTED_COLUMNS:
        raise ValueError(f"expected (N, {EXPECTED_COLUMNS}) labels, got {labels.shape}")

    log("profiling label columns ...")
    profile = column_profile(labels)
    idc = identifier_checks(labels)
    trk = track_checks(labels)
    rel = numeric_relationships(labels)
    overlaps = cross_id_overlaps(labels)
    roles = infer_roles(profile, idc, trk, rel)

    original_index = None
    alignment = {"status": "skipped: unique image file not found"}
    if images_path is not None and Path(images_path).exists():
        with h5py.File(images_path, "r") as handle:
            n_images = handle["Images"].shape[0]
            if "original_index" in handle:
                original_index = handle["original_index"][...]
        if n_images != labels.shape[0]:
            raise ValueError(f"{n_images} images vs {labels.shape[0]} labels")
        log("computing consecutive-image correlation for alignment ...")
        corr = consecutive_image_corr(Path(images_path))
        alignment = alignment_offset_check(corr, labels[:, ID_COL])
        alignment["channels_used"] = [0, 1]
        alignment["pixel_stride"] = 2

    split_info: dict[str, Any]
    if not make_split:
        split_info = {"status": "not requested"}
    elif not idc["usable_as_group_key"]:
        split_info = {"status": "not created",
                      "reason": "storm identifier column failed validation; a grouped split "
                                "cannot be guaranteed leakage-free",
                      "failed_checks": {k: idc[k] for k in (
                          "pattern_match_fraction", "ids_in_multiple_basins", "contiguous_ids",
                          "duplicate_id_time_pairs", "non_increasing_steps_within_id")}}
    else:
        if split_path.exists() and not force:
            raise FileExistsError(f"refusing to overwrite {split_path}; pass --force")
        group_of = build_groups(labels[:, ID_COL], overlaps)
        split = group_split(labels[:, ID_COL], labels[:, BASIN_COL], group_of, seed, fractions)
        split_path.parent.mkdir(parents=True, exist_ok=True)
        with split_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["retained_index", "original_index", "label_col0", "label_col1",
                             "label_col4", "split_group", "split"])
            for i in range(labels.shape[0]):
                sid = str(labels[i, ID_COL])
                writer.writerow([i, int(original_index[i]) if original_index is not None else "",
                                 labels[i, BASIN_COL], sid, labels[i, TIME_COL], group_of[sid], split[i]])
        split_info = {"status": "created (proposed; pending approval)", "path": str(split_path),
                      "method": "whole storm groups; basin-stratified greedy fill of target row "
                                "fractions; seeded permutation", "seed": seed,
                      "fractions": dict(zip(SPLITS, fractions)),
                      "groups_merged_by_co_location": int(sum(1 for s, g in group_of.items() if s != g)),
                      **split_summary(labels, split, group_of)}

    analysis_rows = [{**row, **roles.get(row["column_index"], {})} for row in profile]
    write_csv(report_dir / "label_analysis.csv", analysis_rows)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "labels_file": str(labels_path), "label_npy": npy_info, "shape": list(labels.shape),
        "column_profile": profile, "candidate_semantics": roles,
        "schema_hypothesis": SCHEMA_HYPOTHESIS,
        "label_type_conclusion": {
            "intensity_information": "columns 5 and 7 are continuous, strongly anti-correlated "
                                     "quantities consistent with wind and pressure intensity",
            "categorical_intensity_labels": "none present (no class/category column)",
            "metadata": "columns 0, 1, 2, 3, 4 are consistent with basin, storm ID, lon, lat, time",
            "verified": False,
        },
        "identifier_checks": idc, "track_checks": trk, "numeric_relationships": rel,
        "cross_id_co_location": {"max_distance_km": OVERLAP_KM, "pairs": overlaps},
        "image_label_alignment": alignment, "split": split_info,
    }
    out = report_dir / "label_validation.json"
    out.write_text(json.dumps(_py(report), indent=2), encoding="utf-8")
    log(f"wrote {out}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=LABELS_UNIQUE)
    parser.add_argument("--images", type=Path, default=IMAGES_UNIQUE)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--split-path", type=Path, default=SPLIT_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--no-split", action="store_true")
    parser.add_argument("--force", action="store_true", help="overwrite an existing split file")
    args = parser.parse_args()
    report = run(args.labels, args.images, args.report_dir, args.split_path, args.seed,
                 make_split=not args.no_split, force=args.force)
    print(json.dumps({"usable_as_group_key": report["identifier_checks"]["usable_as_group_key"],
                      "alignment": report["image_label_alignment"], "split": report["split"]},
                     indent=2, default=str))


if __name__ == "__main__":
    main()
