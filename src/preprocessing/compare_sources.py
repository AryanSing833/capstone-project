"""Match normalized IMD and IBTrACS tracks and quantify source differences."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import IMD_PATH, IBTRACS_PATH, OUTPUT_DIR
from src.preprocessing.normalize_sources import load_ibtracs, load_imd


MATCH_TOLERANCE = pd.Timedelta(hours=6)
MAX_TRACK_DISTANCE_KM = 300.0


def _normalise_name(value: object) -> str:
    text = re.sub(r"[^A-Z0-9]+", " ", str(value).upper()).strip()
    if text in {"", "-", "--", "UNNAMED", "UNKNOWN", "NAN"}:
        return ""
    return text.split()[0]


def _distance_km(
    latitude_a: pd.Series,
    longitude_a: pd.Series,
    latitude_b: pd.Series,
    longitude_b: pd.Series,
) -> pd.Series:
    radius = 6371.0
    lat_a = np.radians(latitude_a.astype(float))
    lat_b = np.radians(latitude_b.astype(float))
    delta_lat = lat_b - lat_a
    delta_lon = np.radians(longitude_b.astype(float) - longitude_a.astype(float))
    value = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat_a) * np.cos(lat_b) * np.sin(delta_lon / 2) ** 2
    )
    return 2 * radius * np.arcsin(np.sqrt(value))


def _candidate_pairs(imd: pd.DataFrame, ibtracs: pd.DataFrame) -> list[tuple[str, str]]:
    imd_storms = imd[["storm_id", "year", "name"]].drop_duplicates()
    ib_storms = ibtracs[["storm_id", "season", "name"]].drop_duplicates()
    pairs: list[tuple[str, str]] = []
    for imd_row in imd_storms.itertuples(index=False):
        imd_name = _normalise_name(imd_row.name)
        candidates = ib_storms[ib_storms["season"].eq(imd_row.year)]
        if imd_name:
            candidates = candidates[
                candidates["name"].map(_normalise_name).eq(imd_name)
            ]
        pairs.extend((imd_row.storm_id, storm_id) for storm_id in candidates["storm_id"])
    return pairs


def _match_observations(
    imd_track: pd.DataFrame,
    ib_track: pd.DataFrame,
) -> pd.DataFrame:
    imd_track = imd_track.copy()
    ib_track = ib_track.copy()
    imd_track["timestamp"] = pd.to_datetime(imd_track["timestamp"], errors="coerce")
    ib_track["timestamp"] = pd.to_datetime(ib_track["timestamp"], errors="coerce")
    left = imd_track.rename(
        columns={
            "storm_id": "imd_storm_id",
            "timestamp": "imd_timestamp",
            "latitude": "imd_latitude",
            "longitude": "imd_longitude",
            "wind_kt": "imd_wind_kt",
            "pressure_hpa": "imd_pressure_hpa",
        }
    ).sort_values("imd_timestamp")
    right = ib_track.rename(
        columns={
            "storm_id": "ibtracs_storm_id",
            "timestamp": "ibtracs_timestamp",
            "latitude": "ibtracs_latitude",
            "longitude": "ibtracs_longitude",
            "imd_wind_kt": "ibtracs_imd_wind_kt",
            "imd_pressure_hpa": "ibtracs_imd_pressure_hpa",
            "wmo_wind_kt": "ibtracs_wmo_wind_kt",
            "wmo_pressure_hpa": "ibtracs_wmo_pressure_hpa",
        }
    ).sort_values("ibtracs_timestamp")
    matched = pd.merge_asof(
        left,
        right,
        left_on="imd_timestamp",
        right_on="ibtracs_timestamp",
        direction="nearest",
        tolerance=MATCH_TOLERANCE,
    )
    matched["time_difference_hours"] = (
        (matched["ibtracs_timestamp"] - matched["imd_timestamp"])
        .abs()
        .dt.total_seconds()
        .div(3600)
    )
    matched["position_difference_km"] = _distance_km(
        matched["imd_latitude"],
        matched["imd_longitude"],
        matched["ibtracs_latitude"],
        matched["ibtracs_longitude"],
    )
    matched["wind_source"] = np.where(
        matched["ibtracs_imd_wind_kt"].notna(), "NEWDELHI", "WMO"
    )
    matched["pressure_source"] = np.where(
        matched["ibtracs_imd_pressure_hpa"].notna(), "NEWDELHI", "WMO"
    )
    matched["ibtracs_wind_kt"] = matched["ibtracs_imd_wind_kt"].fillna(
        matched["ibtracs_wmo_wind_kt"]
    )
    matched["ibtracs_pressure_hpa"] = matched["ibtracs_imd_pressure_hpa"].fillna(
        matched["ibtracs_wmo_pressure_hpa"]
    )
    matched["wind_difference_kt"] = (
        matched["imd_wind_kt"] - matched["ibtracs_wind_kt"]
    )
    matched["pressure_difference_hpa"] = (
        matched["imd_pressure_hpa"] - matched["ibtracs_pressure_hpa"]
    )
    return matched


def _score_pair(imd_track: pd.DataFrame, ib_track: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    observations = _match_observations(imd_track, ib_track)
    valid = observations.dropna(subset=["ibtracs_timestamp", "position_difference_km"])
    close = valid[valid["position_difference_km"] <= MAX_TRACK_DISTANCE_KM]
    if close.empty:
        return 0.0, observations
    coverage = len(close) / len(imd_track)
    median_distance = float(close["position_difference_km"].median())
    return coverage / (1.0 + median_distance / MAX_TRACK_DISTANCE_KM), observations


def _select_storm_matches(
    imd: pd.DataFrame,
    ibtracs: pd.DataFrame,
) -> tuple[pd.DataFrame, set[str], set[str]]:
    scored: list[tuple[float, str, str, pd.DataFrame]] = []
    for imd_id, ib_id in _candidate_pairs(imd, ibtracs):
        score, observations = _score_pair(
            imd[imd["storm_id"].eq(imd_id)],
            ibtracs[ibtracs["storm_id"].eq(ib_id)],
        )
        if score > 0:
            scored.append((score, imd_id, ib_id, observations))

    selected: list[pd.DataFrame] = []
    used_imd: set[str] = set()
    used_ib: set[str] = set()
    for _, imd_id, ib_id, observations in sorted(scored, reverse=True):
        if imd_id in used_imd or ib_id in used_ib:
            continue
        close = observations["position_difference_km"].le(MAX_TRACK_DISTANCE_KM)
        if close.sum() / len(observations) < 0.3:
            continue
        selected.append(observations)
        used_imd.add(imd_id)
        used_ib.add(ib_id)
    if not selected:
        return pd.DataFrame(), used_imd, used_ib
    return pd.concat(selected, ignore_index=True), used_imd, used_ib


def _mean_absolute_error(frame: pd.DataFrame, column: str) -> float | None:
    values = frame[column].dropna()
    return float(values.abs().mean()) if not values.empty else None


def compare_sources(
    imd_path: Path = IMD_PATH,
    ibtracs_path: Path = IBTRACS_PATH,
    output_dir: Path = OUTPUT_DIR / "comparisons",
) -> tuple[Path, Path]:
    imd = load_imd(imd_path)
    ibtracs = load_ibtracs(ibtracs_path)
    observations, matched_imd, matched_ibtracs = _select_storm_matches(imd, ibtracs)
    output_dir.mkdir(parents=True, exist_ok=True)
    observations_path = output_dir / "imd_ibtracs_observations.csv"
    report_path = output_dir / "imd_ibtracs_report.json"
    observations.to_csv(observations_path, index=False)

    report: dict[str, Any] = {
        "sources": {
            "imd_rows": len(imd),
            "imd_storms": int(imd["storm_id"].nunique()),
            "ibtracs_rows": len(ibtracs),
            "ibtracs_storms": int(ibtracs["storm_id"].nunique()),
        },
        "matching": {
            "matched_storms": len(matched_imd),
            "unmatched_imd_storms": int(imd["storm_id"].nunique() - len(matched_imd)),
            "unmatched_ibtracs_storms": int(
                ibtracs["storm_id"].nunique() - len(matched_ibtracs)
            ),
            "matched_observations": int(
                observations["ibtracs_timestamp"].notna().sum()
            )
            if not observations.empty
            else 0,
        },
        "differences": {
            "position_mae_km": _mean_absolute_error(
                observations, "position_difference_km"
            )
            if not observations.empty
            else None,
            "wind_mae_kt": _mean_absolute_error(
                observations, "wind_difference_kt"
            )
            if not observations.empty
            else None,
            "pressure_mae_hpa": _mean_absolute_error(
                observations, "pressure_difference_hpa"
            )
            if not observations.empty
            else None,
        },
        "matching_rules": {
            "candidate_year": "IMD year equals IBTrACS season",
            "named_storms": "normalized storm names must match",
            "observation_time_tolerance_hours": MATCH_TOLERANCE.total_seconds() / 3600,
            "maximum_track_distance_km": MAX_TRACK_DISTANCE_KM,
            "minimum_storm_track_coverage": 0.3,
            "wind_pressure_priority": "IBTrACS New Delhi values, then WMO values",
        },
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return observations_path, report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imd", type=Path, default=IMD_PATH)
    parser.add_argument("--ibtracs", type=Path, default=IBTRACS_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "comparisons")
    args = parser.parse_args()
    outputs = compare_sources(args.imd, args.ibtracs, args.output_dir)
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
