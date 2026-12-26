"""Build an IBTrACS-centered dataset enriched with matched IMD observations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import IBTRACS_PATH, IMD_PATH, OUTPUT_DIR
from src.preprocessing.compare_sources import _select_storm_matches
from src.preprocessing.normalize_sources import load_ibtracs, load_imd


IMPUTATION_LIMIT = 2


def _interpolate_with_flags(
    frame: pd.DataFrame,
    column: str,
    group_column: str = "storm_id",
) -> tuple[pd.Series, pd.Series]:
    raw = pd.to_numeric(frame[column], errors="coerce")
    filled = raw.groupby(frame[group_column], sort=False).transform(
        lambda values: values.interpolate(
            limit=IMPUTATION_LIMIT,
            limit_direction="both",
        )
    )
    return filled, raw.isna() & filled.notna()


def _attach_imd_track(
    ibtracs: pd.DataFrame,
    imd: pd.DataFrame,
    matched_observations: pd.DataFrame,
) -> pd.DataFrame:
    pairs = matched_observations[
        ["ibtracs_storm_id", "imd_storm_id"]
    ].dropna().drop_duplicates()
    pair_map = dict(zip(pairs["ibtracs_storm_id"], pairs["imd_storm_id"]))
    result = ibtracs.copy()
    result["imd_storm_id"] = result["storm_id"].map(pair_map)
    result["imd_match_found"] = result["imd_storm_id"].notna()
    for column in (
        "imd_latitude",
        "imd_longitude",
        "imd_wind_from_track_kt",
        "imd_pressure_from_track_hpa",
        "imd_time_difference_hours",
        "imd_position_difference_km",
    ):
        result[column] = np.nan
    result["imd_grade"] = pd.Series(pd.NA, index=result.index, dtype="string")

    for ib_storm_id, imd_storm_id in pair_map.items():
        ib_mask = result["storm_id"].eq(ib_storm_id)
        ib_track = result.loc[ib_mask].sort_values("timestamp")
        imd_track = imd[imd["storm_id"].eq(imd_storm_id)].sort_values("timestamp")
        if imd_track.empty:
            continue
        attached = pd.merge_asof(
            ib_track[["timestamp"]],
            imd_track[
                [
                    "timestamp",
                    "latitude",
                    "longitude",
                    "wind_kt",
                    "pressure_hpa",
                    "grade",
                ]
            ].rename(columns={"timestamp": "imd_timestamp"}).sort_values(
                "imd_timestamp"
            ),
            left_on="timestamp",
            right_on="imd_timestamp",
            direction="nearest",
            tolerance=pd.Timedelta(hours=6),
        )
        attached.index = ib_track.index
        result.loc[attached.index, "imd_latitude"] = attached["latitude"]
        result.loc[attached.index, "imd_longitude"] = attached["longitude"]
        result.loc[attached.index, "imd_wind_from_track_kt"] = attached["wind_kt"]
        result.loc[attached.index, "imd_pressure_from_track_hpa"] = attached[
            "pressure_hpa"
        ]
        result.loc[attached.index, "imd_grade"] = attached["grade"]
        result.loc[attached.index, "imd_time_difference_hours"] = (
            (attached["imd_timestamp"] - result.loc[attached.index, "timestamp"])
            .abs()
            .dt.total_seconds()
            .div(3600)
        )
        result.loc[attached.index, "imd_position_difference_km"] = (
            np.sqrt(
                (
                    (result.loc[attached.index, "latitude"] - attached["latitude"])
                    * 111
                )
                ** 2
                + (
                    (result.loc[attached.index, "longitude"] - attached["longitude"])
                    * 111
                )
                ** 2
            )
        )
    return result


def build_merged_dataset(
    imd_path: Path = IMD_PATH,
    ibtracs_path: Path = IBTRACS_PATH,
) -> pd.DataFrame:
    imd = load_imd(imd_path)
    ibtracs = load_ibtracs(ibtracs_path)
    matched_observations, _, _ = _select_storm_matches(imd, ibtracs)
    result = _attach_imd_track(ibtracs, imd, matched_observations)

    result["analysis_wind_kt"] = result["wmo_wind_kt"].fillna(
        result["imd_wind_kt"]
    ).fillna(result["imd_wind_from_track_kt"])
    result["analysis_pressure_hpa"] = result["wmo_pressure_hpa"].fillna(
        result["imd_pressure_hpa"]
    ).fillna(result["imd_pressure_from_track_hpa"])
    result["analysis_wind_kt"], result["analysis_wind_imputed"] = (
        _interpolate_with_flags(result, "analysis_wind_kt")
    )
    result["analysis_pressure_hpa"], result["analysis_pressure_imputed"] = (
        _interpolate_with_flags(result, "analysis_pressure_hpa")
    )
    result["analysis_wind_source"] = np.select(
        [
            result["wmo_wind_kt"].notna(),
            result["imd_wind_kt"].notna(),
            result["imd_wind_from_track_kt"].notna(),
            result["analysis_wind_imputed"],
        ],
        ["IBTRACS_WMO", "IBTRACS_NEWDELHI", "IMD_TRACK", "INTERPOLATED"],
        default="MISSING",
    )
    result["analysis_pressure_source"] = np.select(
        [
            result["wmo_pressure_hpa"].notna(),
            result["imd_pressure_hpa"].notna(),
            result["imd_pressure_from_track_hpa"].notna(),
            result["analysis_pressure_imputed"],
        ],
        ["IBTRACS_WMO", "IBTRACS_NEWDELHI", "IMD_TRACK", "INTERPOLATED"],
        default="MISSING",
    )
    return result.sort_values(["storm_id", "timestamp"]).reset_index(drop=True)


def merge_sources(
    imd_path: Path = IMD_PATH,
    ibtracs_path: Path = IBTRACS_PATH,
    output_path: Path = OUTPUT_DIR / "processed" / "ibtracs_imd_merged.csv",
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    build_merged_dataset(imd_path, ibtracs_path).to_csv(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imd", type=Path, default=IMD_PATH)
    parser.add_argument("--ibtracs", type=Path, default=IBTRACS_PATH)
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR / "processed" / "ibtracs_imd_merged.csv",
    )
    args = parser.parse_args()
    print(merge_sources(args.imd, args.ibtracs, args.output))


if __name__ == "__main__":
    main()
