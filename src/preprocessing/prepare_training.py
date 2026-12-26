"""Prepare a leakage-safe training extract from the merged IBTrACS dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from config import OUTPUT_DIR


START_YEAR = 2010


def prepare_training_data(
    merged_path: Path = OUTPUT_DIR / "processed" / "ibtracs_imd_merged.csv",
) -> pd.DataFrame:
    frame = pd.read_csv(merged_path, parse_dates=["timestamp"], low_memory=False)
    frame = frame[frame["season"] >= START_YEAR].copy()
    frame = frame[
        frame["analysis_wind_imputed"].eq(False)
        & frame["analysis_pressure_imputed"].eq(False)
    ].copy()
    frame["wind_kt"] = pd.to_numeric(frame["analysis_wind_kt"], errors="coerce")
    frame["pressure_hpa"] = pd.to_numeric(
        frame["analysis_pressure_hpa"], errors="coerce"
    )
    frame["grade"] = frame["imd_grade"].astype("string").str.strip()
    frame.loc[frame["grade"].eq(""), "grade"] = pd.NA
    frame = frame.dropna(
        subset=[
            "storm_id",
            "timestamp",
            "latitude",
            "longitude",
            "wind_kt",
            "pressure_hpa",
        ]
    )
    columns = [
        "storm_id",
        "season",
        "name",
        "timestamp",
        "latitude",
        "longitude",
        "wind_kt",
        "pressure_hpa",
        "grade",
        "analysis_wind_source",
        "analysis_pressure_source",
        "analysis_wind_imputed",
        "analysis_pressure_imputed",
    ]
    return frame[columns].sort_values(["storm_id", "timestamp"]).reset_index(drop=True)


def write_training_data(
    merged_path: Path = OUTPUT_DIR / "processed" / "ibtracs_imd_merged.csv",
    output_path: Path = OUTPUT_DIR / "processed" / "ibtracs_training_2010_onward.csv",
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prepare_training_data(merged_path).to_csv(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=OUTPUT_DIR / "processed" / "ibtracs_imd_merged.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR / "processed" / "ibtracs_training_2010_onward.csv",
    )
    args = parser.parse_args()
    print(write_training_data(args.input, args.output))


if __name__ == "__main__":
    main()
