"""Normalize IMD and IBTrACS without changing the original source files."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from config import IBTRACS_PATH, IMD_PATH, OUTPUT_DIR


IMD_COLUMNS = {
    "Basin of origin": "basin",
    "BARBin of origin": "basin",
    "Name": "name",
    "Date(DD/MM/YYYY)": "date",
    "Date(DD-MM-YYYY)": "date",
    "Time (UTC)": "time_utc",
    "Latitude (lat.)": "latitude",
    "Latitude (lat)": "latitude",
    "Longitude (lon.)": "longitude",
    "longitude  (Long)": "longitude",
    "Longitude (Long)": "longitude",
    'Estimated Central Pressure (hPa) [or "E.C.P"]': "pressure_hpa",
    "Maximum Sustained Surface Wind (kt) ": "wind_kt",
    "Grade (text)": "grade",
}


def _combine_timestamp(dates: pd.Series, times: pd.Series) -> pd.Series:
    parsed_dates = pd.to_datetime(dates, errors="coerce", dayfirst=True)
    time_text = (
        times.astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(4)
    )
    return pd.to_datetime(
        parsed_dates.dt.strftime("%Y-%m-%d") + " " + time_text,
        format="%Y-%m-%d %H%M",
        errors="coerce",
    )


def load_imd(path: Path = IMD_PATH) -> pd.DataFrame:
    workbook = pd.ExcelFile(path)
    normalized: list[pd.DataFrame] = []
    for sheet in workbook.sheet_names:
        frame = workbook.parse(sheet)
        frame = frame.rename(columns=IMD_COLUMNS)
        if not {"name", "basin"}.issubset(frame.columns):
            continue
        missing = {"date", "time_utc", "latitude", "longitude"} - set(frame.columns)
        if missing:
            raise ValueError(f"IMD sheet {sheet} is missing required columns: {sorted(missing)}")
        frame["year"] = int(sheet)
        frame["storm_number"] = frame["Serial Number of system during year"].ffill()
        frame["name"] = frame["name"].ffill().fillna("UNNAMED")
        frame["basin"] = frame["basin"].ffill()
        frame["date"] = frame["date"].ffill()
        frame["storm_id"] = (
            frame["year"].astype(str)
            + "_"
            + frame["storm_number"].astype("string")
            + "_"
            + frame["name"].astype("string").str.strip()
        )
        frame["timestamp"] = _combine_timestamp(frame["date"], frame["time_utc"])
        for column in ("latitude", "longitude", "pressure_hpa", "wind_kt"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        normalized.append(
            frame[
                [
                    "storm_id", "year", "basin", "name", "timestamp",
                    "latitude", "longitude", "wind_kt", "pressure_hpa", "grade",
                ]
            ]
        )
    result = pd.concat(normalized, ignore_index=True)
    result = result.dropna(subset=["storm_id", "timestamp", "latitude", "longitude"])
    result = result[
        result["latitude"].between(-90, 90)
        & result["longitude"].between(-180, 180)
    ]
    return result.drop_duplicates(["storm_id", "timestamp"]).sort_values(
        ["storm_id", "timestamp"]
    ).reset_index(drop=True)


def load_ibtracs(path: Path = IBTRACS_PATH) -> pd.DataFrame:
    frame = pd.read_csv(path, skiprows=[1], low_memory=False)
    frame = frame[frame["BASIN"].eq("NI")].copy()
    frame["ISO_TIME"] = pd.to_datetime(frame["ISO_TIME"], errors="coerce")
    selected = frame.rename(
        columns={
            "SID": "storm_id",
            "SEASON": "season",
            "NAME": "name",
            "ISO_TIME": "timestamp",
            "SUBBASIN": "subbasin",
            "LAT": "latitude",
            "LON": "longitude",
            "WMO_WIND": "wmo_wind_kt",
            "WMO_PRES": "wmo_pressure_hpa",
            "NEWDELHI_WIND": "imd_wind_kt",
            "NEWDELHI_PRES": "imd_pressure_hpa",
            "NEWDELHI_GRADE": "imd_grade",
        }
    )
    columns = [
        "storm_id", "season", "subbasin", "name", "timestamp",
        "latitude", "longitude", "wmo_wind_kt", "wmo_pressure_hpa",
        "imd_wind_kt", "imd_pressure_hpa", "imd_grade",
    ]
    selected = selected[columns]
    for column in columns[6:]:
        if column not in {"timestamp", "name", "imd_grade"}:
            selected[column] = pd.to_numeric(selected[column], errors="coerce")
    selected = selected.dropna(subset=["storm_id", "timestamp", "latitude", "longitude"])
    selected = selected[
        selected["latitude"].between(-90, 90)
        & selected["longitude"].between(-180, 180)
    ]
    return selected.drop_duplicates(["storm_id", "timestamp"]).sort_values(
        ["storm_id", "timestamp"]
    ).reset_index(drop=True)


def normalize_sources(
    imd_path: Path = IMD_PATH,
    ibtracs_path: Path = IBTRACS_PATH,
    output_dir: Path = OUTPUT_DIR / "processed",
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    imd_output = output_dir / "imd_best_track.csv"
    ibtracs_output = output_dir / "ibtracs_ni.csv"
    load_imd(imd_path).to_csv(imd_output, index=False)
    load_ibtracs(ibtracs_path).to_csv(ibtracs_output, index=False)
    return imd_output, ibtracs_output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imd", type=Path, default=IMD_PATH)
    parser.add_argument("--ibtracs", type=Path, default=IBTRACS_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "processed")
    args = parser.parse_args()
    outputs = normalize_sources(args.imd, args.ibtracs, args.output_dir)
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
