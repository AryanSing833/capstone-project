"""Read-only inspection of the supplied cyclone datasets.

The inspector deliberately does not infer a unified schema or merge records.
Those operations require validated source-specific units and identifiers.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

try:
    import xarray as xr
except ImportError:  # Optional until NetCDF inspection is requested.
    xr = None

from config import ADT_PATH, IBTRACS_PATH, IMD_PATH, OUTPUT_DIR


def _json_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return value


def inspect_imd(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"present": False, "path": str(path), "error": "File not found"}

    workbook = pd.ExcelFile(path)
    sheets: list[dict[str, Any]] = []
    total_rows = 0
    valid_years: list[str] = []
    required_columns = {"Name", "Basin of origin"}
    for sheet in workbook.sheet_names:
        frame = pd.read_excel(path, sheet_name=sheet)
        columns = {str(column) for column in frame.columns}
        is_data_sheet = required_columns.issubset(columns)
        total_rows += len(frame)
        date_column = next(
            (column for column in frame.columns if "date" in str(column).lower()),
            None,
        )
        date_values = pd.to_datetime(frame[date_column], errors="coerce") if date_column else pd.Series(dtype="datetime64[ns]")
        sheets.append(
            {
                "sheet": sheet,
                "rows": len(frame),
                "columns": [str(column) for column in frame.columns],
                "is_data_sheet": is_data_sheet,
                "missing_values": {
                    str(column): int(value)
                    for column, value in frame.isna().sum().items()
                },
                "date_min": _json_value(date_values.min()) if date_values.notna().any() else None,
                "date_max": _json_value(date_values.max()) if date_values.notna().any() else None,
            }
        )
        if is_data_sheet:
            valid_years.append(sheet)

    return {
        "present": True,
        "path": str(path),
        "format": "xlsx",
        "sheets": len(workbook.sheet_names),
        "data_sheets": len(valid_years),
        "available_years": valid_years,
        "rows": total_rows,
        "data_rows": sum(item["rows"] for item in sheets if item["is_data_sheet"]),
        "important_columns": sorted(required_columns | {
            "Date(DD/MM/YYYY)",
            "Time (UTC)",
            "Latitude (lat.)",
            "Longitude (lon.)",
            "Estimated Central Pressure (hPa) [or \"E.C.P\"]",
            "Maximum Sustained Surface Wind (kt) ",
            "Grade (text)",
        }),
        "sheet_details": sheets,
        "notes": [
            "The workbook uses one annual sheet per year.",
            "Rows with blank serial numbers occur within a storm track and must be assigned an explicit storm identifier during preprocessing.",
            "Wind is labelled maximum sustained surface wind in knots; averaging convention must be confirmed from IMD documentation.",
        ],
    }


def inspect_ibtracs(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "present": False,
            "path": str(path),
            "error": "Required IBTrACS CSV not found",
        }
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(65536)
    dialect = csv.Sniffer().sniff(sample)
    sample_rows = list(csv.reader(sample.splitlines(), dialect))
    columns = sample_rows[0]
    units = sample_rows[1] if len(sample_rows) > 1 else []
    frame = pd.read_csv(path, skiprows=[1], low_memory=False)
    frame["ISO_TIME"] = pd.to_datetime(frame["ISO_TIME"], errors="coerce")
    return {
        "present": True,
        "path": str(path),
        "format": "csv",
        "columns": columns,
        "rows": len(frame),
        "missing_values": {
            str(column): int(value) for column, value in frame.isna().sum().items()
        },
        "delimiter": dialect.delimiter,
        "available_years": sorted(frame["SEASON"].dropna().astype(int).unique().tolist()),
        "storm_count": int(frame["SID"].nunique()),
        "basins": sorted(frame["BASIN"].dropna().unique().tolist()),
        "subbasins": sorted(frame["SUBBASIN"].dropna().unique().tolist()),
        "timestamp": {
            "column": "ISO_TIME",
            "min": _json_value(frame["ISO_TIME"].min()),
            "max": _json_value(frame["ISO_TIME"].max()),
        },
        "coordinates": {
            "latitude_column": "LAT",
            "longitude_column": "LON",
            "latitude_min": _json_value(pd.to_numeric(frame["LAT"], errors="coerce").min()),
            "latitude_max": _json_value(pd.to_numeric(frame["LAT"], errors="coerce").max()),
            "longitude_min": _json_value(pd.to_numeric(frame["LON"], errors="coerce").min()),
            "longitude_max": _json_value(pd.to_numeric(frame["LON"], errors="coerce").max()),
        },
        "units_row": dict(zip(columns, units)),
        "important_columns": [
            "SID", "SEASON", "BASIN", "SUBBASIN", "NAME", "ISO_TIME",
            "LAT", "LON", "WMO_WIND", "WMO_PRES", "NEWDELHI_WIND",
            "NEWDELHI_PRES", "NEWDELHI_GRADE",
        ],
        "notes": [
            "The second CSV row contains units or variable descriptions and is excluded from data records.",
            "IBTrACS contains multiple agency estimates; IMD/New Delhi fields must be compared explicitly rather than blindly combined.",
        ],
    }


def inspect_adt(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"present": False, "path": str(path), "error": "File not found"}
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        netcdf_members = [
            member for member in members if member.name.lower().endswith((".nc", ".nc4"))
        ]
        result: dict[str, Any] = {
            "present": True,
            "path": str(path),
            "format": "tar.gz",
            "archive_members": len(members),
            "netcdf_files": len(netcdf_members),
            "sample_netcdf_files": [member.name for member in netcdf_members[:10]],
        }
        if netcdf_members and xr is not None:
            sample = netcdf_members[0]
            extracted = archive.extractfile(sample)
            if extracted is not None:
                file_descriptor, temporary_path = tempfile.mkstemp(suffix=".nc")
                os.close(file_descriptor)
                try:
                    Path(temporary_path).write_bytes(extracted.read())
                    dataset = xr.open_dataset(temporary_path, engine="netcdf4")
                    result["sample_netcdf"] = {
                        "file": sample.name,
                        "dimensions": {key: int(value) for key, value in dataset.sizes.items()},
                        "variables": sorted(dataset.variables),
                        "attributes": {
                            str(key): _json_value(value)
                            for key, value in dataset.attrs.items()
                        },
                    }
                    dataset.close()
                finally:
                    Path(temporary_path).unlink(missing_ok=True)
        elif netcdf_members:
            result["netcdf_note"] = "Install xarray and netCDF4 to inspect variables."
        return result


def inspect_sources(
    imd_path: Path = IMD_PATH,
    ibtracs_path: Path = IBTRACS_PATH,
    adt_path: Path = ADT_PATH,
) -> dict[str, Any]:
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": {
            "imd": inspect_imd(imd_path),
            "ibtracs": inspect_ibtracs(ibtracs_path),
            "adt_hursat": inspect_adt(adt_path),
        },
        "integration_status": {
            "imd_is_primary_target_source": True,
            "ibtracs_can_be_integrated": ibtracs_path.exists(),
            "adt_can_be_matched_after_metadata_check": adt_path.exists(),
            "era5_used": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imd", type=Path, default=IMD_PATH)
    parser.add_argument("--ibtracs", type=Path, default=IBTRACS_PATH)
    parser.add_argument("--adt", type=Path, default=ADT_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "dataset_inspection.json")
    args = parser.parse_args()
    report = inspect_sources(args.imd, args.ibtracs, args.adt)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=_json_value), encoding="utf-8")
    print(json.dumps(report, indent=2, default=_json_value))


if __name__ == "__main__":
    main()
