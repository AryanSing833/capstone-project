"""Join ADT-HURSAT observations to normalized IBTrACS tracks."""

from __future__ import annotations

import argparse
import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from netCDF4 import Dataset

from config import ADT_PATH, OUTPUT_DIR


ADT_FEATURES = {
    "WindSpeed": "adt_wind_speed_kt",
    "MSLP": "adt_mslp_hpa",
    "FinalT": "adt_final_t",
    "RawT": "adt_raw_t",
    "CI": "adt_ci",
    "EyeT": "adt_eye_t",
    "CloudT": "adt_cloud_t",
    "EyeSize": "adt_eye_size_km",
    "ShearDist": "adt_shear_distance_km",
    "Land": "adt_land_flag",
}


def _values(dataset: Dataset, name: str, length: int) -> np.ndarray:
    if name not in dataset.variables:
        return np.full(length, np.nan)
    values = dataset.variables[name][:]
    if np.ma.isMaskedArray(values):
        values = values.filled(np.nan)
    return np.asarray(values)


def _text_values(dataset: Dataset, name: str, length: int) -> pd.Series:
    values = _values(dataset, name, length)
    if values.ndim == 2:
        return pd.Series(
            b"".join(bytes(character) for character in row).decode("utf-8")
            for row in values
        )
    return pd.Series(values).map(
        lambda value: value.decode("utf-8") if isinstance(value, bytes) else str(value)
    )


def _read_member(archive: tarfile.TarFile, member: tarfile.TarInfo) -> pd.DataFrame:
    payload = archive.extractfile(member)
    if payload is None:
        return pd.DataFrame()
    with Dataset("inmemory.nc", memory=payload.read()) as dataset:
        if "Date" not in dataset.variables or "Time" not in dataset.variables:
            return pd.DataFrame()
        length = len(dataset.dimensions["numRecs"])
        frame = pd.DataFrame(
            {
                "storm_id": Path(member.name).stem,
                "timestamp": pd.to_datetime(
                    _text_values(dataset, "Date", length)
                    + _text_values(dataset, "Time", length),
                    format="%Y%b%d%H%M%S",
                    errors="coerce",
                ),
                "adt_latitude": _values(dataset, "Lat", length),
                "adt_longitude": _values(dataset, "Lon", length),
            }
        )
        for source, target in ADT_FEATURES.items():
            frame[target] = _values(dataset, source, length)
    return frame.dropna(subset=["timestamp"])


def load_adt_tracks(path: Path = ADT_PATH, storm_ids: set[str] | None = None) -> pd.DataFrame:
    rows = []
    with tarfile.open(path, "r:gz") as archive:
        for member in archive.getmembers():
            if not member.isfile() or not member.name.lower().endswith((".nc", ".nc4")):
                continue
            storm_id = Path(member.name).stem
            if storm_ids is not None and storm_id not in storm_ids:
                continue
            frame = _read_member(archive, member)
            if not frame.empty:
                rows.append(frame)
    if not rows:
        return pd.DataFrame(columns=["storm_id", "timestamp", *ADT_FEATURES.values()])
    return pd.concat(rows, ignore_index=True).sort_values(
        ["storm_id", "timestamp"]
    ).reset_index(drop=True)


def integrate_adt(
    ibtracs_path: Path,
    adt_path: Path = ADT_PATH,
    output_path: Path | None = None,
    tolerance: str = "3h",
) -> pd.DataFrame:
    tracks = pd.read_csv(ibtracs_path, parse_dates=["timestamp"])
    adt = load_adt_tracks(adt_path, set(tracks["storm_id"]))
    if adt.empty:
        tracks["adt_matched"] = False
        result = tracks
    else:
        matched = []
        for storm_id, track in tracks.groupby("storm_id", sort=False):
            observations = adt[adt["storm_id"].eq(storm_id)]
            if observations.empty:
                track = track.copy()
                for column in adt.columns:
                    if column not in {"storm_id", "timestamp"}:
                        track[column] = np.nan
                track["adt_matched"] = False
            else:
                track = pd.merge_asof(
                    track.sort_values("timestamp"),
                    observations.sort_values("timestamp").drop(columns="storm_id"),
                    on="timestamp",
                    direction="nearest",
                    tolerance=pd.Timedelta(tolerance),
                )
                track["adt_matched"] = track["adt_wind_speed_kt"].notna()
            matched.append(track)
        result = pd.concat(matched, ignore_index=True).sort_values(
            ["storm_id", "timestamp"]
        )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output_path, index=False)
    return result.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ibtracs", type=Path, default=OUTPUT_DIR / "processed" / "ibtracs_ni.csv")
    parser.add_argument("--adt", type=Path, default=ADT_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "processed" / "ibtracs_ni_adt.csv")
    args = parser.parse_args()
    result = integrate_adt(args.ibtracs, args.adt, args.output)
    print(f"wrote {args.output} ({len(result)} rows, {int(result['adt_matched'].sum())} ADT matches)")


if __name__ == "__main__":
    main()