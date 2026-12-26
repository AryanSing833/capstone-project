import tarfile
from pathlib import Path

import pandas as pd
from netCDF4 import Dataset

from src.preprocessing.integrate_adt import integrate_adt


def _write_adt_file(path: Path) -> None:
    with Dataset(path, "w") as dataset:
        dataset.createDimension("numRecs", 2)
        dataset.createDimension("char9", 9)
        dataset.createDimension("char6", 6)
        date = dataset.createVariable("Date", "S1", ("numRecs", "char9"))
        time = dataset.createVariable("Time", "S1", ("numRecs", "char6"))
        for variable, values in ((date, ["2020JAN01", "2020JAN01"]), (time, ["000000", "030000"])):
            variable[:] = [[character.encode() for character in value] for value in values]
        for name, values in {
            "Lat": [10.0, 10.5],
            "Lon": [80.0, 80.5],
            "WindSpeed": [35.0, 40.0],
            "MSLP": [990.0, 985.0],
            "FinalT": [3.0, 4.0],
        }.items():
            dataset.createVariable(name, "f4", ("numRecs",))[:] = values


def test_integrate_adt_matches_nearest_observations(tmp_path: Path):
    nc_path = tmp_path / "2020001N10080.nc"
    _write_adt_file(nc_path)
    archive_path = tmp_path / "adt.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(nc_path, arcname="data/2020001N10080.nc")
    track_path = tmp_path / "tracks.csv"
    pd.DataFrame(
        {
            "storm_id": ["2020001N10080", "2020001N10080"],
            "timestamp": ["2020-01-01 00:30:00", "2020-01-01 12:00:00"],
            "latitude": [10.0, 11.0],
            "longitude": [80.0, 81.0],
        }
    ).to_csv(track_path, index=False)

    result = integrate_adt(track_path, archive_path)

    assert result.loc[0, "adt_matched"]
    assert result.loc[0, "adt_wind_speed_kt"] == 35.0
    assert not result.loc[1, "adt_matched"]