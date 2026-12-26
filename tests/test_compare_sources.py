import pandas as pd


def test_compare_sources_matches_tracks_and_reports_differences():
    imd = pd.DataFrame(
        {
            "storm_id": ["imd-1", "imd-1"],
            "year": [2020, 2020],
            "name": ["NISARGA", "NISARGA"],
            "timestamp": ["2020-06-01 00:00", "2020-06-01 06:00"],
            "latitude": [10.0, 10.5],
            "longitude": [80.0, 80.5],
            "wind_kt": [40.0, 50.0],
            "pressure_hpa": [990.0, 985.0],
        }
    )
    ibtracs = pd.DataFrame(
        {
            "storm_id": ["ib-1", "ib-1"],
            "season": [2020, 2020],
            "name": ["NISARGA", "NISARGA"],
            "timestamp": ["2020-06-01 00:00", "2020-06-01 06:00"],
            "latitude": [10.1, 10.6],
            "longitude": [80.1, 80.6],
            "imd_wind_kt": [42.0, 48.0],
            "imd_pressure_hpa": [991.0, 983.0],
            "wmo_wind_kt": [41.0, 49.0],
            "wmo_pressure_hpa": [992.0, 984.0],
        }
    )
    from src.preprocessing.compare_sources import _select_storm_matches

    matched, imd_ids, ib_ids = _select_storm_matches(imd, ibtracs)

    assert imd_ids == {"imd-1"}
    assert ib_ids == {"ib-1"}
    assert len(matched) == 2
    assert matched["wind_difference_kt"].tolist() == [-2.0, 2.0]
