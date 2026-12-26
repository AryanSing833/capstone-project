import pandas as pd

from src.preprocessing.prepare_training import prepare_training_data


def test_prepare_training_excludes_imputed_rows_and_maps_analysis_fields(tmp_path):
    source = tmp_path / "merged.csv"
    pd.DataFrame(
        {
            "season": [2010, 2010, 2009],
            "storm_id": ["a", "a", "b"],
            "name": ["A", "A", "B"],
            "timestamp": ["2010-01-01 00:00"] * 2 + ["2009-01-01 00:00"],
            "latitude": [10.0, 10.5, 11.0],
            "longitude": [80.0, 80.5, 81.0],
            "analysis_wind_kt": [40.0, 45.0, 50.0],
            "analysis_pressure_hpa": [990.0, 985.0, 980.0],
            "imd_grade": ["CS", "CS", "CS"],
            "analysis_wind_source": ["IBTRACS_WMO"] * 3,
            "analysis_pressure_source": ["IBTRACS_WMO"] * 3,
            "analysis_wind_imputed": [False, True, False],
            "analysis_pressure_imputed": [False, False, False],
        }
    ).to_csv(source, index=False)

    result = prepare_training_data(source)

    assert len(result) == 1
    assert result.loc[0, "wind_kt"] == 40.0
    assert result.loc[0, "pressure_hpa"] == 990.0
    assert result.loc[0, "grade"] == "CS"
