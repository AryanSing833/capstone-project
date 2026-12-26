import pandas as pd

from src.preprocessing.merge_sources import _interpolate_with_flags


def test_interpolation_is_limited_and_marks_only_filled_values():
    frame = pd.DataFrame(
        {
            "storm_id": ["a", "a", "a", "a", "a"],
            "value": [10.0, None, None, 40.0, None],
        }
    )

    filled, flags = _interpolate_with_flags(frame, "value")

    assert filled.tolist() == [10.0, 20.0, 30.0, 40.0, 40.0]
    assert flags.tolist() == [False, True, True, False, True]
