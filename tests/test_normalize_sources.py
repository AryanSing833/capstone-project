from pathlib import Path

from src.preprocessing.normalize_sources import load_ibtracs, load_imd


ROOT = Path(__file__).resolve().parents[1]


def test_imd_normalization_creates_valid_track_rows():
    frame = load_imd(ROOT / "78b4b0_Best_Tracks__Data__1982-2026_.xlsx")
    assert len(frame) > 0
    assert frame["storm_id"].nunique() > 0
    assert frame["timestamp"].notna().all()
    assert frame["latitude"].between(-90, 90).all()
    assert frame["year"].min() == 1982
    assert 1983 in frame["year"].unique()


def test_ibtracs_normalization_keeps_only_north_indian_ocean():
    frame = load_ibtracs(ROOT / "ibtracs.NI.list.v04r01.csv")
    assert len(frame) > 0
    assert frame["storm_id"].nunique() > 0
    assert frame["subbasin"].isin(["AS", "BB", "CS", "GM", "MM"]).all()
    assert frame["timestamp"].notna().all()
