import json
from pathlib import Path

from src.inspect_datasets import inspect_sources


ROOT = Path(__file__).resolve().parents[1]


def test_inspection_is_read_only_and_reports_missing_ibtracs(tmp_path):
    report = inspect_sources(
        ROOT / "78b4b0_Best_Tracks__Data__1982-2026_.xlsx",
        tmp_path / "ibtracs.NI.list.v04r01.csv",
        ROOT / "0307249.1.1.tar.gz",
    )
    assert report["sources"]["imd"]["present"] is True
    assert report["sources"]["ibtracs"]["present"] is False
    assert report["sources"]["adt_hursat"]["netcdf_files"] > 0
    assert not (tmp_path / "ibtracs.NI.list.v04r01.csv").exists()


def test_inspection_reports_ibtracs_when_present():
    report = inspect_sources(
        ROOT / "78b4b0_Best_Tracks__Data__1982-2026_.xlsx",
        ROOT / "ibtracs.NI.list.v04r01.csv",
        ROOT / "0307249.1.1.tar.gz",
    )
    ibtracs = report["sources"]["ibtracs"]
    assert ibtracs["present"] is True
    assert ibtracs["rows"] > 0
    assert ibtracs["storm_count"] > 0
    assert "NI" in ibtracs["basins"]
    assert ibtracs["coordinates"]["latitude_column"] == "LAT"
