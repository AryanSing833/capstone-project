"""Tests for the helpers of src/rmps/train.py (no training is run here)."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from src.rmps.train import (  # noqa: E402
    _build_stress_frame,
    _mean_r_star_when_reconstructed,
    _validate_stress_match,
    interval_coverage,
    reg_metrics,
    ri_metrics,
    split_segments,
)


def _labels():
    t = pd.to_datetime(["2003-01-01 00", "2003-01-01 03", "2003-01-01 06", "2003-01-01 18", "2003-01-01 21",
                        "2004-05-01 00", "2004-05-01 03"], format="%Y-%m-%d %H")
    df = pd.DataFrame({"storm_id": ["A", "A", "A", "A", "A", "B", "B"],
                       "split": ["train"] * 5 + ["test"] * 2})
    return df, t.to_numpy().astype("datetime64[s]")


def test_segments_cover_split_and_break_on_gaps():
    df, t = _labels()
    segs = split_segments(df, t, "train", 3.0)
    assert [list(s) for s in segs] == [[0, 1, 2], [3, 4]]
    assert [list(s) for s in split_segments(df, t, "test", 3.0)] == [[5, 6]]


def test_segments_are_time_ordered_even_if_rows_are_not():
    df, t = _labels()
    perm = np.array([2, 0, 1, 4, 3, 6, 5])
    segs = split_segments(df.iloc[perm].reset_index(drop=True), t[perm], "train", 3.0)
    assert all(np.all(np.diff(t[perm][s]) > np.timedelta64(0, "s")) for s in segs)
    assert sorted(np.concatenate(segs).tolist()) == [0, 1, 2, 3, 4]


def test_reg_metrics_known_values_and_nan_skipped():
    y = np.array([10.0, 20.0, 30.0, np.nan])
    p = np.array([12.0, 18.0, 30.0, 99.0])
    m = reg_metrics(y, p)
    assert m["n"] == 3
    assert m["mae_kt"] == pytest.approx(4 / 3)
    assert m["rmse_kt"] == pytest.approx(np.sqrt(8 / 3))
    assert m["r2"] == pytest.approx(1 - 8 / 200)
    assert reg_metrics(np.array([np.nan]), np.array([1.0])) == {"n": 0}


def test_interval_and_ri_metrics():
    c = interval_coverage(np.array([0.0, 0.0]), np.array([0.5, 3.0]), np.array([1.0, 1.0]))
    assert c["within_1sigma"] == 0.5 and c["within_2sigma"] == 0.5
    r = ri_metrics(np.array([0.0, 1.0, np.nan]), np.array([0.2, 0.9, 0.5]))
    assert r["n"] == 2 and r["positives"] == 1 and r["roc_auc"] == 1.0
    assert r["brier"] == pytest.approx((0.04 + 0.01) / 2)


# Experiment 1 (docs/EXPERIMENT_01_RELIABILITY_AUDIT.md) -- stress_test() helpers ---------------------------------

def _stress_frame(r_star_pmw, altered):
    """A 4-row degraded-run frame ``d`` (index = row id) with one present modality, pmw, for the fix/tests below."""
    return pd.DataFrame({"row": [10, 11, 12, 13], "r_star_pmw": r_star_pmw}).set_index("row"), np.array(altered)


def test_mean_r_star_when_reconstructed_filters_to_altered_frames():
    # Old (buggy) behaviour averaged all 4 rows -> nanmean([0.9, 0.9, 0.1, 0.1]) = 0.5, hiding the drop under
    # the forced op. Only rows 12/13 are actually altered by this (modality, op); only those must be averaged.
    d, alt = _stress_frame([0.9, 0.9, 0.1, 0.1], [False, False, True, True])
    assert _mean_r_star_when_reconstructed(d, "pmw", alt) == pytest.approx(0.1)


def test_mean_r_star_when_reconstructed_none_when_nothing_altered():
    d, alt = _stress_frame([0.9, 0.9, 0.9, 0.9], [False, False, False, False])
    assert _mean_r_star_when_reconstructed(d, "pmw", alt) is None


def test_mean_r_star_when_reconstructed_none_when_altered_rows_all_nan():
    # r*_m is NaN wherever the modality was not reconstructed (not ``recon``) in the degraded run.
    d, alt = _stress_frame([0.9, 0.9, np.nan, np.nan], [False, False, True, True])
    assert _mean_r_star_when_reconstructed(d, "pmw", alt) is None


def test_validate_stress_match_passes_on_clean_one_to_one_data():
    clean_idx = pd.Index([1, 2, 3], name="row")
    deg_idx = pd.Index([1, 2, 3], name="row")
    _validate_stress_match(deg_idx, clean_idx, "pmw", "noise")  # must not raise


def test_validate_stress_match_detects_missing_rows():
    clean_idx = pd.Index([1, 2], name="row")
    deg_idx = pd.Index([1, 2, 3], name="row")       # row 3 in the degraded run has no clean counterpart
    with pytest.raises(RuntimeError, match="no matching clean row"):
        _validate_stress_match(deg_idx, clean_idx, "pmw", "noise")


def test_validate_stress_match_detects_duplicate_rows():
    clean_idx = pd.Index([1, 2, 2], name="row")     # row 2 appears twice in the clean set
    deg_idx = pd.Index([1, 2], name="row")
    with pytest.raises(RuntimeError, match="duplicate row"):
        _validate_stress_match(deg_idx, clean_idx, "pmw", "noise")


def _clean_and_degraded_for_build():
    clean = pd.DataFrame({
        "row": [10, 11], "pred_vmax_kt": [50.0, 60.0],
        "r_ir": [0.8, 0.8], "r_star_ir": [np.nan, np.nan], "w_ir": [0.3, 0.3],
        "r_pmw": [0.9, 0.9], "r_star_pmw": [np.nan, np.nan], "w_pmw": [0.4, 0.4],
    }).set_index("row")
    degraded = pd.DataFrame({
        "row": [10, 11], "storm_id": ["S1", "S1"], "time": ["2015010100", "2015010103"],
        "region": ["NIO", "NIO"], "vmax_kt": [55.0, 58.0], "pred_vmax_kt": [45.0, 61.0],
        "altered_pmw": [True, False],
        "r_ir": [0.8, 0.8], "r_star_ir": [np.nan, np.nan], "w_ir": [0.35, 0.3],
        "r_pmw": [np.nan, 0.9], "r_star_pmw": [0.2, np.nan], "w_pmw": [0.1, 0.4],
    }).set_index("row")
    return clean, degraded


def test_build_stress_frame_matches_rows_and_computes_errors():
    clean, degraded = _clean_and_degraded_for_build()
    alt = degraded["altered_pmw"].to_numpy()
    with_import = __import__("src.rmps.modalities", fromlist=["PRESENT_KEYS"])
    assert set(with_import.PRESENT_KEYS) >= {"ir", "pmw"}
    out = _build_stress_frame(degraded, clean, "pmw", "noise", alt)
    assert list(out["row"]) == [10, 11]
    assert (out["modality"] == "pmw").all() and (out["op"] == "noise").all()
    assert out.loc[out["row"] == 10, "altered_pmw"].item()
    assert not out.loc[out["row"] == 11, "altered_pmw"].item()
    # row 10: clean pred 50 vs actual 55 -> |err|=5; degraded pred 45 vs actual 55 -> |err|=10; delta = +5
    row10 = out[out["row"] == 10].iloc[0]
    assert row10["abs_err_clean"] == pytest.approx(5.0)
    assert row10["abs_err_degraded"] == pytest.approx(10.0)
    assert row10["delta_abs_err"] == pytest.approx(5.0)
    # every present modality's clean/degraded reliability and fusion weight is carried, not only the stressed one
    assert row10["r_ir_clean"] == pytest.approx(0.8) and row10["r_ir_degraded"] == pytest.approx(0.8)
    assert row10["r_pmw_clean"] == pytest.approx(0.9) and np.isnan(row10["r_pmw_degraded"])
    assert row10["r_star_pmw_degraded"] == pytest.approx(0.2)


def test_build_stress_frame_row_count_matches_input_exactly():
    clean, degraded = _clean_and_degraded_for_build()
    out = _build_stress_frame(degraded, clean, "pmw", "noise", degraded["altered_pmw"].to_numpy())
    assert len(out) == len(degraded)                              # one output row per degraded-run frame
    assert set(out["row"]) == set(degraded.index)                  # same rows, matched by id (Task 4)
