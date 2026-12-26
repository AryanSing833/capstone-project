# Experiment 2 -- Reliability Calibration & Adaptive Fusion Audit

## 1. Objective and methodology

Read-only statistical analysis of Experiment 1's per-frame stress audit (`per_frame_stress_audit.csv`,
8680 rows: 4 modalities x 5 degradation operations x 434 test frames). No model was loaded,
no training occurred, and no Experiment 1 input or output file was modified (verified below). Analysis
restricts to frames where the audited modality's `altered_{m}` flag is `True` on that (modality, op)
iteration -- the same "altered frames" convention Experiment 1's own aggregate statistics already use --
so results are directly comparable to the Experiment 1 aggregate table.

## 2. Input data and provenance

- `C:\Users\aryan\Downloads\CAPSTONE PROJECT\outputs\models\rmps\nio_chrono_v1\stress_frames\per_frame_stress_audit.csv` (8680 rows)
- `C:\Users\aryan\Downloads\CAPSTONE PROJECT\outputs\analysis\nio_chrono_v1\experiment01_aggregate_stress_metrics.json`
- `C:\Users\aryan\Downloads\CAPSTONE PROJECT\outputs\analysis\nio_chrono_v1\experiment01_run_report.json`
- `C:\Users\aryan\Downloads\CAPSTONE PROJECT\outputs\models\rmps\nio_chrono_v1\predictions_test.csv` (schema reference only)
- `C:\Users\aryan\Downloads\CAPSTONE PROJECT\outputs\models\rmps\nio_chrono_v1\metrics.json` (schema reference only)

## 3. Data integrity checks (Phase 1)

- Row count: 8680 / expected 8680 -- MATCH.
- Modalities present: ['ir', 'pmw', 'vis', 'wv'] -- MATCH.
- Operations present: ['blur', 'contamination', 'invert', 'noise', 'remove'] -- MATCH.
- Duplicate (row, modality, op) combinations: 0.
- Test storms covered: 10 (201501I, 201502I, 201503I, 201504I, 201505I, 201601I, 201602I, 201603I, 201604I, 201605I).
- All 8680 rows were reconstructed 1:1 into the per-row "own modality" view used below (no rows dropped).
- `altered_{m}` is populated only on the iteration where `m` is the tested modality; it is legitimately
  `NaN`, not missing data, on every other modality's rows for that iteration (see
  `phase1_schema_integrity.json -> altered_flag_consistency`).
- Missing-reliability rates by modality. **Denominator check (corrected):** these percentages are
  computed over all 8,680 audit rows (4 modalities x 5 operations x 434 frames stacked together), not
  over only that modality's own altered frames -- confirmed directly from the generating code
  (`df[r_{m}_degraded].isna().mean() * 100` on the full, unfiltered table) and from the arithmetic
  itself: IR/WV/PMW's 5.0000% is exactly 434/8680, i.e. only the 434 rows where that modality's own
  `remove` op forces its score undefined. VIS's 23.6060% is **not** directly comparable to the other
  three for that reason: VIS has a structural, real-world missingness (the channel is unavailable or
  constant at night) that affects its reliability score on *every* row touching that underlying frame --
  including the 15 of 20 modality/op combinations where a different modality was the one actually being
  degraded and VIS itself was left clean. So VIS's 23.6060% mixes (a) that night-time gap bleeding into
  rows where VIS was not even the tested modality, plus (b) its own `remove`-op rows. The per-op, altered-
  frames-only view in Section 4 below (`pct_r_degraded_missing` in `reliability_summary.csv`) isolates
  this correctly per modality and operation and is the more informative comparison across modalities:
| modality | pct_missing_r_clean (all rows) | pct_missing_r_degraded (all rows) |
|---|---|---|
| ir | 0.0000 | 5.0000 |
| wv | 0.0000 | 5.0000 |
| vis | 19.5853 | 23.6060 |
| pmw | 0.0000 | 5.0000 |

Full machine-readable detail: `phase1_schema_integrity.json`.

## 4. Reliability response findings (Phase 2)

| modality | op | n_frames | mean_r_clean | mean_r_degraded | mean_r_change | pct_frames_r_decreased |
|---|---|---|---|---|---|---|
| ir | remove | 434 | 0.9987 |  |  |  |
| ir | noise | 434 | 0.9987 | 0.5399 | -0.4587 | 100.0000 |
| ir | contamination | 434 | 0.9987 | 0.9479 | -0.0507 | 94.0092 |
| ir | blur | 434 | 0.9987 | 0.9988 | 0.0002 | 48.3871 |
| ir | invert | 434 | 0.9987 | 0.3743 | -0.6243 | 100.0000 |
| wv | remove | 434 | 0.9966 |  |  |  |
| wv | noise | 434 | 0.9966 | 0.9959 | -0.0007 | 78.5714 |
| wv | contamination | 434 | 0.9966 | 0.9933 | -0.0033 | 75.3456 |
| wv | blur | 434 | 0.9966 | 0.9959 | -0.0007 | 94.7005 |
| wv | invert | 434 | 0.9966 | 0.2137 | -0.7829 | 100.0000 |
| vis | remove | 434 | 0.9976 |  |  |  |
| vis | noise | 434 | 0.9976 | 0.2623 | -0.7353 | 98.8539 |
| vis | contamination | 434 | 0.9976 | 0.6275 | -0.3701 | 90.5444 |
| vis | blur | 434 | 0.9976 | 0.9977 | 0.0001 | 16.9054 |
| vis | invert | 434 | 0.9976 | 0.4668 | -0.5308 | 99.1404 |
| pmw | remove | 434 | 0.9974 |  |  |  |
| pmw | noise | 434 | 0.9974 | 0.1126 | -0.8848 | 100.0000 |
| pmw | contamination | 434 | 0.9974 | 0.8929 | -0.1045 | 99.7696 |
| pmw | blur | 434 | 0.9974 | 0.8332 | -0.1642 | 92.8571 |
| pmw | invert | 434 | 0.9974 | 0.1424 | -0.8550 | 100.0000 |

- Clean-input reliability is near-saturated across all four modalities (mean clean r mostly 0.96-1.00; see
  Phase 5), so nearly all of the signal in this table comes from the *degraded* column.
- `remove` yields no degraded reliability score for any modality by construction (`r_{m}_degraded` is
  undefined when the modality itself is absent) -- shown as missing, not fabricated.
- VIS reliability is **not** generally corruption-insensitive: it shows a large drop under `noise`
  (-0.7353), `contamination` (-0.3701, the largest-magnitude contamination drop of any modality), and
  `invert` (-0.5308). It is comparatively insensitive only to `blur` (+0.0001, on par with IR's +0.0002
  and much smaller than WV's -0.0007 or PMW's -0.1642). So VIS's apparent "insensitivity" in earlier
  framing was driven by one operation (`blur`), not a general property across all five operations.

Full table: `reliability_summary.csv`.

## 5. Adaptive fusion findings (Phase 3)

| modality | op | n_frames | mean_w_clean | mean_w_degraded | mean_abs_weight_change | mean_pct_weight_change | corr_r_change_vs_w_change_pearson |
|---|---|---|---|---|---|---|---|
| ir | remove | 434 | 0.0483 | 0.0719 | 0.0236 | 166.5849 |  |
| ir | noise | 434 | 0.0483 | 0.0973 | 0.0490 | 382.1491 | -0.8235 |
| ir | contamination | 434 | 0.0483 | 0.0532 | 0.0048 | 62.9565 | -0.4957 |
| ir | blur | 434 | 0.0483 | 0.0477 | -0.0007 | -0.7348 | -0.3786 |
| ir | invert | 434 | 0.0483 | 0.1038 | 0.0554 | 536.7964 | -0.0727 |
| wv | remove | 434 | 0.4055 | 0.4174 | 0.0119 | 6.1277 |  |
| wv | noise | 434 | 0.4055 | 0.4078 | 0.0023 | 0.7502 | 0.1571 |
| wv | contamination | 434 | 0.4055 | 0.4030 | -0.0025 | -0.0122 | 0.0953 |
| wv | blur | 434 | 0.4055 | 0.4045 | -0.0010 | -0.4046 | 0.1006 |
| wv | invert | 434 | 0.4055 | 0.3472 | -0.0583 | -10.3089 | -0.0686 |
| vis | remove | 434 | 0.0980 | 0.1078 | 0.0098 | 25.7590 |  |
| vis | noise | 434 | 0.0980 | 0.0649 | -0.0330 | -40.8823 | 0.5473 |
| vis | contamination | 434 | 0.0980 | 0.1705 | 0.0725 | 104.3555 | -0.3938 |
| vis | blur | 434 | 0.0980 | 0.0985 | 0.0005 | 0.9446 | -0.0317 |
| vis | invert | 434 | 0.0980 | 0.1413 | 0.0433 | 66.9378 | -0.6379 |
| pmw | remove | 434 | 0.4482 | 0.4368 | -0.0113 | -2.0265 |  |
| pmw | noise | 434 | 0.4482 | 0.3001 | -0.1480 | -33.3573 | -0.1558 |
| pmw | contamination | 434 | 0.4482 | 0.4329 | -0.0153 | -3.4602 | 0.2603 |
| pmw | blur | 434 | 0.4482 | 0.4554 | 0.0073 | 1.9681 | 0.5398 |
| pmw | invert | 434 | 0.4482 | 0.3558 | -0.0924 | -20.6826 | 0.0696 |

- Of 16 (modality, op) pairs with a defined reliability-change/weight-change correlation,
  7 (44%) show a positive correlation
  (weight tends to fall when reliability falls) -- not a consistent majority,
  so adaptive down-weighting is only inconsistently observed
  across modalities and operations, per the raw correlations in `fusion_summary.csv` (no causal claim is made).
- Per the data itself (not assumed): a reliability decrease does **not** always accompany a weight decrease --
  see rows in `fusion_summary.csv` with a negative or near-zero correlation for a counter-example.
- Under `remove`, where the reliability score is undefined, the fusion mechanism nonetheless assigns a
  materially different weight than the clean run -- but the direction is **not** uniformly lower: mean
  weight *increased* for IR (0.0483 -> 0.0719), WV (0.4055 -> 0.4174), and VIS (0.0980 -> 0.1078), and
  *decreased* only for PMW (0.4482 -> 0.4368). So the weight response to `remove` is inconsistent in
  direction across modalities, and (since the reliability score is undefined for all four under `remove`)
  it is clearly **not** mediated solely through the reliability score for that modality.
- **Percentage vs. absolute weight change:** `mean_pct_weight_change` in the table above can be
  misleading when the clean baseline weight is small. IR's clean weight is only 0.0483, so even a modest
  absolute change (e.g. +0.0554 under `invert`) reads as a dramatic +536.8%; WV and PMW start from much
  larger baselines (~0.41-0.45) where the same absolute change would register as a small percentage. The
  `mean_abs_weight_change` column added to the table above should be read alongside, or in preference to,
  the percentage column when comparing modalities.

Full table: `fusion_summary.csv`.

## 6. Reliability-error relationship (Phase 4)

Correlations below are reported with sample size; Pearson and Spearman are both given since the
relationship need not be linear or monotonic-only-in-one-sense. **No causal claim is made** -- these are
observational correlations from one checkpoint's forced-corruption stress test, not an intervention study
with other factors held fixed.

| modality | op | n_frames | mean_delta_abs_err_kt | pearson_r_degraded_vs_abs_err_degraded | spearman_r_degraded_vs_abs_err_degraded |
|---|---|---|---|---|---|
| ir | remove | 434 | 0.1056 |  |  |
| ir | noise | 434 | -0.0156 | -0.3764 | -0.3918 |
| ir | contamination | 434 | 0.0920 | 0.1728 | 0.0644 |
| ir | blur | 434 | -0.0033 | 0.0241 | -0.0564 |
| ir | invert | 434 | 0.4977 | -0.1197 | -0.0686 |
| wv | remove | 434 | -0.3913 |  |  |
| wv | noise | 434 | 0.1623 | -0.0324 | -0.0872 |
| wv | contamination | 434 | -0.0913 | -0.1934 | -0.1225 |
| wv | blur | 434 | 0.0555 | -0.0282 | -0.0433 |
| wv | invert | 434 | 0.3830 | -0.1140 | -0.1825 |
| vis | remove | 434 | -0.1395 |  |  |
| vis | noise | 434 | -0.0714 | -0.1604 | -0.0644 |
| vis | contamination | 434 | 0.4474 | 0.1248 | 0.0617 |
| vis | blur | 434 | -0.0033 | 0.0005 | -0.1753 |
| vis | invert | 434 | -0.2158 | -0.1113 | -0.0420 |
| pmw | remove | 434 | 5.1219 |  |  |
| pmw | noise | 434 | 4.6163 | -0.3098 | -0.2982 |
| pmw | contamination | 434 | 1.3018 | 0.0434 | -0.1725 |
| pmw | blur | 434 | 3.5372 | 0.2460 | 0.1553 |
| pmw | invert | 434 | 3.5664 | -0.0579 | -0.0566 |

### Storm-clustered bootstrap 95% CIs (2000 resamples, resampling the 10 test storms with replacement)

| modality | op | relationship | point_estimate | ci_low | ci_high | n_storms |
|---|---|---|---|---|---|---|
| ir | remove | r_degraded_vs_abs_err_degraded__pearson |  |  |  | 10 |
| ir | remove | r_change_vs_delta_abs_err__pearson |  |  |  | 10 |
| ir | noise | r_degraded_vs_abs_err_degraded__pearson | -0.3764 | -0.5448 | -0.1241 | 10 |
| ir | noise | r_change_vs_delta_abs_err__pearson | -0.0224 | -0.6598 | 0.3498 | 10 |
| ir | contamination | r_degraded_vs_abs_err_degraded__pearson | 0.1728 | -0.0292 | 0.3135 | 10 |
| ir | contamination | r_change_vs_delta_abs_err__pearson | 0.0210 | -0.1619 | 0.1534 | 10 |
| ir | blur | r_degraded_vs_abs_err_degraded__pearson | 0.0241 | -0.0502 | 0.1274 | 10 |
| ir | blur | r_change_vs_delta_abs_err__pearson | 0.0029 | -0.0833 | 0.0657 | 10 |
| ir | invert | r_degraded_vs_abs_err_degraded__pearson | -0.1197 | -0.2845 | 0.0954 | 10 |
| ir | invert | r_change_vs_delta_abs_err__pearson | 0.1116 | 0.0101 | 0.2770 | 10 |
| wv | remove | r_degraded_vs_abs_err_degraded__pearson |  |  |  | 10 |
| wv | remove | r_change_vs_delta_abs_err__pearson |  |  |  | 10 |
| wv | noise | r_degraded_vs_abs_err_degraded__pearson | -0.0324 | -0.2346 | 0.1066 | 10 |
| wv | noise | r_change_vs_delta_abs_err__pearson | -0.0355 | -0.0913 | 0.0938 | 10 |
| wv | contamination | r_degraded_vs_abs_err_degraded__pearson | -0.1934 | -0.3700 | 0.1391 | 10 |
| wv | contamination | r_change_vs_delta_abs_err__pearson | 0.0600 | -0.0557 | 0.2292 | 10 |
| wv | blur | r_degraded_vs_abs_err_degraded__pearson | -0.0282 | -0.2482 | 0.1148 | 10 |
| wv | blur | r_change_vs_delta_abs_err__pearson | 0.0223 | -0.0623 | 0.0982 | 10 |
| wv | invert | r_degraded_vs_abs_err_degraded__pearson | -0.1140 | -0.3038 | 0.0216 | 10 |
| wv | invert | r_change_vs_delta_abs_err__pearson | -0.1399 | -0.3522 | 0.1209 | 10 |
| vis | remove | r_degraded_vs_abs_err_degraded__pearson |  |  |  | 10 |
| vis | remove | r_change_vs_delta_abs_err__pearson |  |  |  | 10 |
| vis | noise | r_degraded_vs_abs_err_degraded__pearson | -0.1604 | -0.3084 | 0.1330 | 10 |
| vis | noise | r_change_vs_delta_abs_err__pearson | -0.0856 | -0.1625 | 0.0230 | 10 |
| vis | contamination | r_degraded_vs_abs_err_degraded__pearson | 0.1248 | -0.3066 | 0.3974 | 10 |
| vis | contamination | r_change_vs_delta_abs_err__pearson | -0.0463 | -0.1772 | 0.2425 | 10 |
| vis | blur | r_degraded_vs_abs_err_degraded__pearson | 0.0005 | -0.1919 | 0.0541 | 10 |
| vis | blur | r_change_vs_delta_abs_err__pearson | -0.2429 | -0.3356 | 0.0128 | 10 |
| vis | invert | r_degraded_vs_abs_err_degraded__pearson | -0.1113 | -0.1933 | 0.1141 | 10 |
| vis | invert | r_change_vs_delta_abs_err__pearson | -0.0572 | -0.2043 | 0.0665 | 10 |
| pmw | remove | r_degraded_vs_abs_err_degraded__pearson |  |  |  | 10 |
| pmw | remove | r_change_vs_delta_abs_err__pearson |  |  |  | 10 |
| pmw | noise | r_degraded_vs_abs_err_degraded__pearson | -0.3098 | -0.5421 | -0.1811 | 10 |
| pmw | noise | r_change_vs_delta_abs_err__pearson | -0.3156 | -0.5246 | -0.1429 | 10 |
| pmw | contamination | r_degraded_vs_abs_err_degraded__pearson | 0.0434 | -0.1926 | 0.1548 | 10 |
| pmw | contamination | r_change_vs_delta_abs_err__pearson | -0.0891 | -0.2935 | 0.0825 | 10 |
| pmw | blur | r_degraded_vs_abs_err_degraded__pearson | 0.2460 | -0.0334 | 0.3985 | 10 |
| pmw | blur | r_change_vs_delta_abs_err__pearson | 0.1354 | -0.0937 | 0.3553 | 10 |
| pmw | invert | r_degraded_vs_abs_err_degraded__pearson | -0.0579 | -0.2436 | 0.2998 | 10 |
| pmw | invert | r_change_vs_delta_abs_err__pearson | -0.0933 | -0.2185 | 0.1126 | 10 |

With only 10 test storms, every bootstrap CI above is wide and should be read as
a rough stability check, not a precise interval -- see the `note` column in
`bootstrap_confidence_intervals.csv` for the exact caveat attached to each row.

## 7. Calibration assessment (Phase 5)

- 99.7% of clean-input reliability
  scores exceed 0.95 -- clean reliability is strongly saturated,
  which limits how informative clean-data correlations can be (near-zero variance in the clean reliability
  signal itself).
- Per-modality correlation between degraded reliability and degraded absolute error (all ops pooled):
| modality | pearson_r_degraded_vs_abs_err_degraded | n |
|---|---|---|
| ir | -0.0977 | 1736.0000 |
| wv | -0.0255 | 1736.0000 |
| vis | -0.0236 | 1396.0000 |
| pmw | -0.0084 | 1736.0000 |
- **Limitation, stated explicitly per the task's instruction:** No continuous, modality-specific ground-truth reliability/confidence target exists in this pipeline -- only the forced-degradation operation labels (altered_*) are available, which are a proxy for 'this modality is corrupted', not a calibrated confidence target. Clean-data reliability scores are heavily saturated near 1.0 (see pct above), so correlating clean r against clean error is close to degenerate (near-zero variance in r). A nonzero correlation between degraded r and degraded error, if observed, supports only that the score co-varies with error under the specific forced corruptions tested here -- it is NOT evidence that the score is a calibrated probability/confidence in the formal sense (e.g. no reliability diagram / ECE against a ground-truth confidence target was computed, because no such target exists to compute it against).
- A reliability decrease under corruption is evidence the mechanism *reacts* to corruption; it is **not**,
  on its own, evidence of calibration (that requires the score to track a ground-truth confidence target
  quantitatively, which this pipeline does not supply).

Full detail: `calibration_assessment.json`.

## 8. Storm-level robustness (Phase 6)

| storm_id | n_frames | mean_r_change | mean_delta_abs_err_kt | pct_frames_r_decreased_but_error_not_increased | pct_frames_error_increased_without_r_decrease |
|---|---|---|---|---|---|
| 201501I | 940 | -0.3441 | 1.0415 | 39.8981 | 36.3309 |
| 201502I | 420 | -0.3295 | -0.0574 | 43.2526 | 28.6957 |
| 201503I | 660 | -0.3739 | 0.4843 | 44.9309 | 38.0829 |
| 201504I | 1140 | -0.3559 | 2.4458 | 50.1244 | 22.2868 |
| 201505I | 940 | -0.3626 | 0.7069 | 49.6774 | 28.7671 |
| 201601I | 700 | -0.2921 | 1.1170 | 45.0317 | 32.4675 |
| 201602I | 300 | -0.3159 | 0.1620 | 48.9691 | 34.8684 |
| 201603I | 1140 | -0.3857 | 0.4713 | 49.4194 | 33.4465 |
| 201604I | 420 | -0.2961 | 0.5329 | 34.3972 | 26.2948 |
| 201605I | 2020 | -0.3337 | 0.9445 | 44.9962 | 36.3395 |

Only 10 storms are present in the NIO test split -- any "strongest" or "weakest"
storm identified from this table is a description of this specific sample, not a generalizable claim about
storm types. Full detail: `storm_level_summary.csv`.

## 9. Statistical limitations

- All per-frame correlations pool together different time steps from the same 10
  storms; frames within a storm are not independent observations, which is why Section 6's bootstrap CIs are
  storm-clustered rather than frame-clustered -- but with only 10 storms the
  clustering correction itself has limited power.
- `remove` structurally cannot populate a degraded reliability score, so every reliability-vs-error
  correlation for `remove` rows is computed on 0 usable pairs and reported as undefined (`None`), not
  imputed.
- Clean-data reliability's near-saturation (Section 7) limits the sensitivity of any clean-vs-error
  correlation; conclusions here lean on the degraded-condition statistics, which have more spread.
- No ground-truth, modality-specific confidence/calibration target exists in this pipeline; "calibration"
  claims are necessarily about internal consistency with observed error, not formal calibration (reliability
  diagrams, ECE) against a true target.

## 10. Scientific interpretation

The reliability mechanism clearly *reacts* to forced single-modality corruption -- degraded reliability
scores drop, often sharply, under `noise` and `invert` for IR/WV/PMW (Section 4) -- and the fusion weight
assigned to a modality moves in the same direction in under half of defined cases (7 of 16, 44%;
Section 5) -- occasional co-movement, not a consistent pattern. PMW's `remove`
op produces the largest error increase of any modality/op pair in Experiment 1's own aggregate table,
consistent with PMW being the most load-bearing modality for this checkpoint.

## 11. What this experiment demonstrates

- The reliability score is sensitive to several but not all corruption types, and its sensitivity differs
  materially by modality and by operation -- VIS is comparatively insensitive only to `blur`, but responds
  substantially to `noise`, `contamination`, and `invert` (Section 4); it is not generally the least
  responsive modality.
- Of the 16 (modality, op) pairs with a defined reliability-change/weight-change correlation (4 pairs under
  `remove` are undefined, since reliability itself is undefined there), 7 (44%) show a positive
  correlation -- not a majority, so adaptive down-weighting is only inconsistently observed, not a
  uniform pattern, across the modalities and operations tested.
- Under `remove`, the fusion mechanism still adapts weight even though the reliability score itself is
  undefined for that modality -- so weight adaptation is not purely reliability-score-driven.

## 12. What this experiment does NOT demonstrate

- Formal calibration of the reliability score as a confidence measure (no ground-truth confidence target
  exists to calibrate against -- see Section 7's limitation).
- Causality between reliability drops and prediction-error changes (these are observational correlations
  from a single checkpoint's forced-corruption test, not a controlled intervention study).
- Generalization beyond this one checkpoint, this one NIO test split, and these specific corruption
  operations -- no claim is made about other basins, other training runs, or corruption types not tested
  here.
- Statistically robust storm-level conclusions (only 10 test storms).

## 13. Recommended next experiment

A controlled ablation that holds the degradation operation fixed and varies only its *magnitude* (e.g. a
noise-intensity sweep per modality) would separate "does the mechanism react at all" (established here)
from "is the reaction proportionate," which this corruption-type-only design cannot resolve on its own.

---

**Baseline / Experiment 1 integrity:** all 11 stamped files (checkpoint, original
metrics, predictions, history, config, processed dataset, and Experiment 1's own outputs) are verified
unchanged before and after this analysis -- see `experiment02_run_report.json`.
