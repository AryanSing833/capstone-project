# Experiment 3 — Controlled Degradation Magnitude Sweep
## Results Report

**Run timestamp:** 2026-12-01T06:56:40  
**Checkpoint:** `C:\Users\aryan\Downloads\CAPSTONE PROJECT\outputs\models\rmps\nio_chrono_v1\best.pt`  
**Test frames:** 10  
**Modalities:** IR, WV, VIS, PMW  
**Severity levels:** L0–L7 (L0–L5 in-distribution; L6–L7 extrapolation)  
**CRN seeding:** same underlying z ~ N(0,1) draw across all severity levels per (sample, modality)  

> **Integrity:** no inference or training occurred outside this run. All protected baseline artifacts (best.pt, predictions_test.csv, Experiment 1/2 outputs) were verified unchanged before and after execution.

---

## 1. Summary tables

### 1.1 In-distribution sweep (L0–L5)

| modality   |    sev |   n_frames_altered |   mean_r_degraded |   mean_r_change |   mean_w_degraded |   mean_abs_weight_change |   mae_kt |   mean_delta_abs_err_kt |   pearson_r_degraded_vs_abs_err |   spearman_r_degraded_vs_abs_err |
|:-----------|-------:|-------------------:|------------------:|----------------:|------------------:|-------------------------:|---------:|------------------------:|--------------------------------:|---------------------------------:|
| ir         | 0.0000 |                  0 |          nan      |        nan      |          nan      |                 nan      | nan      |                nan      |                        nan      |                         nan      |
| ir         | 0.2000 |                434 |            0.9440 |         -0.0546 |            0.0635 |                   0.0152 |  12.0366 |                  0.0037 |                          0.1069 |                          -0.0362 |
| ir         | 0.4000 |                434 |            0.4441 |         -0.5546 |            0.0981 |                   0.0497 |  11.9984 |                 -0.0345 |                         -0.0746 |                          -0.0876 |
| ir         | 0.6000 |                434 |            0.2448 |         -0.7539 |            0.1115 |                   0.0632 |  12.1085 |                  0.0756 |                          0.0783 |                          -0.0109 |
| ir         | 0.8000 |                434 |            0.2195 |         -0.7792 |            0.1158 |                   0.0674 |  12.2489 |                  0.2160 |                          0.1146 |                          -0.0025 |
| ir         | 1.0000 |                434 |            0.2104 |         -0.7883 |            0.1176 |                   0.0693 |  12.3621 |                  0.3291 |                          0.1117 |                          -0.0056 |
| wv         | 0.0000 |                  0 |          nan      |        nan      |          nan      |                 nan      | nan      |                nan      |                        nan      |                         nan      |
| wv         | 0.2000 |                434 |            0.9965 |         -0.0001 |            0.4060 |                   0.0005 |  12.0412 |                  0.0083 |                         -0.0345 |                          -0.0605 |
| wv         | 0.4000 |                434 |            0.9964 |         -0.0003 |            0.4073 |                   0.0018 |  12.0693 |                  0.0364 |                         -0.0339 |                          -0.0583 |
| wv         | 0.6000 |                434 |            0.9962 |         -0.0005 |            0.4093 |                   0.0038 |  12.1167 |                  0.0838 |                         -0.0312 |                          -0.0582 |
| wv         | 0.8000 |                434 |            0.9959 |         -0.0007 |            0.4116 |                   0.0061 |  12.1837 |                  0.1508 |                         -0.0260 |                          -0.0561 |
| wv         | 1.0000 |                434 |            0.9956 |         -0.0011 |            0.4141 |                   0.0086 |  12.2788 |                  0.2458 |                         -0.0187 |                          -0.0543 |
| vis        | 0.0000 |                  0 |          nan      |        nan      |          nan      |                 nan      | nan      |                nan      |                        nan      |                         nan      |
| vis        | 0.2000 |                434 |            0.8975 |         -0.1001 |            0.0817 |                  -0.0163 |  12.0294 |                 -0.0035 |                         -0.1570 |                          -0.1080 |
| vis        | 0.4000 |                434 |            0.2425 |         -0.7551 |            0.0638 |                  -0.0341 |  11.9727 |                 -0.0603 |                         -0.1472 |                          -0.1549 |
| vis        | 0.6000 |                434 |            0.2084 |         -0.7892 |            0.0633 |                  -0.0347 |  11.9802 |                 -0.0527 |                         -0.1323 |                          -0.2171 |
| vis        | 0.8000 |                434 |            0.2319 |         -0.7656 |            0.0675 |                  -0.0305 |  12.0346 |                  0.0017 |                         -0.1405 |                          -0.2229 |
| vis        | 1.0000 |                434 |            0.2765 |         -0.7211 |            0.0734 |                  -0.0246 |  12.1478 |                  0.1149 |                         -0.1555 |                          -0.2151 |
| pmw        | 0.0000 |                  0 |          nan      |        nan      |          nan      |                 nan      | nan      |                nan      |                        nan      |                         nan      |
| pmw        | 0.2000 |                434 |            0.3912 |         -0.6062 |            0.3883 |                  -0.0599 |  13.8763 |                  1.8434 |                         -0.1921 |                          -0.0699 |
| pmw        | 0.4000 |                434 |            0.1158 |         -0.8816 |            0.3101 |                  -0.1381 |  16.1250 |                  4.0920 |                         -0.2764 |                          -0.2634 |
| pmw        | 0.6000 |                434 |            0.1114 |         -0.8860 |            0.2976 |                  -0.1505 |  16.6798 |                  4.6468 |                         -0.2969 |                          -0.2893 |
| pmw        | 0.8000 |                434 |            0.1098 |         -0.8876 |            0.2944 |                  -0.1538 |  16.9204 |                  4.8875 |                         -0.3107 |                          -0.3073 |
| pmw        | 1.0000 |                434 |            0.1077 |         -0.8897 |            0.2932 |                  -0.1549 |  17.0655 |                  5.0326 |                         -0.3175 |                          -0.3194 |

### 1.2 Extrapolation levels (L6–L7, out-of-distribution)

| modality   | sev   | n_frames_altered   | mean_r_degraded   | mean_r_change   | mean_w_degraded   | mean_abs_weight_change   | mae_kt   | mean_delta_abs_err_kt   |
|------------|-------|--------------------|-------------------|-----------------|-------------------|--------------------------|----------|-------------------------|

> **Note:** Extrapolation levels (sev > 1.0) go beyond the model's training severity range. The severity-pinning mechanism bypasses `config.validate()`'s `severity_max ≤ 1` bound via `dataclasses.replace()` — a deliberate, approved deviation for this inference-only sweep. Results here are exploratory only.

---

## 2. Monotonicity analysis (Spearman ρ: severity → metric)

Spearman ρ between severity level and each aggregate metric. Negative ρ for reliability/weight and positive ρ for error indicates proportionate response.

### IR

**in range L0 L5**

| Metric                |   Spearman ρ |   p-value |   n |
|:----------------------|-------------:|----------:|----:|
| mean_r_degraded       |         -1   |     0     |   5 |
| mean_w_degraded       |          1   |     0     |   5 |
| mae_kt                |          0.9 |     0.037 |   5 |
| rmse_kt               |          0   |     1     |   5 |
| mean_delta_abs_err_kt |          0.9 |     0.037 |   5 |

**all L0 L7**

| Metric                |   Spearman ρ |   p-value |   n |
|:----------------------|-------------:|----------:|----:|
| mean_r_degraded       |         -1   |     0     |   5 |
| mean_w_degraded       |          1   |     0     |   5 |
| mae_kt                |          0.9 |     0.037 |   5 |
| rmse_kt               |          0   |     1     |   5 |
| mean_delta_abs_err_kt |          0.9 |     0.037 |   5 |

**Inconsistency flags (5 cases):**

- sev=0.2: reliability_down_weight_up
- sev=0.4: reliability_down_weight_up
- sev=0.6: reliability_down_weight_up
- sev=0.8: reliability_down_weight_up
- sev=1.0: reliability_down_weight_up

### WV

**in range L0 L5**

| Metric                |   Spearman ρ |   p-value |   n |
|:----------------------|-------------:|----------:|----:|
| mean_r_degraded       |           -1 |         0 |   5 |
| mean_w_degraded       |            1 |         0 |   5 |
| mae_kt                |            1 |         0 |   5 |
| rmse_kt               |            1 |         0 |   5 |
| mean_delta_abs_err_kt |            1 |         0 |   5 |

**all L0 L7**

| Metric                |   Spearman ρ |   p-value |   n |
|:----------------------|-------------:|----------:|----:|
| mean_r_degraded       |           -1 |         0 |   5 |
| mean_w_degraded       |            1 |         0 |   5 |
| mae_kt                |            1 |         0 |   5 |
| rmse_kt               |            1 |         0 |   5 |
| mean_delta_abs_err_kt |            1 |         0 |   5 |

No inconsistency flags detected.

### VIS

**in range L0 L5**

| Metric                |   Spearman ρ |   p-value |   n |
|:----------------------|-------------:|----------:|----:|
| mean_r_degraded       |         -0.3 |     0.624 |   5 |
| mean_w_degraded       |         -0.1 |     0.873 |   5 |
| mae_kt                |          0.7 |     0.188 |   5 |
| rmse_kt               |          0.7 |     0.188 |   5 |
| mean_delta_abs_err_kt |          0.7 |     0.188 |   5 |

**all L0 L7**

| Metric                |   Spearman ρ |   p-value |   n |
|:----------------------|-------------:|----------:|----:|
| mean_r_degraded       |         -0.3 |     0.624 |   5 |
| mean_w_degraded       |         -0.1 |     0.873 |   5 |
| mae_kt                |          0.7 |     0.188 |   5 |
| rmse_kt               |          0.7 |     0.188 |   5 |
| mean_delta_abs_err_kt |          0.7 |     0.188 |   5 |

No inconsistency flags detected.

### PMW

**in range L0 L5**

| Metric                |   Spearman ρ |   p-value |   n |
|:----------------------|-------------:|----------:|----:|
| mean_r_degraded       |           -1 |         0 |   5 |
| mean_w_degraded       |           -1 |         0 |   5 |
| mae_kt                |            1 |         0 |   5 |
| rmse_kt               |            1 |         0 |   5 |
| mean_delta_abs_err_kt |            1 |         0 |   5 |

**all L0 L7**

| Metric                |   Spearman ρ |   p-value |   n |
|:----------------------|-------------:|----------:|----:|
| mean_r_degraded       |           -1 |         0 |   5 |
| mean_w_degraded       |           -1 |         0 |   5 |
| mae_kt                |            1 |         0 |   5 |
| rmse_kt               |            1 |         0 |   5 |
| mean_delta_abs_err_kt |            1 |         0 |   5 |

No inconsistency flags detected.

---

## 3. Scientific interpretation

*(Auto-generated prose; verify against tables above.)*

### IR

Reliability decreases with severity (Spearman ρ=-1.000 over in-distribution range). Fusion weight increases. Prediction error increases.

**5 inconsistency case(s) detected** (reliability↓ but weight↑, or error↑ without reliability response). These are reported verbatim, not discarded.

### WV

Reliability decreases with severity (Spearman ρ=-1.000 over in-distribution range). Fusion weight increases. Prediction error increases.

### VIS

Reliability shows no clear monotonic trend with severity (Spearman ρ=-0.300 over in-distribution range). Fusion weight shows no clear monotonic trend. Prediction error increases.

### PMW

Reliability decreases with severity (Spearman ρ=-1.000 over in-distribution range). Fusion weight decreases. Prediction error increases.

---

## 4. Methodological notes

- **CRN (Common Random Numbers):** for each `(sample_idx, modality)` pair, the same per-sample seed `base_seed + 3000 + 97*m_idx + sample_idx` was used at all severity levels. The underlying `z ~ N(0,1)` draw is therefore identical across levels; applied noise scales exactly as `z * sev * noise_sigma`. This makes paired within-sample severity comparisons maximally controlled.
- **Missing reliability (VIS):** `predict()` sets `r = np.where(avail, o['r'], np.nan)`. Missing values are never zero-filled. All aggregates are computed only over `altered_{modality}==True` frames.
- **PMW / VIS distribution caveat:** standardisation equalises variance but not skew/kurtosis. Cross-modality severity comparisons are equal-variance perturbations in z-score space, not necessarily equally 'severe' in physical units.
- **Extrapolation tier (L6–L7):** bypasses `config.validate()`'s `severity_max ≤ 1` via `dataclasses.replace()`. Approved in Phase 1 design; results kept visually separated and labelled.
- **No retraining, no test-based tuning.** Checkpoint weights are identical to those produced by the original training run.

---

## 5. Output files

| File | Description |
|---|---|
| `experiment03_per_frame_results.csv` | Per-frame rows for every (modality, severity) pair |
| `experiment03_summary.csv` | Aggregated metrics per (modality, severity) |
| `experiment03_run_report.json` | Machine-readable run metadata and integrity hashes |
| `experiment03_report.md` | This report |
| `figures/` | Severity-vs-metric plots per modality and cross-modality |
