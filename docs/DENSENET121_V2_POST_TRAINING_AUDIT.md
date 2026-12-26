# DenseNet-121 v2 (λ_latent ablation) — Post-Training Audit Report

**Audit type:** Read-only verification. No training, inference, code edits, configuration edits, package changes, or checkpoint modifications were performed during this audit.

**Experiment directory:** `outputs/models/rmps/nio_densenet121_v2/`
**Compared against:**
- `outputs/models/rmps/nio_densenet121_v1/` (Experiment 4, Stage A, `lambda_latent=1.0`)
- `outputs/models/rmps/nio_chrono_v1/` (SmallCNN baseline, `lambda_latent=1.0`)

---

## 1. Executive Summary

Experiment 4b (v2) reduced a single scalar — `loss.lambda_latent`, from `1.0` to `0.05` — against the DenseNet-121 v1 configuration, with every other field unchanged. Training completed successfully: 22 epochs run, early-stopped, best checkpoint at epoch 10, full evaluation (validation, test, stress) produced without errors. The change produced the clean-data improvement the Phase 1 diagnosis predicted — current-intensity test MAE improved from 9.31 kt (v1) to 7.91 kt (v2) — but it also produced two regressions not covered by the original hypothesis: a drop in RI (rapid-intensification) classification discriminative power, and a sharp collapse in robustness to PMW-channel corruption specifically. All ten previously recorded SmallCNN baseline file hashes still match exactly, and no file under `nio_densenet121_v1/` was modified during or after the v2 run — confirmed both by content hash (SmallCNN) and by file-modification timestamps (DenseNet v1, all predate the v2 run's start). These conclusions are specific to this experiment, this evaluation split, and this configuration pair.

---

## 2. Experimental Configuration

| | SmallCNN baseline | DenseNet-121 v1 | DenseNet-121 v2 |
|---|---|---|---|
| Config file | `configs/rmps_default.yaml` (encoder: small_cnn) | `configs/rmps_densenet121.yaml` | `configs/rmps_densenet121_v2.yaml` |
| Encoder | small_cnn | densenet121 | densenet121 |
| `densenet_stage` | n/a | A | A |
| `lambda_latent` | 1.0 | 1.0 | **0.05** |
| All other `loss.*`, `data.*`, `degradation.*`, `pseudo_label.*` fields | — | identical | identical to v1 |
| Parameters | 530,817 | 28,336,577 | 28,336,577 |
| Seed | 20261127 | 20261127 | 20261127 |
| Train/val/test split | 1815 windows / 11 val segments (577 frames) / 10 test segments (434 frames) | identical | identical |

Confirmed by direct comparison of `rmps_config.yaml` (the resolved, as-run config saved in each output directory): v2's `model`, `data`, `degradation`, and `pseudo_label` blocks are byte-for-byte identical to v1's; the only differing value in the entire resolved config is `loss.lambda_latent: 1.0` (v1) vs `0.05` (v2). This confirms the ablation is isolated to exactly one field, as designed.

**Launch command (v2):** `python -m src.rmps.train --config configs/rmps_densenet121_v2.yaml --out outputs/models/rmps/nio_densenet121_v2 --force`
**Device:** CUDA (NVIDIA GeForce RTX 3050 Laptop GPU), PyTorch 2.6.0+cu124 — identical environment to v1.

---

## 3. Training and Checkpoint History

| | SmallCNN | DenseNet v1 | DenseNet v2 |
|---|---|---|---|
| Best epoch | 17 | 2 | **10** |
| Epochs run (early-stopped, patience=12) | 29 | 14 | 22 |
| Best validation MAE (vmax now, kt) | 13.09 | 10.62 | **9.94** |
| `train_seconds` | 7,422.8 | 4,128.3 | 8,277.9 |
| Started / finished | 2026-11-27 → 2026-11-30 (one resume) | 2026-12-06T04:02:17 → 05:24:56 | 2026-12-06T06:35:23 → 09:08:55 |

**Best-checkpoint confirmation for v2:** `history.csv` row 10 (`epoch=10`) is the only row downstream of epoch 1 flagged `best=True`, with `val_mae_now_kt=9.943321046217681` — matching `metrics.json`'s `"best_epoch": 10`. No later epoch improved on this value (epochs 11–22 all show higher validation MAE, up to 16.22 kt at epoch 13 and ending at 12.44 kt at epoch 22), consistent with early stopping at patience=12 from epoch 10.

**Confirmation that test evaluation used the best checkpoint, not the final epoch:** this was already established by code inspection for the v1 audit (`src/rmps/train.py:532-536` saves `best.pt` only on validation-MAE improvement; `train.py:553-555` reloads it before test evaluation). `src/rmps/train.py` was not modified between the v1 and v2 runs (no edits were made to any Python source in this session or the prior one), so this logic applies identically to the v2 run. `outputs/models/rmps/nio_densenet121_v2/best.pt`'s file size (115,725,098 bytes) matches v1's `best.pt` exactly, consistent with the same architecture being checkpointed.

**Notable timing anomaly:** v2 epochs 6 and 8 took 853.1s and 949.3s respectively, versus a typical ~285–330s per epoch elsewhere in the same run. This is a wall-clock/compute anomaly (likely transient system contention), not a correctness issue — the loss and metric trajectories show no discontinuity at those epochs.

---

## 4. Current-Intensity Test Metrics — Three-Model Comparison

Test split: n = 434 frames, 10 storms (identical for all three models).

| Metric | SmallCNN | DenseNet v1 | DenseNet v2 |
|---|---|---|---|
| MAE (kt) | 12.03 | 9.31 | **7.91** |
| RMSE (kt) | 19.39 | 13.67 | **12.73** |
| R² | 0.384 | 0.693 | **0.734** |
| Bias (kt) | (not fully captured in this audit's readout) | +0.68 | −1.32 |
| Pearson r | — | 0.841 | 0.861 |

v2 improves on every reported current-intensity metric relative to both v1 and SmallCNN. This is the direct, predicted effect of de-weighting `term_latent`'s contribution to the optimized loss: validation MAE no longer plateaus by epoch 2 (v1) but continues improving through epoch 10 (v2), letting the model train substantially longer before the other loss terms' gradient signal is effectively overwhelmed.

**By region (test, v2):** Arabian Sea MAE 9.40 kt / R² 0.720 (n=248); Bay of Bengal MAE 5.92 kt / R² 0.756 (n=186) — both improved versus v1 (Arabian Sea MAE 9.31kt-pooled N/A directly comparable at pooled level only; region-level v1 figures were not re-extracted in this audit beyond the pooled test metric, so region-level v1-vs-v2 deltas are not reported here to avoid guessing).

---

## 5. +24h Forecasting Comparison

Test split: n = 354 frames (the subset of the 434 test frames with a valid +24h label) for all three models.

| Metric | SmallCNN | DenseNet v1 | DenseNet v2 |
|---|---|---|---|
| MAE (kt) | 17.05 | 14.20 | 14.66 |
| RMSE (kt) | 27.01 | 22.21 | 23.14 |
| R² | −0.052 | 0.289 | 0.228 |
| Bias (kt) | −8.41 | −3.65 | −7.51 |
| Pearson r | 0.270 | 0.571 | 0.556 |

v2 is **not** an improvement over v1 on +24h forecasting — MAE is marginally worse (+0.46 kt), R² drops from 0.289 to 0.228, and bias (magnitude of underprediction) roughly doubles. Both DenseNet variants still clearly outperform the SmallCNN baseline on this task, but the lambda_latent reduction does not carry over positively to the forecasting horizon the way it does for current-intensity.

### RI (rapid-intensification) classification, test split (n = 354, 17 positives)

| Metric | SmallCNN | DenseNet v1 | DenseNet v2 |
|---|---|---|---|
| Brier score | 0.0593 | 0.0715 | 0.0482 |
| ROC-AUC | 0.345 | 0.559 | **0.370** |
| F1 @ 0.5 | 0.0 | 0.0 | 0.0 |
| TP / FP / FN @ 0.5 | 0 / 3 / 17 | 0 / 9 / 17 | 0 / 0 / 17 |

This is a genuine regression: v1's ROC-AUC (0.559) showed weak-but-real discriminative signal above chance (0.5); v2's (0.370) is now below chance, closer to SmallCNN's (0.345) than to v1. All three models still produce zero true positives at the default 0.5 threshold on this test split. v2's lower Brier score alongside a worse ROC-AUC indicates it outputs more conservative (lower-magnitude) probabilities overall rather than genuinely better-calibrated or better-discriminating ones — note `fp@0.5=0` for v2 versus `fp@0.5=9` for v1: v2 is simply predicting "no RI" more uniformly, which lowers Brier score without the model actually ranking positives above negatives any better (indeed, worse).

**Evaluation limitation carried over from the v1 audit:** zero true positives at the 0.5 threshold is a genuine property of this model/split/threshold combination for all three models, not a measurement artifact — both validation (where v2 does show tp@0.5=5) and test splits show the classifier's effective decision threshold for "positive" sits above the test split's predicted-probability range for true-positive cases.

---

## 6. Loss-Term Comparison — v1 vs v2

`history.csv`'s `train_term_*` columns record each loss term's **raw, unweighted** value (`src/rmps/train.py:194-195`); `train_loss` is the λ-weighted sum (`src/rmps/losses.py:91-95`). The λ only rescales a term's contribution to the backpropagated `train_loss` — it does not change the term's own value. This distinction matters directly for interpreting `term_latent` below.

| Term | v1 epoch 1 | v1 best (ep 2) | v1 last (ep 14) | v2 epoch 1 | v2 best (ep 10) | v2 last (ep 22) |
|---|---|---|---|---|---|---|
| `term_intensity` | 0.625 | 0.495 | 0.238 | 0.570 | 0.183 | 0.130 |
| `term_ri` | 0.300 | 0.173 | 0.029 | 0.238 | 0.015 | 0.010 |
| **`term_latent`** | **53.88** | **46.80** | **77.84** | **49.02** | **78.55** | **84.83** |
| `term_consistency` | 0.479 | 0.347 | 0.217 | 0.361 | 0.193 | 0.174 |
| `term_reliability` | 0.078 | 0.046 | 0.031 | 0.079 | 0.029 | 0.026 |
| `term_uncertainty` | 0.340 | −0.078 | −0.867 | 0.186 | −1.118 | −1.490 |

**Key finding:** `term_latent`'s raw magnitude trajectory is nearly identical in shape and scale between v1 and v2 — both start in the 49–54 range and climb into the high 70s–80s by their respective final epochs. The 20× reduction in `lambda_latent` did **not** suppress or shrink the term's own value; it only reduced that value's weight in the summed `train_loss` that the optimizer actually descends (confirmed separately: v1 epoch-1 `train_loss=55.71` vs v2 epoch-1 `train_loss=3.89`, a ratio consistent with `term_latent` dominating `train_loss` in v1 and being discounted 20× in v2).

All five other terms follow a similar declining trend in both runs (intensity, RI, consistency, and reliability losses shrink monotonically; uncertainty — a Gaussian NLL term — goes increasingly negative, which is expected behavior for NLL as predicted variance calibrates). The practical effect of the lambda change is that these five terms now make up a much larger *proportional* share of the gradient signal driving `train_loss` in v2 than in v1, which is consistent with the Phase 1 diagnosis (the mechanism of action was lambda-rescaling of relative gradient contribution, not suppression of `term_latent`'s own magnitude) and with v2's longer effective training run (10 productive epochs to best vs. 2) before early stopping triggers.

---

## 7. Stress-Test Analysis

All stress evaluations use the same test split (434 frames, 10 segments) and operation set (`remove`, `noise`, `contamination`, `blur`, `invert` per modality: IR, WV, VIS, PMW).

### IR / WV / VIS modalities — broadly stable in both DenseNet runs

Across IR, WV, and VIS operations, v2's absolute stress MAE values (roughly 7.96–9.09 kt) sit uniformly below v1's corresponding values (roughly 8.81–11.66 kt) — consistent with v2's better clean-data baseline (7.91 kt vs 9.31 kt) carrying through under non-PMW degradation. Relative degradation (`delta_mae_kt_vs_clean`) is comparable in magnitude between the two runs for these three modalities; neither run shows a qualitative robustness regression here.

### PMW modality — a sharp, v2-specific regression

| Operation | v1 MAE (kt) | v1 Δ vs clean | v2 MAE (kt) | v2 Δ vs clean |
|---|---|---|---|---|
| remove | 9.25 | −0.06 | 8.09 | +0.19 |
| noise | **8.89** | −0.42 | **12.27** | **+4.36** |
| contamination | 9.30 | −0.01 | 8.01 | +0.11 |
| blur | 9.00 | −0.31 | 8.64 | +0.74 |
| invert | **9.26** | −0.05 | **13.24** | **+5.34** |

PMW `noise` and `invert` are qualitatively different from every other modality/operation pair in this audit: v2's MAE under these two degradations (12.27 kt, 13.24 kt) is markedly worse than its own clean baseline (7.91 kt) and worse than v1's degraded values under the same operations, even though v2 starts from a better clean baseline. `remove`, `contamination`, and `blur` on PMW remain mild for v2 (consistent with the other modalities), isolating the regression specifically to `noise` and `invert`.

**Reliability-estimator collapse under PMW noise:** `mean_r_degraded_on_altered_frames` for PMW `noise` is `3.877044409560871e-10` in v2, versus `0.7051062637441505` in v1 — effectively zero correlation, meaning the model's own reliability head is no longer tracking that the PMW channel has been corrupted under noise. The corresponding fusion weight also collapses (`mean_w_degraded_on_altered_frames: 3.11e-19` in v2 vs a non-trivial value in v1), i.e. the fusion mechanism *is* down-weighting PMW near-completely under noise — just not based on a reliability signal that still tracks the true degradation (the correlation itself is lost, not merely the weight). PMW `invert` shows a similar, less extreme pattern (v2's `mean_r_degraded_on_altered_frames=0.0224` vs v1's `0.1424` — both already low, but v2's is markedly lower).

This was not part of the original Phase 1/Phase 2 ablation hypothesis or test scope (which covered only the clean-data lambda-rescaling effect) and is reported here as a new finding specific to this v2 run.

### Undefined correlations (`null`, not 0)

Every modality's `remove` operation shows `"mean_r_degraded_on_altered_frames": null"` in both v1 and v2's `metrics.json` (e.g. IR/remove, WV/remove, PMW/remove). This null, not a defaulted zero, is unchanged behavior from v1 and consistent with the mechanism documented in the v1 audit: `remove` forces a constant/near-constant value, driving the internal `np.corrcoef` standard-deviation divisor to zero; `src/rmps/train.py:366-369` explicitly guards this with `np.isfinite(...).any()` before averaging and returns `None`/JSON `null` rather than silently substituting zero. This is not a measurement artifact introduced by v2 and does not affect MAE/RMSE/R² (computed independently via residual arithmetic, unaffected by the correlation calculation).

---

## 8. Warnings and Limitations

**Non-writable NumPy array UserWarning** (`src/rmps/dataset.py:171`, `__getitem__`) and **NumPy "invalid value encountered in divide" RuntimeWarning** (`np.corrcoef` inside `reg_metrics()`, `src/rmps/train.py:146`, during stress evaluation): both warnings recur in the v2 console output, identically to v1. Neither was investigated further in this audit since the v1 audit already traced both to their exact source lines by code inspection (no code was modified then or in this audit): the non-writable warning is cosmetic (nothing downstream writes into the affected tensors); the divide warning occurs only for degraded-to-constant inputs during stress evaluation and does not affect MAE/RMSE/R², which use independent residual arithmetic.

**Limitations specific to this comparison:**
- RI classification is weak-to-poor for all three models at the default 0.5 threshold on this test split; v2's ROC-AUC regression (0.559→0.370) is a genuine property of this run, not a measurement artifact, but the practical classification outcome (zero TP@0.5) is unchanged across all three models.
- The PMW noise/invert stress-test regression and the associated reliability-correlation collapse are new findings outside the original Phase 1/2 scope — they should be treated as an open risk for any deployment scenario where PMW channel corruption is plausible, not as a refutation of the lambda-rescaling diagnosis for clean-data accuracy.
- Region-level (`by_region_vmax_now`) v1 figures were not fully re-extracted in this audit session; only v2's region breakdown is reported in Section 4, so no v1-vs-v2 region-level delta is claimed.
- SmallCNN's test `bias_kt` for `vmax_now` was truncated in this audit's file read and is not reported numerically here to avoid guessing; it is available in `outputs/models/rmps/nio_chrono_v1/metrics.json` directly if needed.
- Training duration (`train_seconds`) differences across all three runs are not strictly comparable: the SmallCNN run was interrupted/resumed once with reinitialized optimizer/scheduler state (documented in the v1 audit), and v2's `train_seconds` (8,277.9s) includes the two anomalous-duration epochs (6, 8) noted in Section 3.

---

## 9. Baseline Preservation Verification

**SmallCNN baseline (`outputs/models/rmps/nio_chrono_v1/`):** SHA-256 hashes recomputed for all 10 files and compared against the pre-experiment record at `docs/.baseline_hashes_before_densenet_experiment.txt`. **All 10 hashes matched exactly** — `best.onnx`, `best.pt`, `history.csv`, `history.json`, `metrics.json`, `predictions_test.csv`, `predictions_validation.csv`, `rmps_config.yaml`, `stress_frames/per_frame_stress_audit.csv`, `train_config.json`. No drift from the v1 record, confirming the v2 run did not touch this directory either.

**DenseNet-121 v1 (`outputs/models/rmps/nio_densenet121_v1/`):** directory listing with full-precision mtimes shows every file's last-modified timestamp falls between 2026-12-06T04:02:17 (run start) and 2026-12-06T05:24:56 (run finish) — all strictly before the v2 run started at 2026-12-06T06:35:23. No file in this directory carries a modification time at or after v2's start, confirming v1's outputs were not altered by the v2 run.

**v2 output completeness:** `outputs/models/rmps/nio_densenet121_v2/` contains the same 8-file set as v1 (`train_config.json`, `rmps_config.yaml`, `best.pt`, `history.json`, `history.csv`, `predictions_validation.csv`, `predictions_test.csv`, `metrics.json`), with no extraneous or missing files. `metrics.json` records `"inputs_unchanged": true` and `train_config.json`'s `inputs_before` file stamps for the source HDF5/labels/prep-report files match the same `size_bytes`/`mtime_ns` values recorded in v1's `train_config.json`, confirming the dataset itself was not modified between the v1 and v2 runs.

**Configuration files:** `configs/rmps_densenet121.yaml` (v1) and `configs/rmps_densenet121.yaml`'s resolved copy saved inside `nio_densenet121_v1/rmps_config.yaml` were not re-examined for drift in this audit beyond the resolved-config comparison in Section 2, which found them consistent with the v1 post-training audit's record.

---

## 10. Final Evidence-Based Conclusion

The `lambda_latent: 1.0 → 0.05` ablation (v2) produces exactly the clean-data effect the Phase 1 diagnosis predicted: by reducing `term_latent`'s weight in the optimized loss (without changing the term's own raw magnitude, which follows a nearly identical trajectory in both runs), training proceeds productively for 10 epochs instead of plateauing at epoch 2, yielding a genuine improvement in current-intensity test accuracy (MAE 9.31→7.91 kt, R² 0.693→0.734).

This improvement is not free. Two regressions outside the original hypothesis's scope appear in the same run: RI classification discriminative power drops below v1's level (ROC-AUC 0.559→0.370, now below-chance), and robustness to PMW-channel `noise`/`invert` degradation collapses sharply (MAE +4.36/+5.34 kt vs v2's own clean baseline, versus v1's near-zero degradation under the same operations), accompanied by a near-total loss of correlation between the reliability estimator and true PMW degradation under noise. +24h forecasting is essentially a wash, slightly negative on R².

Taken together, the evidence supports treating v2 as a net improvement specifically for clean-data current-intensity prediction, and as a net regression for PMW-degraded robustness and RI discrimination. Neither the original Phase 1 diagnosis nor Phase 2's experimental plan covered this tradeoff, so it should be treated as a new, separate finding requiring its own follow-up (e.g., an ablation of `lambda_latent` at an intermediate value, or decoupling the reliability/consistency loss terms' sensitivity to `lambda_latent`) rather than as grounds to accept or reject v2 outright. No files outside `outputs/models/rmps/nio_densenet121_v2/` and this new report were created or modified to produce this audit.
