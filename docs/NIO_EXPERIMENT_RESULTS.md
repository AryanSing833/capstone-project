# NIO chronological RMPS experiment — results (`nio_chrono_v1`)

Date: 2026-11-30. Audience: a reader who has not seen the training run. This summarizes the completed training run and the separate, strictly read-only post-training validation pass. Full statistical detail, every figure, and every caveat are in `outputs/analysis/nio_chrono_v1/validation_report.md`; this document is the shorter entry point. Preparation of the underlying data is documented in `docs/FINAL_DATA_PREPARATION_REPORT.md`, and the architecture/implementation plan in `docs/PATENT_IMPLEMENTATION_PLAN.md` (§6 has a matching addendum).

## What was run

A reliability-aware multimodal model (4 independent per-channel encoders → cross-modal consistency → dynamic reliability → reliability-conditioned fusion → GRU temporal state → intensity/RI/uncertainty heads), trained on a chronological, storm-disjoint North Indian Ocean split:

| Split | Years | Storms | Frames |
|---|---|---|---|
| Train | 2003–2012 | 54 | 2194 |
| Validation | 2013–2014 | 11 | 577 |
| Test | 2015–2016 | 10 | 434 |

Inputs: 4 channels per frame — IR, water vapour (WV), visible reflectance (VIS), and a passive-microwave rain-rate product (PMW). Training used controlled single-modality degradation (remove / mask / noise / contamination / blur / time-shift / drop-frames / invert) so the model learns to detect and compensate for unreliable inputs. Training ran to early stopping: best validation performance at epoch 17, stopped at epoch 29 (12 epochs with no further improvement).

## Headline test-set results (434 frames, 10 storms, 2015–2016, never seen in training)

| Target | MAE | RMSE | R² | Note |
|---|---|---|---|---|
| Current intensity (Vmax now) | 12.03 kt | 19.39 kt | 0.384 | Beats a climatological reference predictor (16.66 kt MAE, R²=−0.08) |
| +24h intensity | 17.05 kt | 27.01 kt | **−0.052** | **No validated skill** — worse than predicting the storm's own mean |

Every number above was independently recomputed from the model's raw per-frame predictions and matched the training run's own reported metrics exactly — the results are reproducible, not just reported.

## What the model is good and bad at

- **Good**: predicting current intensity for weak-to-moderate storms (tropical depression/storm strength), where MAE is 6–7 kt, close to the general state of the art for satellite-only intensity estimation on this intensity range.
- **Bad**: current-intensity error rises sharply for stronger storms — 20 kt+ MAE at Category-1-equivalent strength, up to 60 kt at Category 4-equivalent. The model under-predicts strong storms almost uniformly (it rarely over-predicts). This tracks a real data limitation: the chronological split leaves very few strong-storm examples in training.
- **Bad**: the +24h-ahead forecast has no demonstrated skill on this test set.
- **Mixed, basin-dependent on this test set only**: Arabian Sea test MAE (15.7 kt) is worse than Bay of Bengal (7.1 kt), but this gap is driven almost entirely by two specific intense Arabian Sea storms in the 2015–2016 window, not a general basin effect — validation-split basin performance actually runs the other way.

## Reliability / modality robustness findings

Across 5 types of synthetic corruption applied to each of the 4 modalities one at a time:

- The PMW (microwave rain-rate) channel is the only one whose corruption reliably and substantially hurts intensity prediction — MAE rises by 1.3 to 5.1 kt depending on corruption type. This matches it carrying the largest learned fusion weight among the four channels.
- IR, WV and VIS corruption has little to no measurable effect on this model/test set — this reflects how much this particular trained model leans on PMW, not that those channels carry no information in general.
- The model's internal "reliability" score for each modality does **not** clearly drop when that modality is corrupted in a way that changes its fusion weight proportionally — this is a genuine limitation of the trained reliability/fusion mechanism, worth addressing in a future run.
- The reliability score could not be checked against prediction error on clean data because it sits almost always near 1.0 there (expected, since clean data is genuinely reliable) — a real calibration check would require saving per-frame reliability during the corrupted stress tests, which was not done in this run.

## Honest caveats that must travel with any of the above

- "Microwave" above means a passive-microwave-derived **rain-rate product**, not a raw microwave brightness-temperature observation — the patent's "microwave observations" wording is only approximately matched.
- "VIS" is a visible-reflectance satellite channel, not the patent's broader "environmental field" category, and is genuinely missing or constant (night-time) in roughly a fifth to a third of frames.
- Sea-surface temperature and atmospheric/environmental fields, which the patent also lists as modalities, are entirely absent from the data used — they were never modeled.
- The test set covers only 10 storms; rapid-intensification skill in particular (only 2 RI storms in test) is anecdotal, not statistically powered.
- This document and its source analysis are **read-only findings about a completed run** — no model weights, hyperparameters, or thresholds were changed as a result of anything found here, and the original checkpoint, logs and datasets are untouched.

## Where to look for more

- `outputs/analysis/nio_chrono_v1/validation_report.md` — full statistical detail, every caveat spelled out task-by-task.
- `outputs/analysis/nio_chrono_v1/figures/` — 10 plots: actual-vs-predicted, residuals, error distributions, per-storm/basin/intensity-category MAE, stress-test degradation, fusion-weight shifts, training history.
- `outputs/analysis/nio_chrono_v1/*.csv` — the underlying per-breakdown numeric tables.
- `outputs/models/rmps/nio_chrono_v1/` — the original training run (checkpoint, logs, configs, raw predictions), unmodified.
