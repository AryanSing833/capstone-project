# DenseNet-121 Stage A — Post-Training Audit Report

**Audit type:** Read-only verification. No training, inference, code edits, configuration edits, package changes, or checkpoint modifications were performed during this audit.

**Experiment directory:** `outputs/models/rmps/nio_densenet121_v1/`
**Baseline directory (reference):** `outputs/models/rmps/nio_chrono_v1/`

---

## 1. Executive Summary

Stage A training of the RMPS model with a DenseNet-121 encoder completed successfully. The run produced a full set of expected artifacts, selected its best checkpoint by validation MAE, and evaluated on the held-out test split without errors. Compared against the existing SmallCNN baseline on the same data split, the DenseNet-121 encoder shows lower error and higher explained variance on every reported metric in this experiment — current-intensity prediction, +24h forecasting, and rapid-intensification (RI) classification. All 10 SHA-256 hashes for the original baseline files matched the pre-experiment record exactly, confirming the baseline was untouched. Stage B has **not** been started. These conclusions apply specifically to this experiment, this evaluation split, and this configuration — they are not a claim that DenseNet-121 is universally superior.

---

## 2. Experiment Configuration and Saved Artifacts

**Config file:** `configs/rmps_densenet121.yaml`
**Launch command:** `python -m src.rmps.train --config configs/rmps_densenet121.yaml --out outputs/models/rmps/nio_densenet121_v1 --force`
**Device:** CUDA (NVIDIA GeForce RTX 3050 Laptop GPU), PyTorch 2.6.0+cu124
**Seed:** 20261127
**Encoder:** `densenet121`, pretrained, Stage A (`densenet_stage: "A"`), `densenet_memory_efficient: false`
**Parameters:** 28,336,577

**Saved artifacts in `outputs/models/rmps/nio_densenet121_v1/`** (8 files, no extraneous content):

| File | Purpose |
|---|---|
| `best.pt` | Best checkpoint by validation MAE |
| `history.json` / `history.csv` | Per-epoch training/validation history |
| `metrics.json` | Full validation + test + stress-test metrics |
| `predictions_validation.csv` | Per-frame validation predictions |
| `predictions_test.csv` | Per-frame test predictions |
| `rmps_config.yaml` | Resolved config used for this run |
| `train_config.json` | Run metadata (device, GPU, parameter count, data summary, input file stamps) |

Data split (identical to the SmallCNN baseline run):
- Train: 1815 windows / 2194 frames (1 frame not covered by any window)
- Validation: 11 segments, 577 frames evaluated
- Test: 10 segments, **434 frames evaluated**

`train_config.json` records `inputs_before` file stamps for the source HDF5/labels/prep-report files, and `metrics.json` records `"inputs_unchanged": true`, confirming the dataset was not modified during the run.

---

## 3. Best Checkpoint and Early Stopping

- **Best epoch: 2** (`history.csv` row 2 — `val_mae_now_kt = 10.618`, flagged `best=True`)
- **Epochs run: 14** (training stopped early)
- **Early stopping trigger:** no validation-MAE improvement for 12 consecutive epochs after epoch 2, matching the configured `patience=12`
- **Learning-rate schedule:** stepped down 1.0e-3 → 5.0e-4 (epoch 7) → 2.5e-4 (epoch 12) as validation plateaued (`ReduceLROnPlateau`, `lr_factor=0.5`, `lr_patience=4`)

**Confirmation that test evaluation used the best checkpoint, not the final epoch:** verified directly in `src/rmps/train.py`. The training loop saves `best.pt` only when validation MAE improves (`train.py:532-536`: `torch.save({"model": model.state_dict(), "epoch": ep, ...}, out / "best.pt")`). Before test-split evaluation, the script reloads this checkpoint (`train.py:553-555`: `ck = torch.load(out / "best.pt", ...); model.load_state_dict(ck["model"])`). This logic is identical for both the DenseNet and SmallCNN runs, so the comparison in Section 5 is on equal footing.

---

## 4. Evaluation Results

### Current-intensity prediction (test split, n = 434 frames, 10 storms)

| Metric | Value |
|---|---|
| MAE | 9.31 kt |
| RMSE | 13.67 kt |
| R² | 0.693 |
| Bias | +0.68 kt |
| Pearson r | 0.841 |

Validation metrics at the selected best epoch (epoch 2, n = 577 frames, 11 storms): MAE 10.62 kt, RMSE 16.29 kt, R² 0.635.

### +24h intensity forecasting (test split, n = 354 valid frames — the subset of the 434 test frames with a valid +24h label)

| Metric | Value |
|---|---|
| MAE | 14.20 kt |
| RMSE | 22.21 kt |
| R² | 0.289 |
| Bias | −2.23 kt |
| Pearson r | 0.561 |

### RI (rapid-intensification) classification, test split (n = 354, 17 positives)

| Metric | Value |
|---|---|
| Brier score | 0.0715 |
| ROC-AUC | 0.559 |
| F1 @ 0.5 | 0.0 |
| TP / FP / FN @ 0.5 | 0 / 9 / 17 |

**Evaluation limitations:** The RI classifier produced zero true positives at the default 0.5 threshold on the test split for both models — DenseNet's ROC-AUC (0.559) indicates weak but present discriminative signal, while the SmallCNN's (0.345, see Section 5) is below chance level. This is a genuine limitation of both models at this threshold/split, not a missing or corrupted metric. No metrics were missing from either model's report; both `metrics.json` files share an identical schema.

---

## 5. SmallCNN vs. DenseNet-121 Comparison

Both models were trained and evaluated on the identical data (`nio_tcir_128.h5` / labels, same 1815 train windows, same 11 validation / 10 test segments, same seed `20261127`), using the same evaluation code and metric definitions.

| | DenseNet-121 (Stage A) | SmallCNN (baseline) |
|---|---|---|
| Test MAE — current intensity | **9.31 kt** | 12.03 kt |
| Test RMSE — current intensity | **13.67 kt** | 19.39 kt |
| Test R² — current intensity | **0.693** | 0.384 |
| Test MAE — +24h | **14.20 kt** | 17.05 kt |
| Test R² — +24h | **0.289** | −0.052 |
| Test ROC-AUC — RI | **0.559** | 0.345 |
| Test F1 @0.5 — RI | 0.0 | 0.0 |
| Parameters | 28,336,577 | 530,817 (~53× fewer) |
| Best validation epoch | 2 | 17 |
| Epochs run (early-stopped) | 14 | 29 |

In this experiment and on this evaluation split, DenseNet-121 outperforms the SmallCNN baseline on every reported metric. This result should not be read as a general claim that DenseNet-121 is superior to SmallCNN outside this specific configuration, dataset, and split.

---

## 6. Training Duration and Parameter Count

| | DenseNet-121 | SmallCNN |
|---|---|---|
| Parameters | 28,336,577 | 530,817 |
| Reported `train_seconds` | 4,128.33 s (~69 min) | 7,422.83 s (~124 min) |
| Wall-clock span | Single uninterrupted run (started and finished 2026-12-06) | Started 2026-11-27, resumed 2026-11-29, finished 2026-11-30 (one resume event) |

**Caveat:** the two `train_seconds` values are not directly comparable as a measure of wall-clock efficiency. The SmallCNN run was interrupted and resumed once; per its `train_config.json` `resume_events` entry, the optimizer and LR-scheduler state were *not* present in the saved checkpoint and were reinitialized fresh at resume (`"note": "optimizer/scheduler state not available in original checkpoint; AdamW/ReduceLROnPlateau reinitialized fresh at this train_choices.lr"`). `train_seconds` appears to reflect active compute time, not the ~2.4-day wall-clock gap spanning the resume. Original interrupted-run logs were not available to reconstruct true wall-clock duration for SmallCNN.

---

## 7. Warning Investigation

Two non-fatal warnings appeared during the DenseNet-121 run. Both were investigated by code inspection only; no code was modified.

### (a) Non-writable NumPy array UserWarning (`dataset.py:171`)

```
UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors...
```

**Source:** `src/rmps/dataset.py`, in `__getitem__` (around line 171). Several fields (e.g. `self.ri[idx]`) are fancy-indexed directly from an HDF5-backed array and passed to `torch.from_numpy()` without first copying the result. NumPy marks such fancy-indexed views as non-writable in some cases, and PyTorch warns because it cannot guarantee no downstream code writes into the tensor's underlying buffer.

**Impact:** Cosmetic only. Nothing in the training or evaluation loop writes into these tensors after creation, so this does not affect correctness of any reported value.

### (b) NumPy "invalid value encountered in divide" RuntimeWarning (stress evaluation)

**Source:** traced to `np.corrcoef(y, p)` inside the `reg_metrics()` function at `src/rmps/train.py:146`, invoked from the stress-test loop (`run_stress_eval`, `train.py:339` onward, called per modality/operation). When a stress operation (e.g. `ir remove`) forces a modality to a constant or near-constant value across all altered frames, the internal standard-deviation divisor in `corrcoef` can hit zero, producing the "invalid value encountered in divide" warning and a NaN correlation for that modality/operation pair.

**Does this affect reported MAE, RMSE, or R²?** No. Those three metrics are computed independently in `reg_metrics()` (`train.py:142-145`) using plain residual arithmetic (`e = p - y`); they do not depend on `corrcoef` and are unaffected by this warning.

**Are undefined correlations silently replaced with zero?** No. `train.py:366-369` explicitly checks `np.isfinite(...).any()` before computing the mean, and returns `None` (serialized as JSON `null`) when the correlation is undefined, rather than defaulting to 0. This is visible directly in `metrics.json`: every `*_remove` stress-test entry (for both models) has `"mean_r_degraded_on_altered_frames": null`. This behavior is documented in the codebase as an intentional bug fix referencing `docs/EXPERIMENT_01_RELIABILITY_AUDIT.md` (Sections 6/8), and is not something introduced by or specific to this run.

---

## 8. Baseline Integrity Verification

SHA-256 hashes were recomputed for all 10 files in `outputs/models/rmps/nio_chrono_v1/` after the DenseNet-121 run completed, and compared against the pre-experiment record at `docs/.baseline_hashes_before_densenet_experiment.txt`.

**Result: all 10 hashes matched exactly.** No drift was found in any of:
`best.onnx`, `best.pt`, `history.csv`, `history.json`, `metrics.json`, `predictions_test.csv`, `predictions_validation.csv`, `rmps_config.yaml`, `stress_frames/per_frame_stress_audit.csv`, `train_config.json`.

The baseline directory `outputs/models/rmps/nio_chrono_v1/` was not touched by the DenseNet-121 Stage A run.

---

## 9. Limitations and Caveats

- **RI classification is weak for both models** at the default 0.5 threshold on this test split (zero true positives for both; DenseNet ROC-AUC 0.559 vs. SmallCNN 0.345). This reflects genuine model/data limitations on this split, not a measurement artifact.
- **Training duration is not directly comparable** between the two models due to the SmallCNN run's interruption/resume with reinitialized optimizer/scheduler state (Section 6).
- **`mean_r_degraded_on_altered_frames` and related correlation fields are `null`, not 0**, for stress operations that fully remove a modality's signal — this is expected behavior, not missing data (Section 7b).
- **These results are specific to this experiment, configuration, and evaluation split.** No claim is made about DenseNet-121's general superiority over SmallCNN outside this context.
- The non-writable NumPy array warning (Section 7a) is harmless but persists in logs; no fix was applied as part of this audit since code changes were out of scope.

---

## 10. Final Conclusion

DenseNet-121 Stage A training completed as specified, using the approved command and configuration, with no deviation from the approved Stage A scope. All saved artifacts are present and consistent with a normal completed run that selected its best checkpoint by validation MAE and evaluated that checkpoint (not the final-epoch checkpoint) on the test split. On this experiment's test split, DenseNet-121 shows lower MAE/RMSE and higher R² than the SmallCNN baseline for both current-intensity prediction and +24h forecasting, and a higher (though still weak) ROC-AUC for RI classification. The original SmallCNN baseline directory remains byte-for-byte unchanged, verified via SHA-256 hash comparison against the pre-experiment record.

---

## 11. Experiment Status and Next Steps

- **Stage A:** Complete. Verified via this audit.
- **Stage B:** **Not started.** No Stage B training was initiated during this experiment or this audit.
- **Baseline (`nio_chrono_v1`) and original SmallCNN model:** Unmodified, hash-verified.
- **Files/code/configuration/checkpoints modified during this audit:** None. This was a read-only verification pass.
- **Open items for a future session (not actioned here, per audit-only scope):**
  - Consider adding an explicit `.copy()` in `dataset.py` around line 171 to silence the non-writable-array warning, if clean logs are desired for later stages.
  - If wall-clock-to-wall-clock duration comparison is needed for reporting, the original interrupted SmallCNN run's logs (prior to the Nov 29 resume) would need to be located or reconstructed.
