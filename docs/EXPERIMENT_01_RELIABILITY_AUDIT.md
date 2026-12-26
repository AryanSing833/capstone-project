# Experiment 1: Reliability-Aware Fusion Audit — findings and proposed plan

Date: 2026-11-30. Status: **audit and plan only. No code changed, no stress test executed, no training run.** Baseline: `nio_chrono_v1` (`outputs/models/rmps/nio_chrono_v1/`, read-only — not touched). Project root: `C:\Users\aryan\Downloads\CAPSTONE PROJECT`.

This answers Tasks 1–8 of the brief with what the code actually does, found by reading `src/rmps/*.py`, not assumed. Section "Proposed plan" is the only forward-looking part and is not yet approved or implemented.

## 1–2. Existing implementation: where reliability, fusion weights, and degradation labels come from

| Patent stage | Function / class | File |
|---|---|---|
| 1. Encode z_m = E_m(x_m) | `ModalityEncoders.forward` | `src/rmps/stages.py:40-51` |
| 2. Quality q_m | `ObservationQuality.forward` | `src/rmps/stages.py:93-105` |
| 3. Cross-modal disagreement d_m | `CrossModalConsistency.forward` | `src/rmps/stages.py:141-147` |
| 4. Reliability r_m (observed) and r*_m (reconstructed) | `ReliabilityEstimator.forward` / `.reconstructed` | `src/rmps/stages.py:177-181` |
| 5-6. Fusion weights w_m, w~_m, z_F | `AdaptiveFusion.forward` | `src/rmps/stages.py:207-221` |
| 7. Missing-modality reconstruction z^_m | `LatentReconstruction.forward` | `src/rmps/stages.py:237-247` |
| One frame's full wiring (ties 1-7 together, decides `avail` vs `recon` vs neither) | `RMPSModel.step` | `src/rmps/model.py:86-119` |
| Controlled degradation (8 ops; only one modality per sample, at severity drawn per-sample) | `degrade()` + `OPS` dict | `src/rmps/degradation.py:139-189` |
| Reliability pseudo-labels (**training-time only** — not used at eval/stress time) | `reliability_pseudo_labels` | `src/rmps/pseudo_labels.py:30-58` |
| Per-frame prediction + per-frame CSV columns (`r_*`, `r_star_*`, `w_*`, `avail_*`, `altered_*`) | `predict()` | `src/rmps/train.py:202-246` |
| Aggregate clean-set metrics (`mean_reliability_clean`, `mean_fusion_weight_clean`, etc.) | `evaluate()` | `src/rmps/train.py:256-277` |
| **The existing stress test** (the thing this experiment is auditing) | `stress_test()` | `src/rmps/train.py:280-312` |

**How `stress_test()` currently works, read line by line:** For each of the 4 modalities × the 5 ops in `STRESS_OPS = ("remove", "noise", "contamination", "blur", "invert")` (`train.py:50`) — note: this is a subset of the 8 ops `degrade()` supports; `mask_region`, `time_shift`, and `drop_frames` are implemented in `degradation.py` but **never exercised by the stress test**, only by training-time random degradation — it calls `predict(model, ds, dev, cfg, force_op=op, force_modality=m, gen=...)`, which runs `degrade()` forced to that op/modality on every window in the split, then runs the model and collects per-frame predictions into a DataFrame `d`. It then computes **only aggregate, whole-stress-run statistics** (MAE/RMSE/R² of the degraded run vs. the pre-computed clean run, and a handful of means over altered frames) and appends one dict per modality×op to a list. **The per-frame DataFrame `d` itself is discarded after each op/modality loop iteration — it is never written to disk.** Only the 20-row aggregate table ends up in `metrics.json["test_stress"]`, which is everything the earlier validation pass (`outputs/analysis/nio_chrono_v1/validation_report.md`, Task 4) could analyze. This is the root cause of that report's stated gap: "no per-frame stress-test reliability/error pairs were saved... only aggregate stress statistics were stored."

## 3. Can per-frame reliability be saved during each corruption experiment?

**Yes, with a small, local change.** `predict()` already returns a full per-frame DataFrame (`pdf` in `stress_test()`, line 288) with `row`, and — after `attach_labels()` — `storm_id`, `time`, `region`, `vmax_kt` and all of `r_*`, `r_star_*`, `w_*`, `avail_*`, `altered_*` per frame, for every op/modality combination. `stress_test()` already builds this DataFrame (`d`, line 289) on every iteration; it is simply never persisted. No change to `predict()`, `attach_labels()`, or any model/stage code is needed — only `stress_test()` needs to optionally write `d` out instead of (or in addition to) reducing it to aggregates.

## 4. Can clean and corrupted predictions be matched by sample and storm?

**Yes, already relied upon by the existing code.** Every call to `eval_dataset()` for the `"test"` split (`train.py:130-134`) builds the same fixed list of windows (`ds.windows`) from `split_segments()`, which is deterministic given `labels` and `max_gap_hours` — the same segment list is reused for the clean pass and every stress pass. `predict()` iterates windows in that fixed order and each row carries `row`, the original label-table index (`train.py:230`). `stress_test()` already exploits this: `clean = clean_df.set_index("row")` then `clean.loc[d.index, f"r_{key}"]` (`train.py:283, 291`) — i.e. clean and degraded predictions for the *same frame* are already joinable on `row`, and `attach_labels()` brings in `storm_id`/`time`/`region` for every one of those rows. The same join is directly reusable for a per-frame audit.

## 5. A reproducible evaluation that separately applies each corruption

**Largely already exists** — `stress_test()`'s structure (one modality × one op at a time, `force_modality`/`force_op` passed to `degrade()` with a per-combination seeded `torch.Generator`, `train.py:287`) is exactly this design and is already reproducible (fixed seed per modality/op combination: `seed + 97*m + STRESS_OPS.index(op)`). The only two gaps relative to the brief: (a) `mask_region` is not included, so "masking regions" from Task 5 of the brief is not currently stress-tested at all; (b) nothing is saved per-frame (Task 3 above).

## 6. Measuring MAE/RMSE, per-frame reliability, per-frame fusion-weight, reliability-vs-error correlation, and calibration against known degradation

| Measurement | Currently exists? | Where / why not |
|---|---|---|
| MAE/RMSE change (aggregate) | **Yes** | `reg_metrics()` inside `stress_test()`, already in `metrics.json` |
| Per-frame reliability change | **Partially** — only the *mean* over altered frames (`mean_r_clean_on_altered_frames`, `mean_r_degraded_on_altered_frames`) is kept; the per-frame values are computed (inside `d`) but discarded | `stress_test()`, lines 299-302 |
| Per-frame fusion-weight change | **Partially**, same limitation as above | `stress_test()`, lines 305-307 |
| Reliability vs. prediction-error correlation | **No** — per-frame absolute error under corruption is never computed anywhere in the training/eval code; `stress_test()` only has the aggregate MAE | n/a — would need the discarded per-frame `d` plus a per-frame error column |
| Reliability calibration against **known** degradation labels (i.e. "this frame's modality m was, in fact, corrupted" — a ground truth available at stress-test time, distinct from the training-time pseudo-labels in `pseudo_labels.py`) | **No** | The `altered_{key}` boolean column already exists per-frame (`train.py:236-242`) and is exactly this ground truth, but nothing currently correlates it against `r_{key}` beyond the single mean-before/mean-after comparison |

**A genuine, specific implementation inconsistency found while reading this code** (Task 8, surfaced here because it bears directly on Task 6's calibration question): `mean_r_star_when_reconstructed` (`train.py:303-304`) is computed as `np.nanmean(d[f"r_star_{key}"])` over **all frames of the degraded run**, with no filter by the `alt` (altered-frame) mask — unlike every other `*_on_altered_frames` statistic in the same dict, which is explicitly restricted to `alt`. For `op="remove"`, every frame of the chosen modality becomes unavailable for that modality across the *whole segment* (see `_remove()` in `degradation.py:67-71`, which marks all `t` frames), so `alt` should in fact be all-True for degraded windows — but frames belonging to windows where that modality was *already* unavailable before forcing the op (so `degrade()` skipped it — `degradation.py:169: if len(cand) == 0: continue`) are *not* altered, yet their `r_star` (if the modality was already being reconstructed in the clean run too) is still mixed into this mean. This specifically muddies exactly the "remove" stress rows, which Task 4 of the earlier validation pass flagged as the only rows where `mean_r_degraded_on_altered_frames` is `null` (because `r_m` is undefined once `avail=False`) and where `r*_m`, not `r_m`, is the only candidate signal for "did the model notice."

## 7. Does the mechanism respond differently to IR / WV / VIS / PMW corruption?

Already partially answered by the prior validation pass using the existing aggregate `test_stress` table (`outputs/analysis/nio_chrono_v1/validation_report.md`, Task 4): PMW corruption reliably raises MAE (+1.3 to +5.1 kt across all 5 ops); IR/WV/VIS do not, within the resolution the aggregate table allows. That finding **cannot currently be checked at the per-frame level** (e.g. "does `r_pmw` drop more under PMW corruption than `r_ir` drops under IR corruption, in the same frames") because per-frame reliability under corruption is discarded (Task 3/6 above). The proposed plan's per-frame saving directly enables this finer-grained check.

## 8. Implementation bugs / limitations identified by this read

1. **`mean_r_star_when_reconstructed` not filtered to altered frames** — described in §6 above. This is a real inconsistency in `stress_test()`, not a data limitation.
2. **Stress test omits 3 of 8 degradation ops.** `mask_region`, `time_shift`, `drop_frames` exist in `degradation.py` and are used in training, but `STRESS_OPS` (`train.py:50`) only covers `remove`, `noise`, `contamination`, `blur`, `invert`. The brief's Task 5 explicitly asks for "masking regions" — not currently measurable without extending `STRESS_OPS` or adding a separate call.
3. **`r_m` is structurally undefined (NaN) exactly when `avail=False`.** For the `remove` op, this means the *only* measurable reliability signal is `r*_m` (reconstruction reliability), never `r_m` itself — any calibration claim about "reliability drops under removal" must be phrased in terms of `r*_m`, and bug #1 currently corrupts that signal.
4. **No per-frame error is ever computed under corruption anywhere in the codebase** (training pseudo-labels use `|mu_deg - mu_clean|` or a target-error-increase measure at training time only, per `pseudo_labels.py`; nothing analogous exists at eval time in `train.py`). A reliability-vs-error correlation claim is therefore currently impossible to make from existing code output, matching what the prior validation pass already reported as an open gap.
5. **Training-time pseudo-labels and eval-time `altered_*` ground truth are two different things that this audit's brief (Task 6) conflates slightly.** `pseudo_labels.py` produces soft labels `r~_m` used only inside the training loss (`training.py:43-47`) — they are never materialized to the predictions CSV, so they are not comparable one-for-one to the proposed per-frame-error-under-corruption calibration check. The correct comparison for *this* experiment is `r_m` (or `r*_m`) vs. the known, certain `altered_m` boolean that already exists per-frame in the stress-test predictions — not the training pseudo-labels.

## Proposed plan (not yet implemented)

### Minimal code changes

All changes are confined to `src/rmps/train.py`'s `stress_test()` function (and optionally a new, separate analysis script under `outputs/analysis/` — no change to `stages.py`, `model.py`, `degradation.py`, or `pseudo_labels.py`, i.e. the patent architecture is untouched):

1. Inside the `for m, key ...` / `for op ...` loop, after computing `d = attach_labels(pdf, labels, cfg).set_index("row")`, also compute a per-frame absolute error column: `d["abs_err_now"] = (d["pred_vmax_kt"] - d["vmax_kt"]).abs()`, and join in the clean-run's own per-frame error and `r_{key}`/`w_{key}` for the same rows (already available as `clean`).
2. Write this joined per-frame DataFrame (one file per modality×op, or one combined long-format file with `modality`/`op` columns) to a **new** output location, e.g. `outputs/models/rmps/nio_chrono_v1/stress_frames/<modality>_<op>.csv` — a new subfolder inside the existing run directory, not a modification of any existing file (`metrics.json`, `predictions_test.csv`, `best.pt`, `history.*` all stay untouched).
3. Fix the `mean_r_star_when_reconstructed` aggregate to filter by `alt`, matching every sibling statistic (bug #1).
4. Optionally extend `STRESS_OPS` to include `mask_region` (bug #2) — flagged as optional because it changes what `metrics.json["test_stress"]` would contain if re-run; running it as a *separate*, additional stress pass that writes to the new `stress_frames/` location instead would avoid touching `metrics.json` at all, which is cleaner to review and consistent with the project's "never overwrite existing experiment outputs" rule.

Because this only *adds* a new output file/folder and only touches the body of one function that is not the model, loss, or degradation definition, it does not change the patent architecture, does not require retraining, and does not touch `best.pt` or any existing file.

### Evaluation methodology for the actual stress-audit pass (once the above is approved)

1. Load `best.pt` exactly as `train.py` already does (`torch.load` + `model.load_state_dict`), in eval mode, no gradient — this is a read/inference-only pass, never a training step.
2. Re-run the modified `stress_test()` (or a standalone script calling the same `predict(force_op=..., force_modality=...)` path) over the test split only, using the **same seeds** already used in the baseline run (`tc.seed + 1000`, `train.py:488`) so results are directly comparable to `metrics.json["test_stress"]`.
3. For each modality × op, compute, from the per-frame saved file:
   - Δ-MAE / Δ-RMSE vs. the matched clean frames (already matches the existing aggregate table, as a consistency check that nothing broke).
   - Per-frame Δr (`r_degraded − r_clean`, restricted to frames where `altered_{key}` is True) and its distribution (mean/median/IQR), not just one mean.
   - Per-frame Δw similarly.
   - Pearson/Spearman correlation between `r_{key}` under degradation and `abs_err_now` under degradation, restricted to altered frames with a finite `r_{key}` (i.e. excluding `remove`, where `r_{key}` is NaN by construction — use `r_star_{key}` for `remove` instead, per finding #3).
   - A calibration check: split altered frames into reliability deciles and report mean `abs_err_now` per decile — this is the direct reliability-vs-known-corruption calibration check Task 6 asks for, using the certain `altered_*` ground truth rather than training pseudo-labels.
4. Repeat the above per modality to directly answer Task 7 (does IR/WV/VIS/PMW corruption produce different reliability responses), with the per-frame resolution the current aggregate table cannot provide.

### Expected output files (all new; nothing existing is modified)

| File | Content |
|---|---|
| `outputs/models/rmps/nio_chrono_v1/stress_frames/<modality>_<op>.csv` (20 files, or 1 combined) | Per-frame predictions + reliability + fusion weight + error, clean and degraded, for one modality×op |
| `outputs/analysis/nio_chrono_v1/reliability_calibration.csv` | Per-modality, per-op: Δr, Δw, correlation, decile table |
| `outputs/analysis/nio_chrono_v1/figures/stress_reliability_calibration_*.png` | Reliability-decile-vs-error plots, one set per modality |
| `docs/EXPERIMENT_01_RELIABILITY_AUDIT_RESULTS.md` | Write-up of findings, once the pass is run and reviewed |

### Reproducibility requirements

- Fixed seeds, matching the baseline run's convention (`tc.seed + 1000`, plus the existing per-modality/op offset `97*m + STRESS_OPS.index(op)`), recorded in whatever script performs this pass.
- `best.pt`, `rmps_config.yaml`, `predictions_test.csv`, `metrics.json`, `history.*` must all have identical file size/mtime before and after this experiment, exactly as `train.py` already records via `file_stamp()` for the original training inputs — the same before/after stamping should be applied here to `outputs/models/rmps/nio_chrono_v1/` as a whole.
- No change to `src/rmps/stages.py`, `model.py`, `degradation.py`, `pseudo_labels.py`, `losses.py`, or `config.py`.
- No new training, no `--resume`, no optimizer step anywhere in this experiment.

### Limitations of this proposed plan

- It can only audit the **existing trained model's** reliability behavior; it cannot fix the reliability/fusion mechanism itself (e.g. finding #3/#4 of the original validation report — that corrupted-PMW's fusion weight doesn't drop much — would still require retraining or a loss change, both out of scope here and not proposed).
- `mask_region` and the other two untested ops, if added, change the *coverage* of what "stress tested" means relative to the original `metrics.json`; this plan proposes keeping them in a separate output rather than touching `metrics.json`, but that means the two stress tables (old 20-row, new one) will not be directly comparable row-for-row unless both are read.
- The reliability-vs-error correlation and calibration-by-decile analyses will have limited statistical power per modality×op cell, since each cell is still bounded by the same 434-frame, 10-storm test set used throughout this project — this must be stated with any correlation number, exactly as the earlier validation report's Task 4 caveat already does for the clean-data version of this same correlation.

## What this document does not do

Per the brief, this is the audit and plan only. No code was edited, no stress test (existing or modified) was executed, and no file under `outputs/models/rmps/nio_chrono_v1/` was touched. The plan above is presented for review before any implementation step.
