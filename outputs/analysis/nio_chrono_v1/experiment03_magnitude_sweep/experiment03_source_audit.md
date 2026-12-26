# Experiment 3 — Source-Grounded Audit Report
**Read-only audit. No checkpoint loaded, no inference run, no files modified except this report.**
**Sources inspected directly this pass, with confirmed stable SHA-256 (see prior forensic report):**
`src/rmps/degradation.py`, `src/rmps/modalities.py`, `src/rmps/config.py`, `src/rmps/train.py`,
`src/rmps/dataset.py`, `outputs/models/rmps/nio_chrono_v1/rmps_config.yaml`, and all three Experiment 3
draft files in full.

---

## Priority 1 — `train.py` modification (mtime 2026-11-30 11:31:42, vs. 2026-11-27 for the other four source files)

No git history exists to diff against, so this section states only what the **current** file contains and
whether that content is internally consistent with the other stable files and with the existing training
artifacts — not what changed.

Findings:
- `train.py`'s `STRESS_OPS = ("remove", "noise", "contamination", "blur", "invert")` (line 50) matches
  exactly the five ops present in `metrics.json → test_stress` (confirmed in the forensic report): every
  `(modality, op)` pair in that list — and no others — appears in `test_stress`. `mask_region`,
  `time_shift`, `drop_frames` are absent from both the constant and the artifact, consistently.
- `stress_test()` (line 338) seeds each `(modality, op)` generator as
  `seed + 97 * m + STRESS_OPS.index(op)` (line 354), called with `seed = tc.seed + 1000` (line 563,
  `tc.seed = 20261127`). This is **Experiment 1's** scheme, confirmed present and internally used by the
  normal training run — i.e. this is not new design-phase code, it is production code already exercised to
  produce `metrics.json`.
- `predict()` (line 203) is the single shared inference path used by both training-time validation and all
  stress/experiment passes; it accepts `force_op`/`force_modality`/`gen` and calls `degrade()` once per
  batch. Its row dict (lines 231–243) is the authoritative schema: `row`, `seg_pos`, `seg_len`,
  `pred_vmax_kt`, `sigma_vmax_kt`, `p_ri`, `fused_ok`, per-horizon `pred_vmax_t_plus_{h}h_kt`/`sigma_...`,
  and per-modality `avail_{key}`, `recon_{key}`, `r_{key}`, `r_star_{key}`, `w_{key}`, `altered_{key}`.
- No reference to `nio_chrono_v1`, `experiment03`, `CRN`, or `_make_generator` exists anywhere in
  `train.py`. The file contains nothing that looks written for, or in response to, Experiment 3.

**Assessment:** nothing in `train.py`'s current content is inconsistent with the stable `metrics.json`
artifact or with the other four source files. The mtime difference is real and unexplained (no commit
history to attribute it to a specific edit), but the content itself shows no sign of being broken,
half-edited, or diverging from what the training run already exercised. Per your instruction, this is
reported as an open, unresolved timestamp fact — not treated as evidence of harm.

---

## Priority 2 — Implementation audit (source-grounded, with line references)

### `degradation.py`
- `_noise(s, sev, cfg, g)` (lines 83–86): `n = torch.randn(s["x"].shape, generator=g).to(s["x"]) * (sev * cfg.noise_sigma)`, added only where `s["valid"]` is `True`, via `torch.where`. **Exact match** to the design doc's Section 2 quotation.
- `degrade()` (lines 144–189): severity is drawn at line 182: `sev = cfg.severity_min + (cfg.severity_max - cfg.severity_min) * _u(generator)` — runs unconditionally, including when `force_op`/`force_modality` are set (confirmed: no branch skips this line for forced calls). **Matches** design doc claim #4 in Section 2.
- `OPS` dict (line 139) confirms 8 ops total: `remove, mask_region, noise, contamination, blur, time_shift, drop_frames, invert`, asserted against `DEGRADATION_OPS` from `config.py` (line 141). Design doc's Section 2/4 references only `noise` — consistent, no overreach.
- No `_make_generator` function, or any generator-construction helper, exists in this file. Only a bare `torch.Generator()` instantiation pattern is used elsewhere (`train.py:481`, `train.py:354`): `torch.Generator().manual_seed(seed)`.
- `degrade()`'s signature is exactly `(batch, cfg, generator, force_op=None, force_modality=None)` — no `force_severity` parameter, confirming the design doc's Section 3 claim that severity-pinning must happen via a config copy, not a `degrade()` argument.

### `modalities.py`
- `PRESENT_KEYS = ("ir", "wv", "vis", "pmw")` (derived from `MODALITIES` tuple order, lines 30–40) → indices `ir=0, wv=1, vis=2, pmw=3`. **Matches** `experiment03_config.json`'s `modality_index_order` exactly.
- VIS and PMW are both tagged `mapping_status="unresolved"` against the patent's modality list (lines 35–39) — this is a pre-existing, documented ambiguity, not something Experiment 3 introduces or needs to resolve, since it only consumes the channel data, not its patent-mapping status.

### `config.py`
- `DegradationConfig` (line 145 on): `severity_min=0.2, severity_max=1.0, noise_sigma=1.0` defaults (lines 152–154), matching `rmps_config.yaml` exactly (see below).
- `validate()` (line 213): enforces `0 < severity_min <= severity_max <= 1` (line 223) — this check lives in `validate()`, a function **separate from** `_noise()`/`degrade()`, confirming the design doc's claim that the ≤1.0 bound is a construction-time validation choice, not a physical limit inside the operation itself.
- `from_dict()` (line 233) is the only path that calls `validate()`. `dataclasses.replace()` (used by the runner, not `from_dict()`) does not invoke it — confirming the design doc's Section 3 claim that the severity-pinning mechanism "is never passed through `config.validate()`" is accurate.

### `rmps_config.yaml`
- Confirmed current values: `severity_min: 0.2`, `severity_max: 1.0`, `noise_sigma: 1.0`, `p_degrade: 0.5`, `max_modalities_per_sample: 1`. **Exact match** to every numeric claim in `experiment03_design.md` Section 2 and `experiment03_config.json`'s `noise_sigma_from_train_config` field.

### `dataset.py`
- `NIOSequenceDataset.__getitem__` (line 152) returns a dict with keys `x, valid, status, cov201, avail, dt, y, ri, index` — this is the per-sample schema the runner's manual sample loop must replicate if it does not go through `train.py.predict()` (see Priority 3 discrepancy table, row 3).
- Modality axis is fixed at 4 (`check_modality_axis`, imported from `modalities.py`) — no SST/environmental channel exists anywhere in this pipeline, consistent with the design doc's Section 1 scope (IR/WV/VIS/PMW only).

---

## Priority 3 — Discrepancy table: Experiment 3 drafts vs. verified source

| # | Draft assumption | Actual implementation | Why it matters | Required correction |
|---|---|---|---|---|
| 1 | Runner line 180: `from rmps.degradation import degrade, _make_generator` | **`_make_generator` does not exist anywhere in `src/rmps/`** (confirmed by a project-wide search — zero matches). Only `degrade` is a real export. Every other seeded-generator call in the codebase (`train.py:354`, `train.py:481`) uses the bare pattern `torch.Generator().manual_seed(seed)` inline — there is no project convention of a `_make_generator` helper. | **Fatal.** The runner raises `ImportError` the moment `run_modality_sweep()` is called (line 180), before any inference happens. The runner as currently written cannot execute at all. This is also the single best piece of evidence *for* the Section B finding in the forensic report ("no execution occurred") — the script would have crashed instantly had it been run. | Replace the import with the inline pattern already used in `train.py`: construct the generator with `torch.Generator().manual_seed(crn_seed(sample_idx, m_idx))` directly, with no import from `degradation.py` beyond `degrade` itself. |
| 2 | `experiment03_design.md` §5 / `experiment03_config.json.seed_scheme`: `seed(m, level_idx) = base_seed + 3000 + 97*m + 11*level_idx` — **one seed per (modality, level)**, with no dependence on which sample is being processed (mirrors Experiment 1's one-generator-per-pass pattern at `train.py:354`). | The runner's actual `crn_seed(sample_idx, m_idx)` (line 104–105) computes `base_seed + 3000 + 97*m_idx + sample_idx` — **one seed per (sample, modality)**, deliberately invariant across severity levels (that is the entire mechanism of the Common-Random-Numbers design stated in the runner's own header comment, lines 13–17). | The documented formula and the implemented formula are **different designs**, not a transcription slip: the doc's formula cannot produce CRN (it has no sample term, so it would reuse one draw for the whole dataset per level, which is Experiment-1-style variance, not paired-comparison CRN); the runner's formula is deliberately built for CRN and cannot match the doc's intent either. Whichever is correct needs to be the one actually described. | Rewrite `experiment03_design.md` §5 and `experiment03_config.json.seed_scheme` to state the real, implemented formula (`base_seed + 3000 + 97*m_idx + sample_idx`) and explain the CRN property explicitly, since that is evidently the intended design (it's a materially better one for this experiment) — not the other way round. |
| 3 | `experiment03_design.md` §5 states the runner "reuses" `predict()` the same way Experiment 1/2 do ("Same per-frame matching discipline. Reuses `attach_labels()`... from `train.py`"). | The runner's `run_modality_sweep()` does **not** call `train.py.predict()`. It manually iterates `for sample_idx, sample in enumerate(dataset)` (line 208) and calls `degrade()` directly per-sample (lines 235–241) — bypassing `predict()`'s `DataLoader(batch_size=1)` loop, its tensor-to-numpy extraction block (`train.py` lines 215–229), and its row-dict construction (lines 231–243) entirely. Whether the runner's own hand-rolled extraction logic (not fully re-verified here — the full ~700-line body between the import and `main()` was not exhaustively read against `predict()` line-for-line) reproduces the same column names, same `np.where(avail, r, nan)` missing-reliability rule, and same `altered_{key}` semantics is **not yet confirmed**, only plausible from the fragment inspected. | If the runner's manual loop diverges from `predict()`'s extraction logic in any column semantics (e.g. how `r_star` or `altered_{key}` is computed), Experiment 3's results would not be comparable to Experiments 1/2 even though the design doc claims identical methodology. | Before any execution, line-by-line diff the runner's manual per-sample extraction block against `train.py.predict()` lines 213–246, or refactor the runner to call `predict()` directly with a custom `gen` per call (one call per `(modality, level)` over the whole dataset, which is what `predict()` already supports) instead of reimplementing it. |
| 4 | `experiment03_config.json` claims `"inference_or_training_occurred_this_phase": false` and `"checkpoint_loaded_this_phase": false`. | Confirmed consistent with the forensic report: no `experiment03_per_frame_results.csv`, `_run_report.json`, or any other execution-output file exists, and the import bug in row 1 means the runner cannot have completed a run even if attempted. | No discrepancy — this claim is accurate given current evidence. | None needed. |
| 5 | Design doc §3 and config.json's `severity_pinning_mechanism` both state the pinning "bypasses `config.validate()`'s severity_max<=1 cap" for L6/L7, flagged for approval. | Confirmed accurate: `validate()` (`config.py:213`) is only invoked from `from_dict()` (`config.py:233`); `dataclasses.replace()` never calls it. | No discrepancy. | None needed — this is correctly documented and still requires your explicit sign-off before L6/L7 are run, per the design doc's own flag. |

---

## Priority 4 — Corrected-methodology assessment

- **Fixed noise severities:** Supported, exactly as designed — `dataclasses.replace(cfg.degradation, severity_min=level, severity_max=level)` deterministically pins `sev` in `degrade()` (confirmed at `degradation.py:182`). No change needed here.
- **Common Random Numbers:** Can be implemented reliably, but only once the `_make_generator` import is removed (row 1) and the per-sample generator is constructed inline as `torch.Generator().manual_seed(crn_seed(sample_idx, m_idx))`. The CRN design itself (same seed per (sample, modality) across all 8 levels) is sound and is a genuine improvement over Experiment 1/2's per-pass-only seeding — but it must be implemented via the manual loop (row 3), since `predict()` takes one `gen` per whole-dataset call and has no per-sample generator hook. This is a structural reason the runner could not simply call `predict()` unmodified for the CRN design — a legitimate justification for diverging from predict(), but one the design doc should state explicitly rather than claiming full reuse.
- **Clean baseline paired by original test-frame row:** Supported. `predict()`'s row dict always carries the original `row` index (`train.py:231`, sourced from `dataset.py`'s `index` key, which is the original h5 frame index, never renumbered). The runner's manual loop would need to preserve this same `row`/`index` field for the join against `predictions_test.csv` to work — confirm this explicitly once the manual-loop audit (row 3) is completed.
- **Reliability and fusion weights extraction:** Can be extracted correctly, but only by replicating `predict()`'s exact rule `r = np.where(avail, o["r"], np.nan)` (`train.py:221`) and the `w_{key}` assignment (`train.py:241`) inside the runner's manual loop — not yet independently confirmed the runner does this identically (row 3).
- **VIS missingness / PMW characteristics:** Handled correctly in the *design* — `degrade()`'s `observed` gating (`degradation.py:162`) already restricts candidate modalities to those observed in some frame of the segment, reused unchanged by any caller including a manual one. No production code change is needed for this; it falls out of calling `degrade()` as-is.
- **L0–L5 vs L6–L7 defensibility:** L0–L5 is defensible — it spans exactly the trained `severity_min`/`severity_max` range confirmed in `rmps_config.yaml`. L6–L7 is only defensible as an explicitly separated, flagged extrapolation tier (as the design doc already proposes) — this remains a methodology judgment call for you to approve, not a source-code question.
- **Can any of this be done without modifying production code?** Yes — every finding above is fixable entirely within the Experiment 3 runner script. No change to `degradation.py`, `config.py`, `train.py`, `model.py`, or `dataset.py` is required or recommended.

---

## Summary for approval

One **fatal, confirmed bug** (row 1) prevents the runner from executing at all in its current form — which is also independent corroborating evidence that no execution occurred. One **design-vs-implementation mismatch** (row 2) needs a documentation correction, not a code change, since the implemented CRN formula is the better design. One **unverified claim** (row 3) needs a direct line-by-line diff before this design can be trusted to produce Experiment-1/2-comparable output. Everything else audited — the noise operation, severity pinning, config validation bypass, modality ordering, and VIS/PMW handling — is confirmed accurate against the current, stable source files.

No checkpoint was loaded, no inference was run, and no Experiment 3 file other than this report was written or modified during this audit.

**Stopping here per your instruction. Awaiting your approval of the corrected design before any implementation changes.**
