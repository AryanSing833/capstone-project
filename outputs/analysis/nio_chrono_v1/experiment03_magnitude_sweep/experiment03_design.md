# Experiment 3 — Controlled Degradation Magnitude Sweep
## Phase 1 Design Document (DESIGN ONLY — not executed)

**Status: PLANNED, NOT STARTED.** This document and `experiment03_config.json` are the only
artifacts produced in this phase. No model was loaded, no inference was run, no checkpoint,
dataset, or Experiment 1/2 output was touched.

---

## 1. Research objective

Investigate whether the model's reliability scores and adaptive fusion weights respond
**proportionately** as corruption severity increases in a single modality, and whether that
response tracks prediction error.

**Central question:** *Does the model progressively reduce its trust in a modality as that
modality becomes increasingly corrupted, and does this response correspond to changes in
prediction error?*

Experiments 1 and 2 answered "does the mechanism react at all" to five corruption *types* at one
(randomly drawn) severity per frame. Experiment 3 isolates *one* corruption type (`noise`) and
varies only its *magnitude*, holding type, checkpoint, and test split fixed — separating "does it
react" (established) from "is the reaction proportionate" (open).

---

## 2. How the existing noise operation actually works

Source: [`src/rmps/degradation.py:83-86`](../../../../src/rmps/degradation.py)

```python
def _noise(s, sev, cfg, g):
    n = torch.randn(s["x"].shape, generator=g).to(s["x"]) * (sev * cfg.noise_sigma)
    s["x"].add_(torch.where(s["valid"], n, torch.zeros_like(n)))
    return torch.ones(s["x"].shape[0], dtype=torch.bool)
```

Key facts, confirmed by direct inspection of `degradation.py`, `config.py`, and
`nio_chrono_v1/train_config.json`:

1. **Additive Gaussian noise** with standard deviation `sev * noise_sigma`, added only to pixels
   where `valid` is `True` (invalid/missing pixels are left untouched, never fabricated).
2. **Operates on standardised fields.** The module docstring states explicitly: "Operations act on
   standardised values." Each channel was z-scored during preprocessing, so a noise std of `sev`
   is directly interpretable as *"sev standard deviations of that channel's own training-set
   variability,"* and this scale is comparable across IR/WV/VIS/PMW despite their different
   physical units — **but not across their distribution shapes** (see Section 7, risk 2).
3. **`noise_sigma` is a single scalar for all four modalities**, currently `1.0`
   (`train_config.json → rmps_config.degradation.noise_sigma`). So the actually-applied noise std
   at a given severity is simply `sev` in standardised units.
4. **`sev` is drawn per-sample, uniformly, every time** — `degradation.py:182`:
   `sev = cfg.severity_min + (cfg.severity_max - cfg.severity_min) * _u(generator)`. This line runs
   **even when `force_op`/`force_modality` pin the operation and modality** (used by Experiment
   1/2's stress test, `src/rmps/train.py:predict()` → `degrade(..., force_op, force_modality)`).
   **Consequence: Experiment 1/2's "noise" results already average over severity ∈ [0.2, 1.0]
   drawn randomly per frame — they are not a fixed-magnitude result.** This is the gap Experiment 3
   closes: it needs a mechanism to *pin* severity to an exact, chosen value per sweep run.
5. **Training's severity range is `severity_min=0.2`, `severity_max=1.0`**
   (`train_config.json`, confirmed matching `DegradationConfig` defaults in `config.py:152-153`).
   `config.py:validate()` additionally **enforces `0 < severity_min <= severity_max <= 1`** at
   config-construction time — a training-time choice, not a limit inside `_noise()` itself, which
   has no bound on `sev`. This matters for Section 4's extrapolation levels.
6. Noise does not change `valid`/`status`/`avail` — a noisy pixel stays "observed," unlike
   `remove`/`drop_frames`, which mark pixels `UNAVAILABLE`. So, unlike Experiment 1/2's `remove`
   rows, **reliability is never structurally undefined under `noise`** (as long as the modality was
   observed in that frame to begin with) — the only source of `NaN` reliability under `noise` is
   VIS's own pre-existing night-time unavailability (Section 7, risk 1), not the corruption itself.

---

## 3. Mechanism to pin an exact severity (no production-code change)

`degrade()`'s signature (`force_op`, `force_modality`) has no `force_severity` parameter, and we
are not permitted to modify `degradation.py`/`model.py`/`train.py`. The sweep therefore does **not**
touch those files. Instead, each severity level uses a **local, in-memory copy** of the loaded
`DegradationConfig` with `severity_min == severity_max == <target severity>`:

```python
import dataclasses
cfg_sev = dataclasses.replace(cfg.degradation, severity_min=level, severity_max=level)
sweep_cfg = dataclasses.replace(cfg, degradation=cfg_sev)   # cfg is the loaded RMPSConfig
pdf, extra = predict(model, test_ds, dev, sweep_cfg, force_op="noise", force_modality=m, gen=gen)
```

Because `degrade()` computes `sev = severity_min + (severity_max - severity_min) * u`, setting
`severity_min = severity_max = level` makes `sev == level` deterministically, regardless of the
random draw `u`. This reuses the exact production `_noise()` function unmodified; only a transient,
unsaved config copy differs. The saved `rmps_config.yaml` / `train_config.json` on disk are never
touched, and this local override is never passed through `config.validate()` (see risk below).

**Risk — bypassing `validate()`'s ≤ 1.0 cap for extrapolation levels (Section 4):** levels above
1.0 violate `0 < severity_min <= severity_max <= 1`, which is a *training-distribution* choice
recorded in `config.py`, not a physical limit inside `_noise()`. Constructing the sweep config via
`dataclasses.replace()` (not `from_dict()`/`validate()`) sidesteps that check deliberately so the
extrapolation levels can run at all. This is flagged explicitly here for approval — it is a
legitimate design choice for an inference-only magnitude sweep, but it is a deviation from how
`DegradationConfig` is normally constructed and should be called out, not silently bypassed.

---

## 4. Proposed severity levels

Anchored at the **exact training bounds** rather than arbitrary round percentages, per instruction:

| Level | `sev` | Status | Rationale |
|---|---|---|---|
| L0 | 0.0 | clean anchor | No noise added; matched to the existing `predictions_test.csv` (Section 5) |
| L1 | 0.2 | **in-range** | Training's `severity_min` — the *weakest* corruption the model was ever trained against |
| L2 | 0.4 | in-range | Midpoint of the lower half of the trained range |
| L3 | 0.6 | in-range | Midpoint of the trained range |
| L4 | 0.8 | in-range | Midpoint of the upper half of the trained range |
| L5 | 1.0 | **in-range** | Training's `severity_max` — the *strongest* corruption the model was ever trained against |
| L6 | 1.5 | **extrapolation** | 50% beyond the trained ceiling — tests whether the response continues or saturates outside the trained distribution |
| L7 | 2.0 | **extrapolation** | 2× the trained ceiling — a second, more extreme extrapolation point |

L0–L5 is the primary, validated-range sweep (6 points spanning exactly what training covered). L6–L7
are an explicitly separate, flagged extrapolation tier (Section 3's risk) — **recommend running and
reporting both tiers, but keeping them visually/statistically separated in the report**, since a
monotonic-looking trend inside [0.2, 1.0] says nothing about behaviour the model never saw in
training.

All four modalities (IR, WV, VIS, PMW) use the same 8 levels, tested independently (one modality
corrupted at a time, matching the patent's own "only degrade one modality" rule already enforced by
`config.validate()`: `max_modalities_per_sample == 1`).

---

## 5. Comparability with Experiments 1 and 2

- **Same test split.** `test_ds` built the same way as `_run_experiment01_stress_audit.py`:
  `eval_dataset(cfg, "test", labels, limit=0)` over the same chronological, storm-disjoint test
  segments (10 storms, 434 frames) — no new data, no leakage risk introduced.
- **Same checkpoint.** `outputs/models/rmps/nio_chrono_v1/best.pt`, loaded read-only, `model.eval()`,
  every forward pass under `torch.no_grad()` — identical loading pattern to both prior experiments.
- **Clean baseline reused, not recomputed.** L0 uses the existing `predictions_test.csv` directly
  (same file Experiments 1 and 2 both reused), so Experiment 3 cannot drift from the already-reported
  clean metrics. As an internal consistency check only (mirroring Experiment 1's
  `max_abs_diff_vs_existing_metrics_json` check), the runner will *also* execute a `sev=0.0`
  `force_op="noise"` pass per modality and assert it reproduces the clean metrics to floating-point
  precision — this validates the sweep mechanism itself before trusting L1–L7.
- **Same per-frame matching discipline.** Reuses `attach_labels()`, `reg_metrics()`, and the
  `_validate_stress_match()` / `altered_{key}` pattern from `train.py` and
  `_run_experiment02_reliability_audit`'s analysis conventions — every degraded-run row must match
  exactly one clean row by `row` id, and only truly altered frames (`altered_{key} == True`) enter
  the aggregate statistics, exactly as Experiments 1 and 2 did.

### Seeds (deterministic, to be recorded in `experiment03_run_report.json`)

**Corrected in the Phase-1 runner-correction pass (static validation; see
`experiment03_source_audit.md`).** The formula below is the one actually
implemented in `_run_experiment03_magnitude_sweep.py::crn_seed()`, which
differs from this document's original draft by **omitting the
`level_idx` term**:

```
base_seed      = train_config["train_choices"]["seed"]      # 20261127
SEED_OFFSET_E3 = 3000                                        # distinct from Experiment 1's 1000
seed(sample_idx, m) = base_seed + SEED_OFFSET_E3 + 97 * m + sample_idx
```

`m` is the modality index (IR=0, WV=1, VIS=2, PMW=3, matching `PRESENT_KEYS`
order already used throughout `train.py`); `sample_idx` is the position of
the sample in the (fixed-order, `shuffle=False`) `DataLoader` over the test
dataset for that modality's sweep.

**Why `level_idx` must not be in the seed (Common Random Numbers, CRN):**
the whole point of CRN is that the *same* `torch.Generator`, re-seeded
identically, is used to produce the degradation noise at **every** severity
level for a given `(sample_idx, modality)` pair. `_noise()`
(`degradation.py:83-84`) draws its standard-normal tensor *before* scaling
by severity:
```python
n = torch.randn(s["x"].shape, generator=g).to(s["x"]) * (sev * cfg.noise_sigma)
```
If `level_idx` were part of the seed, each severity level would get an
*independent* generator and therefore an independent underlying draw `z` —
destroying the CRN property and making paired within-sample severity
comparisons noisier than necessary. The seed must depend only on
`(sample_idx, modality)`, exactly as implemented.

**Generator construction — corrected.** The design originally referred to
a project-specific generator-factory function; no such function exists in
`degradation.py`. The runner constructs the generator the same way
`train.py`'s own stress test does (`train.py:354`):
```python
gen = torch.Generator().manual_seed(crn_seed(sample_idx, m_idx))
```
This is plain `torch.Generator`, re-constructed fresh per `(sample_idx,
modality)` pair, independently of severity level — verified by a
CPU-only RNG determinism test (two independently-constructed generators
with the same seed produce bit-identical `torch.randn` draws; different
`sample_idx` or modality indices produce different draws).

---

## 6. Measurements and statistical analysis

Per **(modality, severity level)**, computed only over frames where `altered_{key} == True`:

1. Mean reliability score, degraded (`mean_r_degraded`), and mean reliability on the same frames'
   clean pass (`mean_r_clean`, from `predictions_test.csv`) — so each severity level's delta is
   against the *same* clean reference, not a re-run.
2. Mean reliability change (`mean_r_degraded - mean_r_clean`).
3. Mean fusion weight, degraded and clean, on the same altered frames.
4. **Absolute** fusion-weight change (`mean_w_degraded - mean_w_clean`) — reported alongside, not
   instead of, percentage change, per the lesson already recorded in the Experiment 2 report
   correction (percentage change is misleading when the clean weight is small, e.g. IR).
5. Prediction MAE and RMSE at that severity level (current-intensity target, matching Experiments
   1/2's scope).
6. Mean change in absolute error vs. clean (`delta_abs_err`), per frame and aggregated.
7. Pearson and Spearman correlation between degraded reliability and degraded absolute error, at
   each severity level separately (same metric Experiment 2 computed once per modality/op; here
   computed once per modality/level, to see whether the *correlation itself* strengthens, weakens,
   or stays flat as severity rises).
8. **All per-frame rows retained** in `experiment03_per_frame_results.csv` (not only the aggregate
   summary) — matching the instruction and Experiment 1's own per-frame-first design.

### Monotonicity / proportionality / saturation analysis (the experiment's actual scientific payload)

For each modality, across the 6 in-range levels (L0–L5) and separately across all 8 levels
(L0–L7):
- Spearman correlation between **severity level** (ordinal, 0.0→1.0 or 0.0→2.0) and each of
  mean reliability, mean fusion weight, and mean absolute error — a strong negative
  severity-vs-reliability correlation with a strong positive severity-vs-error correlation is the
  "proportionate response" signature; a flat or non-monotonic relationship is not.
- Visual + numeric check for **saturation**: whether the marginal reliability/weight change per
  unit severity shrinks at higher levels (consistent with the sigmoid reliability head saturating)
  versus continuing linearly.
- Explicit flag for any **reliability-decreases-but-weight-increases** or
  **error-increases-without-reliability-response** cases, per level — mirroring Experiment 2's
  Section 11 finding that these are genuinely inconsistent cases, not assumed away.
- No causal claim; this remains an observational, single-checkpoint, single-test-split result, like
  Experiments 1 and 2.

---

## 7. Implementation risks identified

**Risk 1 — VIS structural missingness.** Experiment 2 (Section 3 of `experiment02_report.md`)
found VIS has real, non-corruption missingness (unavailable/constant at night) affecting ~19.6% of
its clean frames. The existing `degrade()` logic already handles this correctly and will be reused
unchanged: `observed = (avail & valid.any(spatial)).any(frame)` restricts candidate modalities to
those observed in *some* frame of the segment; if VIS is not observed in a segment at all, that
segment is skipped for the VIS/noise iteration (no fabricated degradation). Per-frame
`altered_vis` flags which frames actually got the noise applied, and all VIS aggregates will be
computed only over `altered_vis == True` frames, exactly like Experiments 1/2. **Reliability must
never be replaced with zero when undefined** — `predict()` already does
`r = np.where(avail, o["r"], np.nan)`, which this experiment reuses unchanged.

**Risk 2 — PMW (and VIS) distribution shape differs from IR/WV.** Standardisation equalises mean
and variance, not skew/kurtosis. PMW rain-rate is physically zero-inflated/heavy-tailed; VIS is
bounded reflectance. Adding Gaussian noise at a given `sev` is an equal-variance perturbation in
z-score space for all four modalities, but it is **not** guaranteed to be an equally "severe"
real-world corruption for a skewed field (PMW) as for a more symmetric one (IR/WV). The report must
state this explicitly rather than treating the severity axis as physically equivalent across
modalities — it is only *statistically* equivalent in standardised units.

**Risk 3 — extrapolation levels (L6/L7) bypass `config.validate()`'s `severity_max <= 1` bound**
(Section 3/4). This is a deliberate, flagged deviation for an inference-only sweep; it does not
alter any saved config file, but should be called out for explicit sign-off before execution, and
clearly separated from the in-range (L0–L5) results in the final report.

**Risk 4 — `noise_sigma` is one scalar shared by all four modalities.** Any cross-modality
"which modality degrades faster" comparison is therefore a comparison of *reactions to the same
standardised-noise input*, not of real-world noise susceptibility, since no per-modality noise
calibration exists in the current implementation. The report must frame cross-modality comparisons
accordingly.

**Risk 5 — reusing `predictions_test.csv` as the single clean anchor for all 8 levels** means any
pre-existing idiosyncrasy of that one clean pass (e.g. a particular frame's borderline reliability)
is shared across every severity-level delta for that frame. This is the same assumption Experiments
1 and 2 already made (and is the right one, for exact comparability) — noted here only so it is not
mistaken for a new choice.

**Risk 6 — `w` vs `w_hat` (added in the Phase-1 runner-correction pass).** `RMPSModel.forward()`
returns both a raw per-modality fusion score `w` and its row-normalized counterpart `w_hat`
(confirmed in `src/rmps/stages.py::AdaptiveFusion.forward`: `w_hat = w / w.sum(-1).clamp_min(EPS)`
in `"normalized"`/multiplicative mode, or `w_hat = w` directly in `"softmax"` mode, where the
softmax output is already normalized). The existing clean baseline
(`predictions_test.csv`'s `w_{key}` columns) and `train.py`'s own `predict()` both read `w_hat`,
not `w` — so this experiment reads `w_hat` throughout, for direct comparability with the existing
baseline. "Fusion weight" in this report therefore always means the normalized `w_hat`
(`sum_m w_hat_m == 1` per frame), not the pre-normalization raw score `w`.

**Risk 7 — a dataset item is a whole segment, not a single frame (added in the Phase-1
runner-correction pass).** `NIOSequenceDataset.__getitem__` returns one T-frame segment per item,
and `RMPSModel.forward()` returns per-frame outputs for the whole segment in one call
(`(B, T, ...)`-shaped tensors). The sweep therefore produces one result row per *frame* (via
`b["index"]`, the segment's original row ids), not one row per dataset item — matching exactly how
`predictions_test.csv` itself was produced (`train.py::predict()`), so row-level comparability with
the clean baseline is preserved.

---

## 8. Preservation rules carried over unchanged from Experiments 1–2

- Load `best.pt` read-only; `model.eval()`; every forward pass under `torch.no_grad()`.
- No training, no fine-tuning, no weight updates, no optimizer.
- No modification to `src/rmps/degradation.py`, `model.py`, `train.py`, `stages.py`, `config.py`, or
  any other architecture/training source file.
- No modification to the processed dataset, labels, or `rmps_config.yaml`/`train_config.json`.
- No modification to any Experiment 1 output (`per_frame_stress_audit.csv`,
  `experiment01_aggregate_stress_metrics.json`, `experiment01_run_report.json`) or Experiment 2
  output (`experiment02_reliability_audit/*`).
- File-stamp (size + mtime) every one of the above before and after the run and assert no change,
  exactly like `_run_experiment01_stress_audit.py` and `_run_experiment02.py` already do.
- All new files written only under
  `outputs/analysis/nio_chrono_v1/experiment03_magnitude_sweep/`.

---

## 9. Planned output files (none written yet except this document and the config)

| File | Status |
|---|---|
| `experiment03_design.md` | **written this phase** |
| `experiment03_config.json` | **written this phase** |
| `experiment03_per_frame_results.csv` | not started — requires inference |
| `experiment03_summary.csv` | not started — requires inference |
| `experiment03_run_report.json` | not started — requires inference |
| `experiment03_report.md` | not started — requires inference + analysis |
| severity-vs-reliability / weight / error plots | not started — requires inference |

No inference, no checkpoint load, and no execution of the sweep occurred in this phase.
