# IR Reliability vs. Fusion Weight — Read-Only Root-Cause Investigation

Date: 2026-12-01 (original investigation); **corrected 2026-12-02** against the final `Patent Application.docx` — see §13. Status: read-only investigation. No model loaded, no inference run, no training, no GPU use. No production code, configuration, dataset, checkpoint, or Experiment 1/2/3 result file was modified. L6/L7 were not run. No additional experiment was started or approved.

**A pre-correction backup of this file (as originally written on 2026-12-01) is preserved at `IR_RELIABILITY_FUSION_ROOT_CAUSE_REPORT.PRE_CORRECTION_BACKUP.md` in this directory, verified byte-identical to the pre-correction version before this edit was made.**

---

## 1. Executive summary

The IR contradiction is **real, specific to IR, reproducible from existing data, and not an implementation bug**. It is a legitimate — if undesirable, and, per the correction in §13, patent-alignment-relevant — consequence of two verified, as-coded design choices:

1. The deployed fusion mode is `"normalized"` (`rmps_config.yaml:34`), in which the per-modality fusion weight is `w_m = softplus(f_m(z_m, r_m, d_m, h_{t-1}))`, normalized by the sum over modalities. Reliability `r_m` is only **one scalar input feature** (1 of 130 input dimensions) to a learned MLP `f_m` — it is **not** a multiplicative gate on the weight. The final application explicitly offers a second formulation, `z_F = Σ_m r_m·w_m·z_m` ("multiplicative"), in which the **effective coefficient** `coef_m = r_m·w_m` (raw, pre-normalization `w_m`, not the normalized `ŵ_m`) is coupled to reliability directly, so `coef_m → 0` as `r_m → 0`. This does **not** establish that the coefficient, or the resulting contribution `coef_m·z_m`, decreases for every finite decrease in `r_m`: the raw learned fusion score `s_m` — and hence raw `w_m = softplus(s_m)` — is itself free to rise as `r_m` falls, as apparently happens for IR's learned score (§3, §6); whether that rise offsets the falling `r_m` is a separate, unresolved question (see `IR_RELIABILITY_FUSION_CORRECTION_PROPOSAL.md` §2 for the exact algebraic condition). That formulation exists in the codebase (`stages.py:219`, `coef = r * w` in the `"multiplicative"` branch) but is **not the one selected in config** for this trained model.
2. Because `f_m`'s input is dominated by the 64-dimensional latent `z_m` (plus 64-dim hidden state `h`) versus the single scalar `r_m`, the learned scoring function is far more sensitive to the *statistics of the (possibly corrupted) latent itself* than to the explicit reliability scalar. For IR specifically, injecting Gaussian noise directly into the IR channel before encoding apparently produces a latent `z_ir` that the learned `f_ir` scores *higher*, even as the separately-computed `r_ir` collapses. No equivalent effect was learned for WV or VIS; PMW's weight falls together with its reliability, as expected.

This is a **modality-specific, learned behavior of the trained scoring network**, not a formula sign error, not a normalization bug (the weights sum to exactly 1.0 in every case checked), and not an artifact of extrapolation (all severities tested, 0.0-1.0, are within the model's trained degradation range, `severity_min=0.2, severity_max=1.0` per `rmps_config.yaml:75-76`).

**Correction note (§13): the original version of this report concluded "no patent non-compliance" based on the superseded `Patent.pdf`'s looser wording. The final `Patent Application.docx` uses materially stronger, directional claim language, under which this IR behavior is a direct, measured contradiction of the application's stated requirement for the deployed configuration. See §13 for the corrected conclusion; §§1-6, 9-11 below (the technical/data findings) are unchanged from the original investigation and remain valid regardless of which patent document is authoritative.**

---

## 2. Source-code execution path (Phase 1)

Traced in full from `src/rmps/model.py`, `src/rmps/stages.py`, `src/rmps/degradation.py`, `src/rmps/pseudo_labels.py`, `src/rmps/train.py`, and `outputs/models/rmps/nio_chrono_v1/rmps_config.yaml`.

| Step | Where | What happens |
|---|---|---|
| Encoding | `model.py:88`, `self.encoders(x, valid)` | Each modality's (possibly degraded) image is encoded independently to `z_m` (64-dim). |
| Quality | `model.py:89` | `q_m` computed from coverage/availability/learned image features (no age; `use_age: false`). |
| Consistency | `model.py:90`, `stages.py:129` | Cosine similarity between projected latents → `d_m` (aggregated disagreement with available partners). |
| **Reliability** | `model.py:91`, `stages.py:158-181` (`ReliabilityEstimator`) | `r_m = sigmoid(MLP([z_m, q_m, d_m, has_partner, h_prev]))`, scalar in [0,1] (`reliability_form: scalar_sigmoid`). |
| **Fusion** | `model.py:108`, `stages.py:184-221` (`AdaptiveFusion`) | See §3 below — this is where the contradiction originates. |
| Temporal | `model.py:110` | GRU over `z_F`. |

Key fact confirmed directly in code: `r_m` and `d_m` are each **scalar** inputs to the fusion-score MLP, concatenated with the full 64-dim `z_m` and 64-dim `h_prev` (`stages.py:200`: `mlp(latent + 2 + h_dim, hidden, 1)`, i.e. 64 + 2 + 64 = 130 input dims, of which `r_m` is exactly 1). There is no architectural mechanism that forces the MLP's output to move inversely with `r_m` — that relationship, if it exists, is purely learned.

Reliability is computed **after** encoding and **before** fusion, but it does **not feed back** into what `z_m` fusion sees except as that one scalar channel. The raw, degraded latent `z_m` (not a "cleaned" or reliability-weighted version of it) is what the fusion-score MLP actually looks at most of.

Checkpoint `best.pt` was **not loaded**; this trace is from reading the module source only, consistent with the restriction.

---

## 3. Actual mathematical equations, as implemented (Phase 1 cont'd, Phase 4)

From `stages.py:184-221` (`AdaptiveFusion`), for `cfg.model.fusion == "normalized"` (the value actually in `rmps_config.yaml:34`):

```
third_m          = d_m                                     (stages.py:203; only "softmax" mode uses 1-d)
s_m              = f_m( concat[z_m, r_m, d_m, h_{t-1}] )    (stages.py:204, one MLP per modality m)
w_m              = softplus(s_m) * usable_m                 (stages.py:217)
ŵ_m              = w_m / Σ_j w_j   (clamped ≥ EPS)           (stages.py:218)
coef_m           = ŵ_m                                       (stages.py:219, "normalized" branch)
z_F              = Σ_m coef_m * z_m                          (stages.py:220)
```

This **is** the final application's formula (`w_m = F(z_m, r_m, d_m, h_t)`, `w~_m = w_m / Σ_j w_j`, `z_F = Σ_m w~_m z_m`), implemented faithfully. `r_m` is a genuine input to `F` as the application specifies in its Detailed Description — that permissive section does **not** say `F` must be monotonically decreasing in `r_m`. (The application's separate Claims-and-vision section does make a directional statement; see §13.)

The application's **alternative** multiplicative formulation: `z_F = Σ_m r_m · w_m · z_m`, is also implemented (`stages.py:219`, `coef = r * w` when `self.mode == "multiplicative"`, using the **raw**, pre-normalization `w_m`, not `ŵ_m`), but `rmps_config.yaml:34` sets `fusion: normalized`, so **the multiplicative gate is not active in this trained checkpoint.** Under "multiplicative", the effective coefficient `coef_ir = r_ir·w_ir` is guaranteed to approach zero only in the limit `r_ir→0`, for any finite raw `w_ir`. It is **not** guaranteed to decrease for a partial decrease in `r_ir`: the raw learned fusion score `s_ir` (and hence raw `w_ir = softplus(s_ir)`) could rise enough to offset a falling `r_ir`, exactly the behavior measured for the *normalized* `ŵ_ir` in §3 below. Whether that offset would also occur for the raw, unnormalized product under this trained network is unknown — no raw `w_ir` was ever logged for this checkpoint (see `IR_RELIABILITY_FUSION_CORRECTION_PROPOSAL.md` §2 for the exact condition and `FINAL_PATENT_ALIGNMENT_AUDIT.md` §4 for the data-availability gap).

**Numerical example from actual Experiment 3 data** (IR sweep, mean over 434 altered frames per severity level, from `experiment03_per_frame_results.csv`):

| sev | mean r_ir | mean ŵ_ir | mean ŵ_wv | mean ŵ_vis | mean ŵ_pmw | Σŵ |
|---|---|---|---|---|---|---|
| 0.2 | 0.9440 | 0.0635 | 0.4008 | 0.0950 | 0.4406 | 1.0000 |
| 0.4 | 0.4441 | 0.0981 | 0.3867 | 0.0867 | 0.4286 | 1.0000 |
| 0.6 | 0.2448 | 0.1115 | 0.3780 | 0.0824 | 0.4280 | 1.0000 |
| 0.8 | 0.2195 | 0.1158 | 0.3732 | 0.0801 | 0.4309 | 1.0000 |
| 1.0 | 0.2104 | 0.1176 | 0.3703 | 0.0787 | 0.4333 | 1.0000 |

`r_ir` falls 78% (0.944→0.210) while `ŵ_ir` *rises* 85% (0.0635→0.1176). `Σŵ = 1.0000` exactly at every level (normalization is correctly implemented; this is not a normalization bug). WV's and VIS's shares shrink somewhat as IR's share grows (consistent with the shared denominator), and the magnitude of IR's own rise (+0.054 absolute) is larger than what WV's (-0.030) and VIS's (-0.016) declines alone would mechanically produce if IR's own raw score were flat. This arithmetic is consistent with a hypothesis that IR's own raw score `s_ir` is rising, not purely a "borrowed" share from the denominator — but it is an inference from the *normalized* `ŵ_ir` values only, since no raw, pre-normalization `w_ir` was ever logged for this checkpoint. The quantitative split between the two effects is not established and remains unresolved (see §6 and §9 for the full reasoning and its limits).

---

## 4. Experiment 3 data verification (Phase 2)

Verified independently from `experiment03_per_frame_results.csv` (10,416 rows, 42 columns; loaded read-only, no model execution). Per-severity-level means, restricted to frames where the swept modality was actually altered (`altered_{mod} == True`), n=434 per level for IR/WV/PMW, n ≤434 for VIS (see NaN note below):

**IR** (confirms the task's reported figures almost exactly):

| sev | n | mean r | mean r (clean) | mean w | mean w (clean) | MAE degraded (kt) | MAE clean (kt) |
|---|---|---|---|---|---|---|---|
| 0.2 | 434 | 0.9440 | 0.9987 | 0.0635 | 0.0483 | 12.037 | 12.033 |
| 0.4 | 434 | 0.4441 | 0.9987 | 0.0981 | 0.0483 | 11.998 | 12.033 |
| 0.6 | 434 | 0.2448 | 0.9987 | 0.1115 | 0.0483 | 12.109 | 12.033 |
| 0.8 | 434 | 0.2195 | 0.9987 | 0.1158 | 0.0483 | 12.249 | 12.033 |
| 1.0 | 434 | 0.2104 | 0.9987 | 0.1176 | 0.0483 | 12.362 | 12.033 |

**PMW** (reported as "behaving differently" — confirmed: both r and w fall together):

| sev | n | mean r | mean r (clean) | mean w | mean w (clean) | MAE degraded (kt) | MAE clean (kt) |
|---|---|---|---|---|---|---|---|
| 0.2 | 434 | 0.3912 | 0.9974 | 0.3883 | 0.4482 | 13.876 | 12.033 |
| 0.4 | 434 | 0.1158 | 0.9974 | 0.3101 | 0.4482 | 16.125 | 12.033 |
| 0.6 | 434 | 0.1114 | 0.9974 | 0.2976 | 0.4482 | 16.680 | 12.033 |
| 0.8 | 434 | 0.1098 | 0.9974 | 0.2944 | 0.4482 | 16.920 | 12.033 |
| 1.0 | 434 | 0.1077 | 0.9974 | 0.2932 | 0.4482 | 17.066 | 12.033 |

**WV** (barely responds at all — reliability and weight both nearly flat):

| sev | n | mean r | mean r (clean) | mean w | mean w (clean) |
|---|---|---|---|---|---|
| 0.2 | 434 | 0.9965 | 0.9966 | 0.4060 | 0.4055 |
| 1.0 | 434 | 0.9956 | 0.9966 | 0.4141 | 0.4055 |

**VIS** (r and w both decline on average, but with a data caveat):

| sev | n | mean r | mean r (clean) | mean w | mean w (clean) |
|---|---|---|---|---|---|
| 0.2 | 434 | 0.8975 | 0.9976 | 0.0817 | 0.0980 |
| 0.4 | 434 | 0.2425 | 0.9976 | 0.0638 | 0.0980 |
| 1.0 | 434 | 0.2765 | 0.9976 | 0.0734 | 0.0980 |

Normalization check (sum of all 4 weights): **exactly 1.0000** at every severity level, for every modality's sweep — confirms `ŵ_m = w_m / Σ_j w_j` is correctly implemented with no leakage or rounding anomaly large enough to show at 4 decimals.

Paired comparison: all deltas above are against the *same* clean-anchor baseline (`predictions_test.csv`, joined per `row` id by `enrich_with_clean_baseline()`, `train.py` pattern), not unrelated population averages — satisfying Phase 2's instruction to use paired, not population, comparisons.

**Data caveat on VIS**: 425 of 2,170 VIS-sweep altered-frame rows have `r_vis == NaN`. This is consistent with documented, pre-existing behavior, not an artifact of this analysis: VIS is unavailable in ~30% of NIO frames (night-time/constant channel, per `docs/TCIR_IO_PATENT_COMPATIBILITY.md` row 8, and `rmps_config.yaml:12`, `constant_channel_policy: unavailable`), and `pseudo_labels.py:12` and the `ReliabilityEstimator` design state that "a modality that is not observed in a frame gets no r label" — i.e. `avail=False` frames have no `r` computed at all, so `degrade()` marking the frame `altered_vis=True` (attempted) while the modality was already unavailable before degradation correctly yields `NaN`, not a corrupted or fabricated value.

Spearman correlations (pooled over sev ∈ {0.2,...,1.0}, altered frames, rows with finite values):

| modality | n | sev→r ρ | sev→w ρ | r→w ρ |
|---|---|---|---|---|
| **ir** | 2170 | **−0.823** (p≈0) | **+0.427** (p=7.7e-97) | **−0.586** (p=2.6e-200) |
| wv | 2170 | −0.061 (p=4.5e-3) | +0.027 (p=0.21, n.s.) | +0.082 (p=1.2e-4) |
| vis | 1745 | −0.226 (p=1.4e-21) | −0.042 (p=0.076, n.s.) | **+0.675** (p=1.2e-232) |
| pmw | 2170 | −0.480 (p=2.4e-125) | −0.347 (p=1.5e-62) | +0.121 (p=1.7e-8) |

**This table is the clearest single piece of evidence in the investigation.** IR is the *only* modality where reliability and fusion weight move in significantly opposite directions (negative `r→w` correlation, and a positive `sev→w` trend even as `sev→r` is strongly negative). VIS shows the healthy/expected pattern most strongly (`r→w` = +0.675: lower reliability does track lower weight, when a value exists at all). PMW's weight and reliability both decline with severity as the task description states, even though its pooled `r→w` sign is a small positive (likely confounded by other covariates varying with severity; the severity-level means in the table above are the more reliable description of PMW's behavior). WV is nearly inert to this particular Gaussian-noise degradation in both reliability and weight.

---

## 5. Per-modality comparison (Phase 3)

Answering directly: **the inverted reliability/weight relationship is specific to IR.** It is not a general property of the fusion mechanism — if it were a systemic bug (e.g. a sign error in the fusion formula or in how `r_m` is wired into `f_m`), the same sign flip would appear for all four modalities, which it does not:

- **IR**: reliability collapses, weight *rises*. Unique among the four.
- **WV**: almost no reaction in either reliability or weight — the model appears to treat Gaussian noise on WV as nearly inconsequential (possibly because WV's raw signal statistics are naturally noisier/smoother, so the induced severity-scaled noise looks less anomalous to `f_wv` and to the reliability estimator than the same relative noise does on IR).
- **VIS**: reliability drops sharply (large fraction already missing/NaN at night); when present, lower reliability does correspond to lower weight (`r→w` ρ=+0.675) — the expected, "healthy" direction.
- **PMW**: reliability and weight decline together as severity rises — explicitly the behavior the task's own framing (and `docs/PATENT_IMPLEMENTATION_PLAN.md` §6 addendum) already flagged as expected, and it is confirmed here. PMW also has the largest increase in prediction error under degradation (MAE 12.03→17.07 kt), consistent with PMW carrying the largest clean fusion weight (`mean_w_pmw_clean ≈ 0.44-0.45`) and therefore being the most load-bearing modality, as `docs/PATENT_IMPLEMENTATION_PLAN.md` §6 already noted from the earlier stress-test (Experiment 1).

Checking whether other modalities' weights move when IR specifically is degraded (testing H5, "indirect increase via other modalities"), using the IR-sweep rows only:

| sev (IR degraded) | mean ŵ_ir | mean ŵ_wv | mean ŵ_vis | mean ŵ_pmw |
|---|---|---|---|---|
| 0.2 | 0.0635 | 0.4008 | 0.0950 | 0.4406 |
| 0.4 | 0.0981 | 0.3867 | 0.0867 | 0.4286 |
| 0.6 | 0.1115 | 0.3780 | 0.0824 | 0.4280 |
| 0.8 | 0.1158 | 0.3732 | 0.0801 | 0.4309 |
| 1.0 | 0.1176 | 0.3703 | 0.0787 | 0.4333 |

WV's and VIS's shares *do* shrink somewhat as IR's severity rises (consistent with H5 contributing *some* of the effect through the shared normalization denominator — this is mechanically guaranteed by `Σŵ=1`). The arithmetic does not support H5 as the *sole* explanation: IR's own share change (+0.0541 absolute, +85% relative) is larger than WV's decline (−0.0305, −7.6% relative) and VIS's decline (−0.0163, −17.2% relative) individually, and PMW's share is roughly flat to slightly non-monotonic (0.4406→0.4286→0.4333, a small net decline of only −0.0073, −1.7% relative). The clean baseline weights when the *other* three modalities are the one being swept (e.g. `w_ir_clean` under the WV/VIS/PMW sweeps, reported in §3-adjacent tables) also show `w_ir_clean` sitting consistently around 0.048-0.051 — IR's share only rises this much specifically when **IR itself** is degraded, not as a generic consequence of *any* modality being degraded. This localizes *where* the effect is observable (specifically when IR itself is degraded), but does not by itself establish *that* IR's own raw score is the primary cause: it cannot be fully decomposed into "IR's own raw score" vs. "borrowed share from the shrinking denominator" without the pre-normalization `w_m` values, which Experiment 3 did not save (see §9, unresolved items). H5 is not excluded as a partial contributor, and H1 (IR's own raw score rising) is not confirmed as the dominant driver — the aggregate arithmetic above is *suggestive* of H1 contributing more than H5, but the exact quantitative split remains unresolved.

---

## 6. Explanation of the IR contradiction (Phase 4 cont'd)

Putting §2-5 together, the most evidence-supported explanation is below. Points 1, 2, and 4 are directly observed from code and from the Experiment 3 `ŵ`/`r` data. Points 3 and 5 describe the **raw-score hypothesis** — a plausible, code-grounded inference about the unlogged raw fusion score, not a direct measurement; §9 states explicitly why it is not yet confirmed.

1. **(Observed)** Reliability `r_ir` and fusion weight `ŵ_ir` are **computed by two separate learned sub-networks** (`ReliabilityEstimator` and `AdaptiveFusion.f`) that both take `z_ir` as an input, but are not tied to each other by any hard constraint in the `"normalized"` fusion mode. `r_ir` enters `f_ir` only as one scalar among 130 input dimensions (§2).
2. **(Observed)** Gaussian noise injected into the IR channel (`degrade(..., force_op="noise", force_modality=m_idx)`, confirmed in the Experiment 3 runner) changes `z_ir`'s statistics substantially — enough that the separately-trained reliability head confidently (and, by the model's own internal consistency/quality signals, correctly) flags it as unreliable, `r_ir` falling from 0.944 to 0.21 over the swept range.
3. **(Hypothesis, not directly measured)** The *same* noisy `z_ir` is hypothesized to shift the fusion-scoring MLP's raw output `s_ir = f_ir(z_ir, r_ir, d_ir, h)` **upward** rather than downward — inferred from the normalized `ŵ_ir` rising more than passive denominator-sharing alone would produce (§5), not from a directly observed `s_ir` or raw `w_ir`, neither of which was logged. Because the dominant inputs to `f_ir` are the 64-dim `z_ir` and 64-dim `h`, not the 1-dim `r_ir`, such a rise is architecturally possible and not forbidden by the fusion formula as the application's Detailed Description states it (though it is in tension with the Claims-and-vision language — see §13). A plausible mechanistic driver (not independently provable without re-running the model, which is out of scope here): additive Gaussian noise increases the raw variance/edge-content of the IR latent in a way the network may have learned to associate — during normal (non-degraded) training data — with "detailed/high-information" cloud structure, since IR convective structure is itself high-contrast; the model was never given an explicit incentive during training to decouple "textured/high-variance" from "reliable" for this specific channel.
4. **(Observed)** This is **IR-specific**: WV shows almost no response (its Gaussian-noise-perturbed statistics apparently don't trigger the same effect in either `r` or `w`), VIS and PMW show the intuitively "healthy" pattern (lower `r` → lower or flat `w`). A genuine formula-level bug (e.g., a missing negative sign, or `r_m` wired in backwards) would not produce a result this cleanly localized to one of four structurally identical modality-specific MLPs; a **learned, data-driven idiosyncrasy of the IR-specific sub-network's weights** is the explanation best supported by the evidence.
5. **(Hypothesis, not directly measured)** The normalization step itself (`ŵ_m = w_m/Σw_j`) is verified correct (`Σŵ = 1.0000` always). Since `Σŵ_m=1`, some of IR's own normalized-share increase is mechanically "funded" by modest declines in WV's and VIS's shares; §5 shows IR's own change is larger than what passive denominator-sharing from the other three would produce on its own, which is *suggestive* that IR's own raw score rising is the larger contributor rather than a pure pass-through from the other modalities. This is an inference from the normalized `ŵ_m` values, however, not a measurement of the raw, pre-normalization `w_m` — no such value was ever logged for this checkpoint, so **the quantitative split between IR's own-score effect and denominator-sharing (H1 vs. H5) remains unresolved**, not confirmed (see §9).

---

## 7. Is this a bug, a design limitation, or a patent-alignment issue? (revised — see §13)

**Conclusion: a design limitation, not a code bug — and, under the final application's claim language, a demonstrated patent-alignment issue for this trained configuration (corrected from the original "no patent non-compliance" conclusion; see §13).**

- **Not a bug**: The normalization arithmetic, the reliability estimator, and the fusion-score MLP all execute exactly as specified by `rmps_config.yaml` and as coded in `stages.py`/`model.py`. No discrepancy was found between the documented formula and the executed code. The weights sum to 1.0 in every case checked. No sign error, no mis-wired tensor, no off-by-one in modality indexing was found (`MODALITY_IDX` and `PRESENT_KEYS` ordering is consistent throughout).
- **A design limitation**: The `"normalized"` fusion mode, as configured for this model, does **not architecturally guarantee** that `w_m` falls when `r_m` falls — `r_m` is advisory input to a free-form learned function, not a gate. The application's own `"multiplicative"` alternative (`z_F = Σ r_m w_m z_m`) would more directly enforce that coupling (subject to the caveats in the Correction Proposal §2), and is already implemented in the codebase, but is not the mode selected for `nio_chrono_v1`. Separately, training apparently did not instill the same r↔w coupling for IR that it did (to varying degrees) for VIS and PMW — this is a property of what the specific trained weights learned.
- **Patent-alignment issue, per §13**: the final application's Claims-and-vision section states, in directional terms, that fusion weights decrease in response to a decrease in reliability. For IR, under the deployed configuration, this is demonstrably not what happens. This is a demonstrated behavioral mismatch against that specific claim language, for this specific trained configuration — not a confirmed source-code defect (the code matches its own specification) and not a legal conclusion (none is made; see §13).

---

## 8. Patent comparison (Phase 5) — see §13 for the corrected conclusion

| | Application specifies | Implementation does | Left open by the application |
|---|---|---|---|
| Reliability `r_m` | `r_m = R(z_m, q_m, d_m, h_t)`, scalar/vector/distribution, form not fixed | Scalar sigmoid, exactly as one of config's allowed choices (`reliability_form: scalar_sigmoid`) | The exact network family for `R` |
| Fusion `w_m`/`ŵ_m` | `w_m=F(z_m,r_m,d_m,h_t)`; `ŵ_m=w_m/Σw_j`; `z_F=Σŵ_m z_m` (Detailed Description); alternatives explicitly allowed: multiplicative `Σ r_m w_m z_m`, or softmax | Implements **all three** modes (`stages.py:197,210-219`); config selects `"normalized"` for this checkpoint | Which of the three to use; whether/how strongly `F` must depend monotonically on `r_m` under the "normalized" mode specifically |
| "Fusion weights... decrease in response to a decrease... in reliability" (Claims and vision) | States a directional requirement, not merely that `r_m` is an input | For IR, under the `"normalized"` mode as trained, this requirement is **not realized** — contribution rises as reliability falls | The application does not specify which of its three named fusion forms satisfies this directional language most strongly in practice; per the Correction Proposal, even the multiplicative and monotonicity-constrained alternatives only conditionally guarantee it |

**Corrected finding (see §13): under the final application's Claims-and-vision wording, the IR behavior is a demonstrated contradiction of the application's own directional claim, for the deployed configuration. This supersedes the original version of this report's "no patent non-compliance" framing, which was based on the superseded `Patent.pdf`'s looser "as a function of" wording.** No legal conclusion is made either way; this is a technical, evidence-based finding about one trained configuration.

---

## 9. Confidence level and unresolved uncertainties

**Confidence: high** that (a) the effect is real and reproducible from existing data, (b) it is IR-specific among the four modalities, (c) the normalization arithmetic is correctly implemented, and (d) the root mechanism is the `"normalized"` fusion mode's lack of an enforced monotonic/multiplicative coupling between `r_m` and `w_m`, combined with the fusion-scoring MLP's input being dominated by the (corrupted) latent rather than the reliability scalar.

**Confidence: moderate**, and explicitly **unresolved without further (restricted) computation**, on:
- The exact *quantitative* split between "IR's own raw score rising" vs. "IR's share rising passively because WV/VIS's raw scores fell" (H1 vs. H5). §5's arithmetic is *suggestive* that IR's own-score effect contributes more than H5, but this is an inference from aggregate, normalized `ŵ` values, not a measurement, and a conclusive decomposition requires the **pre-normalization** `w_m` (raw, before the `/Σw_j` step), which Experiment 3's runner (`_run_experiment03_magnitude_sweep.py`) saved only the normalized `w_hat` column (confirmed: `row[f"w_{k}"] = float(w_hat[t, k_i])`, not raw `w`). Obtaining raw `w` would require re-running inference and reading `out["w"]` instead of `out["w_hat"]` — which this read-only investigation's restrictions correctly forbid. **This is a genuine data gap, not a result of any restriction placed on this investigation's conclusions**, and the H1-vs-H5 split should be treated as unresolved until it is closed — it is recommended as the next experiment (§10) rather than guessed at here.
- The precise mechanistic reason the fusion MLP's learned response to noisy `z_ir` is positive rather than negative (§6 point 3) is a plausible, code-grounded hypothesis, not something provable from the saved CSV/JSON outputs alone; confirming it would require inspecting intermediate activations or running a controlled ablation, both out of scope here.
- VIS's 425 NaN rows are explained by documented pre-existing missingness behavior, not re-derived from scratch in this investigation; this explanation is consistent with everything read in code and docs but was not independently tested against the raw mask data.

---

## 10. Recommended next experiment (read-only investigation does not authorize starting it)

1. **Highest value, lowest risk**: re-run (as a *new*, separately-approved experiment — not authorized by this report) the same CRN magnitude sweep while additionally saving the **pre-normalization** `w_m` (not just `w_hat`) per frame. This directly resolves the H1-vs-H5 decomposition in §5/§9 with no new modeling work, only an additional field written to the existing per-frame logging.
2. If the IR-specific coupling is confirmed to be a training artifact rather than a fundamental property of the `"normalized"` formulation, consider (as a future, separately-approved training run) either (a) switching `fusion: normalized` → `fusion: multiplicative` for a comparison run, which the application explicitly allows and which the codebase already implements, with the caveats in the Correction Proposal §2, or (b) adding an auxiliary loss term that explicitly penalizes a positive correlation between `Δr_m` and `Δw_m` under controlled degradation, to make the reliability→fusion coupling the application's Claims-and-vision language describes more robust across all four modalities, not just WV/VIS/PMW.
3. Investigate why WV is nearly inert to Gaussian-noise degradation in both `r` and `w` — this may indicate the WV reliability/fusion sub-networks are under-sensitive to this particular corruption type, a finding adjacent to, but distinct from, the IR contradiction, and worth its own controlled check (e.g. a WV-targeted `mask_region` or `contamination` op instead of `noise`, to see whether WV responds differently to a structurally different corruption).

---

## 11. Files inspected and integrity results

**Method**: SHA-256 hash, computed via Python `hashlib` (CPU only, pure file reads), over the files below, recorded **before** this investigation's analysis began and **re-checked at the end** against the same baseline file (`_ir_rootcause_hashes_before.json`, written in this directory at the start of this task), and re-verified again during the 2026-12-02 correction pass (§13).

| File | Status |
|---|---|
| `src/rmps/model.py` | **Unchanged** (hash match) |
| `src/rmps/stages.py` | **Unchanged** (hash match) |
| `src/rmps/degradation.py` | **Unchanged** (hash match) |
| `src/rmps/pseudo_labels.py` | **Unchanged** (hash match) |
| `src/rmps/train.py` | **Unchanged** (hash match) |
| `outputs/models/rmps/nio_chrono_v1/rmps_config.yaml` | **Unchanged** (hash match) |
| `outputs/analysis/nio_chrono_v1/experiment03_magnitude_sweep/experiment03_per_frame_results.csv` | **Unchanged** (hash match) |
| `outputs/analysis/nio_chrono_v1/experiment03_magnitude_sweep/experiment03_summary.csv` | **Unchanged** (hash match) |
| `outputs/analysis/nio_chrono_v1/experiment03_magnitude_sweep/experiment03_report.md` | **Unchanged** (hash match) |
| `outputs/analysis/nio_chrono_v1/experiment03_magnitude_sweep/experiment03_run_report.json` | **Unchanged** (hash match) |
| `outputs/analysis/nio_chrono_v1/experiment03_magnitude_sweep/_run_experiment03_magnitude_sweep.py` | **Unchanged** (hash match) |

All eleven files inspected were re-verified identical to their pre-investigation hashes after every analysis step in the original 2026-12-01 task, and remain unchanged as of the 2026-12-02 correction pass. No model checkpoint (`best.pt`) was opened or loaded at any point. `src/rmps/layers.py`, `src/rmps/config.py`, `docs/PATENT_IMPLEMENTATION_PLAN.md`, `docs/TCIR_IO_PATENT_COMPATIBILITY.md`, `Patent.pdf`, and `Patent Application.docx` were also read (for Phase 1/5 and correction-pass context) but were not part of the protected-file hash baseline since they are reference/documentation rather than experiment inputs or outputs; none were modified by this investigation or its correction (only read, never written).

Additional data inspected (read-only, via pandas/CPU, no model execution): `experiment03_per_frame_results.csv` (10,416 rows, all 42 columns), aggregated and correlated as shown in §4-§5. No row was modified; all aggregates were computed in-memory and discarded, with only the printed summary numbers transcribed into this report.

---

## 12. Final response summary (original 2026-12-01 wording; see §13 for the corrected conclusion)

- **Root cause of the IR behaviour**: the deployed `"normalized"` fusion mode treats reliability as one of many learned-MLP inputs rather than a multiplicative gate, and the IR-specific fusion-scoring sub-network learned to raise its raw score in response to the noise-altered IR latent even as the separately-computed IR reliability score correctly collapsed. This is localized to IR; WV is nearly unaffected, and VIS/PMW show the expected direction.
- **No confirmed implementation bug.** Normalization is exact (Σŵ=1.0000 throughout); the code matches the configured formula exactly; the effect's IR-specificity is inconsistent with a systemic formula-level defect.
- **Does the normalized formula explain the contradiction?** Yes — it explains *why the contradiction is possible* (no enforced monotonic coupling); it does not by itself explain why IR's specific learned weights realize that possibility while WV's and VIS's/PMW's largely do not. That residual is a property of the trained weights, not of the formula.
- **Evidence**: full per-frame CSV statistics (§4), cross-modality correlation table (§4), fusion-sum verification (§4, §3), and source-level trace of every stage from encoding through fusion (§2-3), all independently reproduced from existing files without running the model.
- **Patent implications (superseded — see §13)**: the original pass concluded "none adverse," reasoning from the superseded `Patent.pdf`'s looser wording. This conclusion is corrected in §13.
- **Files inspected and integrity**: eleven protected source/config/output files hashed before and after; all unchanged (§11). `best.pt` never loaded.
- **Recommended next step**: a new, separately-approved sweep that additionally logs pre-normalization `w_m`, to finish decomposing IR's own-score effect from denominator-sharing (§5, §9, §10).

No restricted operation (model load, inference, training, GPU use, package install, or any change to production code, configuration, dataset, checkpoint, or Experiment 1/2/3 results) was performed at any point in the original investigation or this correction pass. L6/L7 were not run or approved. No other experiment was started.

---

## 13. Correction (2026-12-02) — patent-alignment conclusion revised against the final application

**What changed and why.** The original (2026-12-01) version of this report drew its patent-comparison conclusion (original §7, §8, §12) from `Patent.pdf`, which — per the task that produced this report — was read as supporting context alongside other project documents. `Patent.pdf` is the **superseded** draft. The actual controlling document is `Patent Application.docx` (the final application, in the project root), which this correction pass has now read directly (see `FINAL_PATENT_ALIGNMENT_AUDIT.md` for the full extraction).

**The wording difference that matters.** `Patent.pdf`'s corresponding clause (p.7, per the original audit) reads: "...a reliability-aware reliability-based scheme for estimating the fusion weights associated with each modality **as a function of a decrease** in reliability of the associated observation modality..." — this only requires `r_m` to be *an input* to `F`, which the "normalized" implementation satisfies regardless of direction. `Patent Application.docx`'s Claims-and-vision section instead reads: "...modality-specific fusion weights **dynamically decrease in response to a decrease** in the estimated reliability of the corresponding observation modality... **wherein** the modality-specific fusion weights **decrease in response to a decrease** in reliability of a corresponding observation modality." This is directional language, not merely compositional.

**Corrected conclusion.** Under the final application's actual claim wording:
- The measured IR behavior (`ŵ_ir` rises 85% as `r_ir` falls 78%, under the deployed `fusion: normalized` configuration — §3, §4 above) is a **demonstrated behavioral mismatch** against the final application's Claims-and-vision language, for this specific trained configuration.
- This is **not** a confirmed source-code defect: the code implements the "normalized" formula exactly as the application's Detailed Description permits, and all three fusion formulations the application names are present in code.
- This is **not** a resolved root cause in the mechanistic sense: §9's H1-vs-H5 gap remains open (no raw `w_m` was ever logged), so *why* IR's specific sub-network learned this response is a plausible, code-grounded hypothesis, not a proven mechanism.
- **No claim of legal non-compliance is made.** Whether a claim is infringed, satisfied, or should be amended is a legal determination outside this technical investigation's scope; this correction states only that a measured behavior contradicts specific claim wording in the controlling document, for one trained configuration, and that the application itself names alternative formulations (multiplicative, softmax) that were not the ones deployed. Any legal interpretation of the patent claims — including whether this technical finding has any bearing on claim scope, validity, or infringement — should be reviewed by the university's patent/IPR professionals; it is not inferred or implied by this technical document.
- The missing SST and atmospheric/wind/environmental-field modalities (named in the application's §3 modality list but absent from the current 4-channel prototype) are a separate, independently-confirmed gap — see `FINAL_PATENT_ALIGNMENT_AUDIT.md` §5 — and are unrelated to the IR fusion-weight mechanism itself, but are part of the same overall patent-alignment picture.

**What is unchanged by this correction**: all technical findings in §§1-6 and §§9-11 (the source trace, the implemented equations, the Experiment 3 statistics, the per-modality comparison, the confidence assessment, and the integrity hashes) are unaffected by which patent document is authoritative — they describe what the code and data do, independent of any claim-language interpretation, and are preserved verbatim from the original 2026-12-01 investigation.

See `FINAL_PATENT_ALIGNMENT_AUDIT.md` (this directory) for the full final-application extraction with exact quotations, and `IR_RELIABILITY_FUSION_CORRECTION_PROPOSAL.md` for mathematically-scoped (not implemented) corrective design options.
