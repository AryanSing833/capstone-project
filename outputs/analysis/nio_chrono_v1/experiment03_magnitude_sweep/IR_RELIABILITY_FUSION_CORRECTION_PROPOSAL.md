# IR Reliability-Fusion Correction Proposal

Status: design proposal only. No implementation performed or recommended for immediate adoption. No training, inference, GPU use, or code/config/checkpoint changes.
Date: 2026-12-02
Purpose: evaluate, without implementing, mathematically defensible ways to ensure a decrease in a modality's estimated reliability cannot increase that modality's fusion contribution, consistent with the final `Patent Application.docx`'s claim language (see `FINAL_PATENT_ALIGNMENT_AUDIT.md` §2.2, §5).

---

## 0. Terms used precisely

- **Raw learned score** `s_m = f_m(z_m, r_m, d_m, h_{t-1})`: pre-activation output of the modality-specific MLP (`stages.py:204`).
- **Raw weight** `w_m = softplus(s_m)·usable_m` (`stages.py:217`): positive, unbounded above, no summation constraint.
- **Normalized weight** `ŵ_m = w_m / Σ_j w_j` (`stages.py:218`): `Σ_m ŵ_m = 1` always.
- **Effective modality coefficient** `coef_m`: whatever quantity actually multiplies `z_m` in `z_F = Σ_m coef_m z_m`. For "normalized": `coef_m = ŵ_m`. For "multiplicative" (as coded, `stages.py:219`): `coef_m = r_m·w_m` — the **raw** `w_m`, not `ŵ_m`.
- **Final contribution**: `coef_m · z_m`, the term actually contributed to `z_F`.

These are four distinct quantities. Experiment 3 saved only `ŵ_m` for all sweeps; `s_m`, raw `w_m`, and `coef_m` under multiplicative mode were never logged for the deployed checkpoint (which was trained under "normalized" only). No value for these is invented anywhere below — every raw-`w_m`-dependent statement is stated algebraically/conditionally, not as a re-run measurement.

---

## 1. Option A — existing normalized fusion (baseline, as deployed)

`coef_m = ŵ_m = softplus(s_m) / Σ_j softplus(s_j)`.

- **Mathematical guarantee on `r_m → coef_m`**: none. `r_m` enters `s_m` as 1 of 130 MLP input dimensions (`stages.py:200`: `latent+2+h_dim = 64+2+64`); nothing forces `∂coef_m/∂r_m ≥ 0`. This is exactly the measured IR failure mode: `r_ir` falls 78%, `ŵ_ir` rises 85% (see audit §4).
- **Effect on normalized weights**: `Σŵ_m=1` always, so by construction one modality's share can only rise at others' expense — all four modalities are coupled through a single shared denominator.
- **Behavior under multiple simultaneous degradations**: if two modalities both receive corrupted latents that each push their own `s_m` upward (as apparently happens for IR), both could gain normalized share simultaneously at the undegraded modalities' expense; the shared denominator cannot distinguish "legitimately more informative" from "corrupted but scored higher by the learned function."
- **Missing modalities**: `usable_m` gates `w_m` to 0 when unavailable/unreconstructed (`stages.py:217`), correctly removing it from the sum; unaffected by any option below.
- **Training implications**: none — already the deployed, trained behavior.
- **Compatibility with final application**: implements the application's "normalized" formula (§2.5/§2.6 of the audit) exactly, but does **not** satisfy the application's Claims-and-vision directional requirement (§2.2) for IR under the trained checkpoint.

---

## 2. Option B — multiplicative reliability fusion (already coded, `stages.py:219`, `coef = r*w` raw)

`coef_m = r_m · w_m = r_m · softplus(s_m)`, **not normalized** — `Σ_m coef_m` is unconstrained, and `z_F = Σ_m r_m·w_m·z_m` is exactly the application's own multiplicative formula (§2.5 of the audit), using the application's own `w_m` notation (raw, not `w~_m`).

- **Mathematical guarantee, demonstrated**: as `r_m → 0`, `coef_m = r_m·w_m → 0` for any **finite** `w_m`, independent of what the other modalities or the learned score do — there is no shared denominator, so this per-modality limit holds unconditionally, except in the pathological case where `w_m` itself diverges to infinity at least as fast as `r_m→0` (not something a bounded-input MLP's `softplus` output would do under normal severities, though not mathematically excluded under the explicitly-flagged L6/L7 extrapolation tier, where inputs are driven outside the trained range). **This is the one unconditional guarantee demonstrable from the formula alone in this proposal.**
- **What is NOT guaranteed, and must not be claimed**: for a *partial* decrease in `r_m` (not to 0), whether `coef_m` decreases depends on whether raw `w_m` increases enough to offset the smaller multiplier. Algebraically, `coef_m` decreases iff `w_m^{new}/w_m^{old} < r_m^{old}/r_m^{new}`. The measured IR data gives `r_ir^{old}/r_ir^{new} ≈ 0.944/0.210 ≈ 4.49`; the *normalized* `ŵ_ir` rose by a factor of ~1.85 despite also being suppressed by a growing shared denominator, which implies the unobserved raw `w_ir` likely rose by **at least** ~1.85x and plausibly more. Whether that raw rise exceeds ~4.49x — the threshold at which Option B's product would still increase rather than decrease — **is unknown, because no raw `w_ir` value exists in any saved artifact.** This proposal explicitly does not claim Option B would have corrected the measured IR case; that would require either the unobserved raw trajectory or a new, approved training run under `fusion: multiplicative` plus a new, approved experiment that logs raw `w_m`.
- **Effect on multiple simultaneous degradations**: no shared denominator means modality coefficients are fully decoupled — one modality's corrupted-and-upweighted raw score cannot "steal" normalized share from another, since there is no normalization. This removes the audit's H5-style cross-modality coupling entirely, at the cost of losing `Σcoef_m=1`, meaning `z_F`'s overall scale is no longer controlled and may need re-calibration (e.g. an added rescaling layer) if adopted.
- **Missing modalities**: same `usable_m` gating as Option A, applied to raw `w_m` before multiplication; unaffected.
- **Training implications**: this is a different computational graph at the fusion step for the same `f_m`. Adopting it without retraining would repurpose, untested, a `w_m` that was learned purely as an input to `ŵ_m` under "normalized" training (where only the normalized value ever reached the loss) into a raw multiplicative role it was never optimized for. A fair evaluation of Option B requires a fresh training run with `fusion: multiplicative` (already a valid existing config value in `config.py`'s enum) from the start, not a post-hoc mode switch on `nio_chrono_v1`'s checkpoint.
- **Compatibility with final application**: this is the application's own named alternative formulation, in the application's own notation. Structurally fully compatible. Whether it empirically satisfies the Claims-and-vision directional language for IR specifically is **unresolved** and requires a new, approved training run and a new, approved experiment that logs raw `w_m` to verify — not assumed here.

---

## 3. Option C — explicit monotonicity-constrained fusion (new design, not currently implemented)

Candidate construction: compute the same raw product as Option B, `w_m = r_m · softplus(s_m)`, but then **normalize**: `coef_m = ŵ_m = w_m / Σ_j w_j = (r_m·softplus(s_m)) / Σ_j (r_j·softplus(s_j))`.

- **Mathematical guarantee, demonstrated with an explicit, stated condition**: holding every other modality's `(r_j, s_j)` for `j≠m` fixed (so `C = Σ_{j≠m} r_j·softplus(s_j) ≥ 0` is constant), `ŵ_m = (r_m·softplus(s_m)) / (r_m·softplus(s_m) + C)` is **strictly increasing** in the product `r_m·softplus(s_m)` for fixed `C>0` (a standard property of `x/(x+C)`). Therefore: *if* a decrease in `r_m` is not fully offset by a compensating increase in `softplus(s_m)` large enough to increase the product, *and if* the other modalities' terms are unchanged, `ŵ_m` strictly decreases. **This is a conditional guarantee, not an unconditional one** — it depends on (a) the other modalities' terms staying fixed, which is not generally true since `h_{t-1}` is shared and every `s_j` depends on it, and (b) the *product* `r_m·softplus(s_m)`, not `r_m` alone, moving in the stated direction. **This proposal does not claim Option C unconditionally guarantees a decrease in the normalized weight** — only that it guarantees a decrease in the raw, pre-normalization product whenever `r_m` decreases without a proportionally larger increase in `softplus(s_m)`, and that this raw-product relationship is strictly stronger than Option A's (where `r_m` is merely one of many MLP inputs and can be "absorbed" into the network's internal weights with no guaranteed external effect, whereas in Option C `r_m` is an explicit multiplicative factor applied *after* `s_m` is computed, so its effect cannot be internally cancelled by the MLP).
- **Effect on multiple simultaneous degradations**: reintroduces the same shared-denominator coupling as Option A (H5-style effects possible) — the direct cost of restoring `Σcoef_m=1`.
- **Missing modalities**: same gating pattern applies as the other options.
- **Training implications**: this changes the fusion computation graph (an explicit multiplicative gate inserted between the MLP's output and the normalization step), so — like Option B — a fair evaluation requires training from scratch with this architecture, not substituting into weights trained under Option A's graph. The MLP `f_m` would need to learn `s_m` already knowing its output will be gated by `r_m` afterward, which changes what `f_m` is incentivized to represent: no longer "overall contribution," but "contribution given full reliability."
- **Compatibility with final application**: this is **not** one of the three formulations the application names verbatim (normalized / multiplicative-on-raw-`w_m`-unnormalized / softmax); it is a hybrid that the application's permissive framing ("may also be used", §2.5 of audit) neither explicitly lists nor excludes, since the application presents its alternatives as illustrative, not exhaustive. It is offered here as a candidate that preserves the `Σcoef_m=1` property Option A has while adding a partial (conditional, not absolute) structural bias toward the Claims-and-vision directional language — at the cost of being an unverified, untrained design.

---

## 4. Comparison summary

No option below is implemented or recommended for immediate adoption; this is a side-by-side of properties only.

| | A: Normalized (deployed) | B: Multiplicative (coded, untrained for this purpose) | C: Monotonicity-constrained (new, not coded) |
|---|---|---|---|
| `r_m → 0` guarantee | None | Guaranteed `coef_m → 0`, per-modality, unconditional | Guaranteed for the raw product; normalized `ŵ_m → 0` only if other modalities' terms held fixed |
| Partial `r_m` decrease | No relationship | Not guaranteed — depends on raw `w_m` trajectory, which is **unmeasured** for this checkpoint | Conditionally guaranteed on the raw product; the normalized version is conditional on the other modalities' stability |
| `Σ coef_m = 1`? | Yes | No | Yes |
| Cross-modality coupling (H5-style) | Yes | No | Yes |
| Needs retraining to evaluate honestly | No — already deployed | Yes | Yes |
| Named verbatim in final application | Yes (primary formulation) | Yes (explicit named alternative) | No (hybrid; not excluded by the application's "may also be used" framing) |

---

## 5. What this proposal does not do

- Does not implement any option.
- Does not claim Option B or Option C would have resolved the measured IR anomaly — that determination requires the unmeasured raw `w_ir` trajectory and/or a new, separately-approved training run, neither performed here.
- Does not invent any raw fusion score value. Every raw-`w_m`-dependent claim above is stated as an algebraic condition, not a fabricated number.
- Does not claim multiplicative fusion guarantees a decrease in the *normalized* fusion weight — §2 above shows this explicitly does not hold in general, only for the raw, unnormalized contribution in the limit `r_m → 0`.
