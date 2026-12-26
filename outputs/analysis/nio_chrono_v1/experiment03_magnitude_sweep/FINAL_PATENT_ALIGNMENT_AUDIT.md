# Final Patent Application Alignment Audit

Status: read-only audit. No training, inference, GPU use, or checkpoint/config/dataset/production-code changes. No L6/L7 execution.
Date: 2026-12-02
Controlling reference: `Patent Application.docx` (the FINAL application, in the project root). `Patent.pdf`, `docs/PATENT_IMPLEMENTATION_PLAN.md`, `docs/TCIR_IO_PATENT_COMPATIBILITY.md`, and the earlier `IR_RELIABILITY_FUSION_ROOT_CAUSE_REPORT.md` are supporting references only and do not override it.

---

## 1. Note on page references

`Patent Application.docx` was read via paragraph-level text extraction (`python-docx`), which does not preserve PDF-style page numbers, and the extraction showed no page markers. Quotations below are anchored to the document's own section headings (e.g. "C. STATE OF THE ART/RESEARCH GAP/NOVELTY", "Key Formula") and reproduced verbatim, rather than to a page number this method cannot recover. Where the superseded `Patent.pdf` used a page number for related wording, that is marked "Patent.pdf p.N" so it is never implied to apply to the final application. A PDF/paginated export of the final application was not available in this session; if one exists, exact page numbers should be added by re-citing against it.

---

## 2. Final application — extracted requirements (Phase 1)

### 2.1 Title and modality scope

> "1. TITLE: RELIABILITY-AWARE MULTIMODAL SYSTEM FOR TROPICAL CYCLONE INTENSITY PREDICTION"

> "Multimodalities (MM) associated with the invention include: infrared (IR) imagery, water-vapor (WV) imagery, microwave observations, sea-surface temperature (SST), and atmospheric wind and environmental fields, and temporal information."
> (Section 3, DESCRIPTION OF THE INVENTION)

### 2.2 Claims and vision (controlling claim language for this audit)

> "The invention is intended to cover a reliability-aware multimodal forecasting architecture in which modality-specific fusion weights dynamically decrease in response to a decrease in the estimated reliability of the corresponding observation modality. The detailed technical embodiments supporting this principle include observation-quality estimation, cross-modal consistency, dynamic reliability estimation, adaptive fusion, missing-modality latent representation, temporal reliability, uncertainty estimation, controlled degradation training, spatial reliability and graph-based consistency."
>
> "wherein the modality-specific fusion weights decrease in response to a decrease in reliability of a corresponding observation modality."
> (Section C, STATE OF THE ART/RESEARCH GAP/NOVELTY — "Claims and vision")

This wording is materially more directive than the superseded `Patent.pdf`'s wording for the same clause ("...estimating the fusion weights... as a function of a decrease in reliability...", Patent.pdf p.7), which requires only that `r_m` be an input to the weighting function. The final application's "decrease in response to a decrease" states a directional/monotonic requirement.

### 2.3 Novelty statement

The novelty table (Section C) frames the invention's distinguishing feature against cited prior art (CN107230197B, CN121028254A, CN120766440A, WO2024109848A1) around "an explicit per-modality reliability mechanism" and "[d]ynamic contribution of different modalities as per reliability conditioned adaptive fusion where quality and cross-modal consistency jointly determine reliability" (paraphrased; the extracted table's cell boundaries were ambiguous in places and are not reproduced verbatim here to avoid misquoting a partially-captured cell).

### 2.4 Reliability estimation requirements

> "The reliability estimator is the combination of the reliability function and the unknown parameter z_m, q_m and d_m that is r_m = R(z_m,q_m,d_m,h_t). Reliability can be scalar [0,1], a distribution, a vector, representation as a covariance matrix, an interval, a category, or as a learned embedding. Reliability is not static... The reliability signal should be easily verifiable with the prediction."
> (Section D, DETAILED DESCRIPTION — "Dynamic Reliability Estimation")

### 2.5 Fusion equations and alternative formulations

Key Formula section:
```
z_m = E_m(x_m)
r_m = R(z_m, q_m, d_m, h_t)
w_m = F(z_m, r_m, d_m, h_t)
z_F = Σ w_m z_m
```

Detailed description ("Reliability-Conditioned Adaptive Fusion"):
> "The fusion mechanism generates a modality specific contribution, w_m = F(z_m,r_m,d_m,h_t), which is then normalized (w~_m = w_m / Σ_j w_j) and z_F is built using z_F = Σ_m w~_m z_m. A multiplicative formulation z_F = Σ_m r_m w_m z_m or a softmax formulation w_m = softmax(f(z_m,r_m,c_m,h_t)) may also be used. In the mechanism, it is important to note that the estimated weight of observational information is not fixed across different conditions, but instead varies with the different conditions."

Three formulations are explicitly sanctioned: normalized (`w~_m = w_m/Σw_j`), multiplicative (`z_F = Σ r_m w_m z_m`, using the **raw** `w_m`, not `w~_m`), and softmax.

### 2.6 Normalization equation

`w~_m = w_m / Σ_j w_j` — the only normalization equation given. It is stated specifically for the "normalized" formulation and not stated as applying to the multiplicative or softmax variants (the multiplicative formula uses raw `w_m` directly, per its own notation).

### 2.7 Explicit relationship between reliability and fusion contribution

Two statements bear directly on this and are in tension:
1. §2.2 (Claims and vision) — a directional claim: weight decreases when reliability decreases.
2. §2.5 (Detailed description) — a compositional claim: `w_m` is *a function of* `r_m` among other arguments, with no stated functional form or monotonicity constraint on `F` itself.

This audit treats §2.2 as the controlling claim language (it appears under the application's own "Claims and vision" heading) and §2.5 as the implementing detail that leaves the *means* of achieving §2.2 open to the three named formulations.

---

## 3. Actual implementation, traced from source (Phase 2)

| Stage | Patent symbol | File:line | Equation as coded |
|---|---|---|---|
| Modality encoding | `z_m = E_m(x_m)` | `model.py:88` | Per-modality CNN encoder (`config.py`: `encoder: small_cnn`) |
| Quality | `q_m = Q_m(x_m,a_m)` | `model.py:89` | Learned quality features from coverage/availability (no age; `use_age: false`) |
| Consistency | `c_ij=C(z_i,z_j)`, `d_i=Σα_ij d_ij` | `model.py:90`; `stages.py:129` (similarity); `stages.py:132-135` (`aggregate`) | Cosine similarity; disagreement `d=1-c`; learned-softmax `α_ij` |
| Reliability | `r_m=R(z_m,q_m,d_m,h_t)` | `model.py:91`; `stages.py:158-181` | `r_m = sigmoid(MLP([z_m,q_m,d_m,has_partner,h_prev]))`, scalar in [0,1] |
| Fusion score | `w_m=F(z_m,r_m,d_m,h_t)` | `model.py:108`; `stages.py:200-205` | `s_m=f_m(concat[z_m,r_m,d_m,h])`; `w_m=softplus(s_m)*usable_m` (`stages.py:217`) |
| Normalization | `w~_m=w_m/Σ_j w_j` | `stages.py:218` | `w_hat = w / w.sum(-1).clamp_min(EPS)` |
| Fused output | normalized `z_F=Σw~_m z_m`, or multiplicative `Σr_m w_m z_m` | `stages.py:219-220` | `coef = w_hat if mode=="normalized" else r*w`; `z_F=Σ coef_m z_m` |
| Missing-modality reconstruction | `ẑ_m=G_m({z_j:j≠m},h_t,q)` | `config.py` (`reconstruction: true`); separate `rec` head (`stages.py:169,180-181`) | Implemented, `reconstruction_min_observed: 1` |
| Temporal | `h_t=T(z_F,t,h_{t-1})` | `model.py:110` | GRU |

**Deployed configuration**: `rmps_config.yaml` sets `fusion: normalized` (line 34, per the prior hash-verified source audit; this file's SHA-256 has been unchanged throughout — §6 below). The multiplicative and softmax modes exist in code (`stages.py:197-219`) but are not the trained/active mode for checkpoint `nio_chrono_v1/best.pt`.

**Critical distinction — raw `w_m` vs. normalized `w~_m`**: `w_hat` (normalized) is computed unconditionally at `stages.py:218` regardless of mode; only the *raw* `w` (not `w_hat`) is used for `coef` in multiplicative mode (`stages.py:219`: `coef = r * w`). This matches the final application's own notation exactly — its multiplicative formula (§2.5) uses `w_m`, not `w~_m`. These are not the same quantity: `w_m` is unbounded above with no summation constraint; `w~_m`/`ŵ_m` satisfies `Σ_m ŵ_m = 1` exactly (confirmed below).

---

## 4. Experiment 3 evidence audit (Phase 3)

Source: `experiment03_per_frame_results.csv` (10,416 rows x 42 columns: `row, modality, level_idx, sev, tier, pred_kt, sev_applied, r_{ir,wv,vis,pmw}, w_{ir,wv,vis,pmw}, altered_{ir,wv,vis,pmw}, storm_id, time, vmax_kt, r_*_clean, w_*_clean, pred_kt_clean, r_change_*, w_change_*, abs_err_degraded, abs_err_clean, delta_abs_err`). The `w_*` columns are confirmed (`experiment03_config.json`'s `fusion_weight_field` entry; `train.py` `predict()`) to hold **`w_hat`** (normalized) — **no raw, pre-normalization `w_m` was ever logged.**

IR sweep, mean over 434 altered frames per severity level:

| sev | mean `r_ir` | mean `ŵ_ir` | mean `ŵ_wv` | mean `ŵ_vis` | mean `ŵ_pmw` | Σŵ |
|---|---|---|---|---|---|---|
| 0.2 | 0.9440 | 0.0635 | 0.4008 | 0.0950 | 0.4406 | 1.0000 |
| 0.4 | 0.4441 | 0.0981 | 0.3867 | 0.0867 | 0.4286 | 1.0000 |
| 0.6 | 0.2448 | 0.1115 | 0.3780 | 0.0824 | 0.4280 | 1.0000 |
| 0.8 | 0.2195 | 0.1158 | 0.3732 | 0.0801 | 0.4309 | 1.0000 |
| 1.0 | 0.2104 | 0.1176 | 0.3703 | 0.0787 | 0.4333 | 1.0000 |

`r_ir` falls 78% (0.944→0.210); `ŵ_ir` rises 85% (0.0635→0.1176); `Σŵ=1.0000` exactly at every level. Pooled Spearman `r→ŵ` (n=2170, altered frames): IR **-0.586** (opposing direction), WV +0.082 (~flat), VIS +0.675 (expected direction), PMW +0.121 pooled (but per-level means show `r_pmw` and `ŵ_pmw` declining together: 0.3912→0.1077 and 0.3883→0.2932 respectively, matching the expected pattern).

**On mechanism (H1: IR's own raw score rising, vs. H5: passive share gained from the shrinking shared denominator as WV/VIS's raw scores fall)**: this **cannot be established from the saved CSV**, which logs only `ŵ` — never raw `w`. Prior aggregate reasoning (IR's own absolute share-change, +0.0541, exceeds WV's and VIS's individual declines, -0.0305 and -0.0163) is suggestive that H1 dominates, but it is an inference from aggregates, not a direct measurement. **No raw fusion score exists in any saved artifact for this checkpoint; none is fabricated here.**

---

## 5. Patent-to-code compliance matrix (Phase 4)

| Patent requirement | Exact application reference | Actual implementation | Evidence | Status | Gap |
|---|---|---|---|---|---|
| IR modality | "infrared (IR) imagery" (§3) | `modalities.py` `PRESENT_KEYS[0]="ir"`; 1 of 4 channels in `Cyclone_Images.h5` | `modalities.py:30-40` | Implemented | None |
| WV modality | "water-vapor (WV) imagery" (§3) | `PRESENT_KEYS[1]="wv"` | `modalities.py:30-40` | Implemented | None |
| Microwave modality | "microwave observations" (§3) | `PRESENT_KEYS[3]="pmw"` (passive-microwave / rain-rate-derived channel) | `modalities.py:30-40`; application §G: 4th prototype channel described as "microwave (MW)" | Implemented, as a rain-rate-derived PMW proxy, not necessarily a raw microwave radiance channel | The exact microwave product/retrieval behind PMW is not separately documented against the application's generic wording |
| VIS-derived channel | Not named as one of §3's six listed modality categories | `PRESENT_KEYS[2]="vis"`, tagged `mapping_status="unresolved"` in code | `modalities.py:30-40` | Present in code, unmapped to a named §3 category | The application's own §G text calls the 4th prototype channel "a satellite/environmental observation channel" without naming VIS; the ambiguity about what this channel represents exists in the application's own self-description, not only in the code |
| SST | "sea-surface temperature (SST)" (§3) | **Not present** — no SST channel in `dataset.py`, `modalities.py`, or `Cyclone_Images.h5` (4-channel axis) | `dataset.py:152` (`__getitem__` schema has no SST key); application §G itself: "four channels: infrared (IR), water-vapor (WV), microwave (MW), and a satellite/environmental observation channel" (no SST named) | **Missing from current prototype** | The application's own text (§G, §Existing Data) already discloses the prototype/derived nature of current data and that full operational coverage needs further data — a documented, application-acknowledged limitation, not a silent omission |
| Atmospheric wind / environmental fields | "atmospheric wind and environmental fields" (§3) | **Not present** as a distinct channel | Same as above | **Missing from current prototype** | Same as above |
| Temporal information | "temporal information" (§3) | `h_t` GRU state (`model.py:110`); per-modality age term optional (`temporal_dt_input`, `use_age`) | `config.py`: `temporal: gru`; `use_age: False`, tagged `data_limitation`, "the NIO dataset refuses use_age=True" | Partially implemented: sequence/recurrent temporal context yes; per-modality observation-age weighting no | Age-based reliability (`q_age,m = exp(-λ_m a_m)`) is disabled for this dataset by explicit, documented design choice, not a code defect |
| Observation quality estimation | `q_m=Q_m(x_m,a_m)` | `model.py:89` | — | Implemented | Age component disabled (see above) |
| Cross-modal consistency | `c_ij=C(z_i,z_j)`, `d_i=Σα_ij d_ij` | `model.py:90`; `stages.py:129-135` | — | Implemented | None |
| Dynamic reliability estimation | `r_m=R(z_m,q_m,d_m,h_t)` | `model.py:91`; `stages.py:158-181` | — | Implemented | None |
| Reliability-conditioned adaptive fusion — structural | `w_m=F(z_m,r_m,d_m,h_t)`; normalized/multiplicative/softmax forms | `model.py:108`; `stages.py:184-221`, all three modes coded | `stages.py:197` (validation); `:202-205` (scoring); `:210-219` (branches) | Implemented, all three forms present | Only "normalized" is the trained/deployed mode for `nio_chrono_v1` |
| Reliability-conditioned adaptive fusion — directional behavior | "fusion weights... decrease in response to a decrease... in reliability" (Claims and vision, §2.2) | For IR, under the deployed "normalized" mode: `ŵ_ir` **increases** 85% as `r_ir` **decreases** 78% | `experiment03_per_frame_results.csv`, §4 above | **Contradicted for IR under the deployed configuration**, measured directly | Central finding of this audit. WV (flat), VIS (+0.675, expected direction), PMW (both decline together) do not show this; it is IR-specific, not systemic |
| Normalization | `w~_m=w_m/Σ_j w_j` | `stages.py:218` | `Σŵ=1.0000` confirmed at every severity level, every modality sweep | Implemented exactly | None |
| Missing-modality latent reconstruction | `ẑ_m=G_m(...)`, `r*_m` | `reconstruction: true`; separate `rec` head (`stages.py:169,180-181`) | — | Implemented | `L_latent` loss term present in `config.py`; not independently re-audited for numerical correctness here |
| Spatial / graph-based reliability | `Z_F(x,y)=Σ_m R_m(x,y)Z_m(x,y)`; graph-based embodiment (framed as "may"/optional, not "wherein... comprises") | **Not found** in `model.py`/`stages.py` — reliability is modality-scalar, not per-pixel or graph-structured | — | Not implemented | Named optional embodiment, not core claim language; its absence is a capability gap relative to the full disclosure, not itself a claim violation |

---

## 6. Integrity

SHA-256 hashes for the protected file set established in the prior investigation (`_ir_rootcause_hashes_before.json`), re-verified during this audit:

| File | Status |
|---|---|
| `src/rmps/model.py` | Unchanged |
| `src/rmps/stages.py` | Unchanged |
| `src/rmps/degradation.py` | Unchanged |
| `src/rmps/pseudo_labels.py` | Unchanged |
| `src/rmps/train.py` | Unchanged |
| `outputs/models/rmps/nio_chrono_v1/rmps_config.yaml` | Unchanged |
| `outputs/analysis/nio_chrono_v1/experiment03_magnitude_sweep/experiment03_per_frame_results.csv` | Unchanged |
| `outputs/analysis/nio_chrono_v1/experiment03_magnitude_sweep/experiment03_summary.csv` | Unchanged |
| `outputs/analysis/nio_chrono_v1/experiment03_magnitude_sweep/experiment03_report.md` | Unchanged |
| `outputs/analysis/nio_chrono_v1/experiment03_magnitude_sweep/experiment03_run_report.json` | Unchanged |
| `outputs/analysis/nio_chrono_v1/experiment03_magnitude_sweep/_run_experiment03_magnitude_sweep.py` | Unchanged |

No training, inference, GPU use, checkpoint load, or change to production code/config/dataset occurred during this audit. Only new Markdown deliverables and a backup copy of the pre-existing root-cause report were written.

---

## 7. Summary

1. The final application's claim language ("fusion weights decrease in response to a decrease in reliability") is directional and is the controlling requirement for this audit.
2. The implementation is structurally faithful to every equation the application gives: encoding, quality, consistency, reliability, fusion (all three sanctioned forms), normalization, missing-modality reconstruction, and temporal context are all present in code.
3. Under the specific configuration actually deployed (`fusion: normalized`), the directional requirement is contradicted for IR, confirmed by direct measurement from Experiment 3 data; it is not contradicted for WV, VIS, or PMW.
4. SST and atmospheric/environmental-field modalities named in the application are absent from the current prototype; the application's own text already discloses this as a data/prototype limitation.
5. No raw (pre-normalization) fusion score was ever saved by any experiment; the H1-vs-H5 mechanism split remains an inference, not a demonstrated fact, and no such score is fabricated in this audit.
6. No claim of legal non-compliance is made. This is a factual, technical alignment finding about one trained configuration of a system whose own patent application names three alternative fusion formulations, only one of which is currently deployed. Legal interpretation of the patent claims — including any determination of infringement, compliance, or necessary claim amendments — should be made by the university's patent/IPR professionals; no such determination is made or implied here.
