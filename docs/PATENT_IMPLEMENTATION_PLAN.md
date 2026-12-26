# Patent implementation plan: Reliability-Aware Multimodal System for TC Intensity Prediction

Date: 2026-11-27. Status: **plan only. No model code written, nothing trained.** Source: `C:\Users\aryan\Downloads\Patent.pdf` (20 pages), text extracted with pypdf, read in full. Page references are to that file.

This plan does not change the architecture. Where the patent leaves something open, the plan says so (**not specified**) and lists it as a choice for you. It does not invent a value.

## 1. What the patent specifies

### 1.1 Input structure
- A prediction-time observation set {x_1, …, x_M}, optionally with ages: {x_(m, t−Δm)} (p8).
- Modalities (p4): IR imagery, WV imagery, microwave observations, SST, atmospheric wind and environmental fields, temporal information.
- Prototype (p15): a 4-channel HDF5, 128 × 128 × 4 float32. The four channels are named "IR, WV, MW and a satellite/environmental observation channel". **Each channel is one modality and is encoded separately** ("The modalities are independently and in parallel encoded").
- Metadata a_m for quality: age, coverage, geometry, contamination, signal quality, sensor flags, acquisition status (p9). Missingness can occur at modality, channel, spatial-region and temporal-gap level (p9).

### 1.2 Processing stages and formulas (p8–p12, key formulas p15–16)

| # | Stage | Formula (as written) | Patent constraint on the implementation |
|---|---|---|---|
| 1 | Modality-specific encoding | z_m = E_m(x_m) | One encoder per modality. CNN / ResNet / ViT / Swin for images, MLP etc. for scalars. "Family-independent", so **the network type is not specified**. |
| 2 | Observation quality | q_m = Q_m(x_m, a_m). Optional q_age,m = exp(−λ_m a_m), a_m = t_pred − t_obs | Learned or designed. λ_m **not specified**. |
| 3 | Cross-modal consistency | c_ij = C(z_i, z_j); d_ij = 1 − c_ij; d_i = Σ_{j≠i} α_ij d_ij | C may be cosine, distance, learned, cross-attention, …. α_ij **not specified**. |
| 3b | Physical consistency | optional (p9) | Needs SST, shear etc., which are **not in the data**. |
| 4 | Dynamic reliability | r_m = R(z_m, q_m, d_m, h_t) | Output may be a scalar in [0, 1], a distribution, a vector or other forms. The form is **not specified**. |
| 5 | Reliability-conditioned fusion | w_m = F(z_m, r_m, d_m, h_t); ŵ_m = w_m / Σ_j w_j; z_F = Σ_m ŵ_m z_m | Alternatives allowed: z_F = Σ r_m w_m z_m, or w_m = softmax(f(z_m, r_m, c_m, h_t)) (p11). |
| 6 | Missing-modality latent reconstruction (optional) | ẑ_m = G_m({z_j : j≠m}, h_t, q), with its own reliability r*_m. L_latent = ‖z_m − ẑ_m‖² when paired data exist | Explicitly **not zeros** (p5, p11). There is no raw-image reconstruction (p4, p14). |
| 7 | Temporal state | h_t = T(z_F,t, h_(t−1)) | T may be a Transformer, ConvLSTM, RNN, TCN, state-space model, …. **Not specified**. |
| 7b | Temporal reliability (optional) | consistency of z_(m,t) with z_(m,t−1), h_(t−1) | Form **not specified**. |
| 8 | Prediction and uncertainty | the temporal model outputs the forecast | "No one single closed-form equation for the final forecast" (p16). |
| 9 | Spatial / graph reliability (optional embodiments) | Z_F(x,y) = Σ_m R_m(x,y)·Z_m(x,y); a GNN over modality nodes | Optional. |

### 1.3 Outputs (p4, p6)
- Intensity (past and future).
- Intensity change.
- RI risk.
- Track.
- Prediction-error and uncertainty diagnostics.
- A per-modality reliability signal that is "easily verifiable with the prediction" (p10, p13).

### 1.4 Loss and training (p12, p15)
- L = λ1·L_intensity + λ2·L_RI + λ3·L_latent + λ4·L_consistency + λ5·L_reliability + λ6·L_uncertainty. "Details of the loss terms will vary according to the labels". The λ values and the forms of the individual terms are **not specified**.
- **Controlled degradation training** (p12, p15). Remove a modality, mask it, add noise or contamination, degrade it spatially, shift its timing, or reduce the number of observations. Degrade **one modality at a time** in the prototype experiments.
- **Pseudo-labels for reliability** when none exist: a degraded observation gets lower reliability if prediction error or cross-modal disagreement rises (p12). The exact rule is **not specified**.
- **Not specified anywhere:** optimiser, learning rate, batch size, epochs, sequence length, forecast horizons, RI threshold, uncertainty form (Gaussian NLL, quantiles, …), latent dimension.

## 2. Mapping to the prepared data

| Patent element | Implementable now from the data? | Source |
|---|---|---|
| x_m for IR, WV | Yes | `nio_tcir_128.h5` ch 0, 1 |
| x_m "MW" | Yes, as the PMW rain-rate product (decision, see report §1) | ch 3 |
| x_m 4th channel | Yes, as VIS (decision). It is unavailable or constant in 30% of NIO frames | ch 2 |
| SST, environmental fields, physical consistency | **No.** Absent | none |
| a_m age | **No.** There is one time per frame. It can be set to 0 for every modality and documented as such, or left out of Q | `time` |
| Coverage, acquisition status in q_m | Yes | `valid_fraction_201`, `channel_status`, `valid_mask` |
| Geometry, contamination, sensor flags | **No.** Absent. Contamination can only be learned from x_m itself, as p9 allows ("quality features can be extracted directly from the observation") | none |
| Temporal context h_t | Yes. 3-hourly frames per storm, ordered by `time` within `storm_id` | labels CSV |
| Intensity target | Yes: `vmax_kt` (and `mslp_hpa`) | TCIR `info` |
| Intensity change / RI | Yes: `dv24_kt`, `ri_24h_ge30kt` (threshold is a decision) | derived |
| Track | Yes: future `lon`/`lat` from the same storm | derived on load |
| Reliability labels | None exist. The patent's own answer is controlled degradation plus pseudo-labels | — |
| Missing-modality reconstruction training pairs | Yes: frames with all 4 channels ok (1383 train) | `channel_status` |

## 3. Implementation order (immediately implementable, no architecture change)

Each step is a new module plus tests. Nothing is overwritten.

1. **Dataset / loader** (`src/models/rmps_data.py`).
   - Read `nio_tcir_128.h5` and the split CSV.
   - Build per-storm sequences of length L (a choice).
   - Normalise each channel with the train-split mean and std from the report.
   - Pass `valid_mask` and `channel_status` alongside x. A status-2 channel is passed as a **missing flag**, never as zeros-as-data.
   - Status-3 VIS is handled per your decision.
2. **E_m.** Four independent small CNN encoders, one per channel (p15: independent, parallel). The family is a choice. A small CNN or ResNet is the lowest-risk option.
3. **Q_m.** A small MLP on [coverage, availability, learned features of x_m]. The age term is omitted or set to 0, and documented.
4. **C, d_m.** Cosine similarity between projected z_i and z_j, with d_ij = 1 − c_ij and learnable α_ij. This is the simplest form the patent lists.
5. **R and F.** MLPs producing scalar r_m ∈ [0, 1] (sigmoid) and w_m, normalised to ŵ_m. z_F = Σ ŵ_m z_m (formula 6). The softmax and multiplicative variants are left as ablation switches.
6. **G_m.** An MLP from {z_j}_{j≠m} and h_(t−1) to ẑ_m, used when modality m is missing, with r*_m. L_latent on frames with all channels ok.
7. **T.** A GRU or a small Transformer over z_F along the storm sequence. The family is a choice.
8. **Heads.** Vmax at t and t+h; Δv24; RI logit; Δlon/Δlat; uncertainty, for example Gaussian NLL (the form is a choice).
9. **Training** (after your approval only).
   - The combined loss L with λ1…λ6 (choices).
   - Controlled degradation of one modality at a time.
   - Pseudo-labels for reliability per p12.
   - Early stopping on validation only. Test is held out until the end.
10. **Evaluation and stress test** (p14).
    - MAE / RMSE of Vmax, overall and for AS and BB separately.
    - RI Brier score / F1 (with the 2-storm caveat).
    - Track error.
    - Reliability vs. injected degradation, which tests whether r_m drops when modality m is degraded.
    - Fusion weights per modality.

Existing code: `src/models/train_models.py` is a scikit-learn baseline on IMD track features. It is **not** an implementation of the patent. It stays unchanged and can serve as a non-image baseline.

## 4. Compatibility limitations (must be stated with any result)

1. Only **4 of the 6** patent modality types are present, and two are only approximations: ch 3 is a rain-rate product, ch 2 is VIS. SST and environmental fields are absent, so the physical-consistency embodiment cannot be tested.
2. Observation **age**, **viewing geometry**, **contamination** and **sensor flags** are not in the data. Q_m can use only coverage, availability and learned image features.
3. Intensity labels are best-track values (TCIR `info`, which agrees with IBTrACS within 5 kt). They are not independent observations.
4. The NIO data covers 75 storms, with a test set of 10 storms and only 2 RI storms. Statistical power for RI, and for the Arabian Sea alone, is low.
5. The local ATLN/EPAC/WPAC set (10,538 samples, 0–255 per-frame min-max) is **not NIO**. Its units differ from the NIO file:
   - **Recommended for pre-training:** re-derive it from the ATLN archive with `prepare_nio_tcir`'s rule, keeping physical units. That is a new derived file and needs your approval.
   - Using it as stored would require the same per-frame min-max on the NIO data, which loses absolute brightness temperature.
6. The patent text (p15, p17) says the HDF5 has no labels or times. That is superseded for the prepared data, but the patent document itself was not edited.

## 5. Choices needed from you before any training
1. The modality naming for ch 2 and ch 3.
2. VIS status-3 handling.
3. The RI threshold.
4. Encoder and temporal model families; the reliability form (scalar is suggested).
5. Sequence length and forecast horizons.
6. The λ1…λ6 weights and the uncertainty form.
7. Whether to use the ATLN/EPAC/WPAC data for pre-training, and if so in which form (see §4.5).
8. Approval to start writing model code (steps 1–8). Training (step 9) needs separate approval.

## 6. Addendum 2026-11-30: `nio_chrono_v1` trained, read-only post-training validation complete

Status: a model matching this plan's architecture (steps 1–8, `small_cnn` encoder, cosine consistency, scalar-sigmoid reliability, GRU temporal model) has been trained to completion on the chronological NIO split (`nio_chrono_v1`, `best_epoch=17`, early-stopped at `epochs_run=29`) and a separate, strictly read-only scientific validation pass has been completed against its stored `best.pt`-selected predictions. Full detail is in `docs/NIO_EXPERIMENT_RESULTS.md` and `outputs/analysis/nio_chrono_v1/validation_report.md`; this addendum records only what changes in the plan above as a result — the plan text in §1–5 is otherwise unchanged from 2026-11-27.

**Choices resolved in the actual run** (answering §5 above):
1. Modality naming: ch 2 kept as VIS, ch 3 kept as PMW (rain-rate product), per the data-prep report's recommendation — **not** renamed to "microwave" or "environmental" in code.
2. VIS status-3 (constant/night-time) handled as unavailable, per the data-prep report's recommendation.
3. RI threshold: 30 kt / 24h, as proposed.
4. Encoder: `small_cnn` (widths 16/32/64/64). Temporal: GRU. Reliability form: scalar sigmoid, as suggested, with a separate `r*_m` reconstruction-confidence head.
5. Sequence length 8 frames, stride 1, forecast horizon 24h only (single horizon, not multiple).
6. λ1…λ6 all set to 1.0 (no term up- or down-weighted). Uncertainty: Gaussian NLL.
7. ATLN/EPAC/WPAC pre-training was **not** used for this run (trained NIO-only from random initialization).

**What the validation pass found (see `docs/NIO_EXPERIMENT_RESULTS.md` for full numbers):**
- Current-intensity ("now") prediction has genuine, reproducible skill on the held-out chronological test set (MAE 12.03 kt, R²=0.384, beats the climatological reference predictor). All reported test metrics were independently re-derived from the raw per-frame prediction CSV and matched `metrics.json` exactly.
- The +24h intensity-change head has **no validated skill** on this test set (R²=−0.052) and this must be stated alongside any "now" result.
- Error rises sharply with storm intensity (MAE ~6–7 kt at tropical-storm strength vs. 20–60 kt at Cat1-equivalent and above); this is attributable to the small number of high-intensity training examples in the chronological split, not a code defect.
- PMW is the most load-bearing modality under corruption (mean +3.6 kt MAE across the 5 stress ops), consistent with its largest clean fusion weight — but the fusion mechanism does not clearly down-weight PMW when PMW itself is corrupted, which is a genuine limitation of the trained reliability/fusion behavior, not of the data.
- Reliability-vs-error calibration could **not** be validated on clean data (reliability values are too concentrated near 1.0 to show a correlation), and no per-frame stress-test reliability values were retained to test calibration under corruption. This is an open gap for a future run (saving per-frame reliability during stress evaluation would close it).

No change to the architecture, data, or split described in §1–4 was made or is being proposed by this addendum — it reports outcomes only.
