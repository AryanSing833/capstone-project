# RMPS implementation notes (Patent.pdf → `src/rmps`)

Date: 2026-11-27. Sources: `Patent.pdf` (20 pages) and `docs/PATENT_IMPLEMENTATION_PLAN.md`.
The architecture follows the patent. Wherever the patent leaves a detail open, the value used here is a
**choice** and is tagged that way in `src/rmps/config.py`. Run `python -m src.rmps.config` to print the
registry, where every field is tagged `patent | patent_optional | choice | decision | interpretation |
data_limitation | path`. Nothing in this document is a patent requirement unless it says so.

## 1. Modalities used

| Patent slot | Tensor index | TCIR channel | Notes |
|---|---|---|---|
| IR | 0 (`ir`) | ch 0, IR1 | verified (`CHANNEL_MAPPING_VERIFICATION.md`) |
| WV | 1 (`wv`) | ch 1, WV | verified |
| Satellite observation | 2 (`vis`) | ch 2, VIS | A satellite observation, **not environmental data**. Missing or constant at night |
| Microwave | 3 (`pmw`) | ch 3, PMW rain rate | A blended PMW+IR rain-rate product, not raw microwave brightness temperature |
| SST, atmospheric / environmental fields | — | absent | **Not fabricated.** No tensor is produced for them, so the physical-consistency embodiment (p9) cannot be implemented |

Each modality has its own encoder, and the encoders run in parallel (p15).

## 2. The eight stages (`src/rmps/stages.py`, wired in `model.py`)

The code's stage numbers follow the formulas in `model.py`. The plan table (§1.2) numbers reconstruction 6 and temporal 7. The content is the same.

| Code stage | Patent formula | Implementation (form = choice unless noted) |
|---|---|---|
| 1 Encoding | z_m = E_m(x_m) | One `SmallCNNEncoder` per modality. The input is [x with invalid pixels zeroed, validity mask]. The mask is an explicit input, so a zeroed pixel never looks observed |
| 2 Quality | q_m = Q_m(x_m, a_m) | A small conv branch on x_m plus statistics: coverage on the 201 grid, channel status, valid fraction. **The age term is off** (`use_age=false`). The data has one timestamp per frame and no per-modality age. This is a data limitation |
| 3 Consistency | c_ij = C(z_i,z_j), d_ij = 1−c_ij, d_i = Σ α_ij d_ij | Cosine similarity on projected latents. α comes from a learned softmax over observed partners only |
| 4 Reliability | r_m = R(z_m, q_m, d_m, h_t) | An MLP → sigmoid scalar r_m ∈ [0,1]. h_t is taken as h_{t−1} (interpretation: the current h_t depends on the fusion) |
| 5 Fusion weights | w_m = F(z_m, r_m, d_m, h_t) | MLP → softplus. Unusable modalities get weight 0 |
| 6 Fused representation | ŵ_m = w_m / Σ w_j; z_F = Σ ŵ_m z_m | Patent formula. The multiplicative and softmax variants (p11) are available as `model.fusion` switches |
| 7 Latent reconstruction | ẑ_m = G_m({z_j}_{j≠m}, h, q), with its own r*_m | An MLP from the observed latents and h_{t−1}. It is used only when m is missing and at least one other modality is observed. **Never zeros** (p5, p11). There is no raw-image reconstruction (p4, p14). r*_m has a separate head |
| 8 Temporal state + prediction | h_t = T(z_F,t, h_{t−1}) | A GRU cell. The heads on h_t give standardised Vmax at t and t+24 h, a Gaussian log-variance for each, and an RI logit |

A frame with no usable modality keeps h_t = h_{t−1}. The patent does not address this case, so this is a choice.

## 3. The six loss terms (`losses.py`, `training.py`)

L = λ1 L_intensity + λ2 L_RI + λ3 L_latent + λ4 L_consistency + λ5 L_reliability + λ6 L_uncertainty (p12). All λ are set to 1.0. This is a choice.

| Term | Form (choice except L_latent) |
|---|---|
| L_intensity | L1 on standardised Vmax at t and t+24 h, on the clean and degraded passes |
| L_RI | BCE on `ri_24h_ge30kt` (24 h, ≥ 30 kt; the threshold is a decision) |
| L_latent | ‖z_m − ẑ_m‖² (p11) on frames where m is observed, with the target detached |
| L_consistency | Clean pass: the mean d_ij (agreement). Degraded pass: a hinge relu(margin − d_ij) on pairs that contain the degraded modality |
| L_reliability | BCE between r_m and the pseudo-labels (§4) |
| L_uncertainty | Gaussian NLL with the predicted log-variance |

Missing targets stay NaN and are masked. They are never filled.

## 4. Controlled degradation and pseudo-labels (`degradation.py`, `pseudo_labels.py`)

- **Controlled degradation (p12, p15):** each training batch gets a second, degraded copy. Each sample is degraded with p = 0.5, on **exactly one modality** (p15). The operation is one of: remove, mask region, noise, contamination blob, blur (resolution reduction), time shift (stale observation), drop frames, or invert. A removed or dropped observation is marked unavailable (status 2, validity False). It is never fed as zeros that look observed.
- **Pseudo-labels (p12):** the degraded modality at the altered frames gets r̃ = exp(−(err + dd)).
  - err is the prediction shift |μ_deg − μ_clean|.
  - dd is relu(d_deg − d_clean), the increase in cross-modal disagreement.
  - Undegraded observed modalities get r̃ = 1.
  - The patent states only the direction: more error or more disagreement gives lower reliability. The exp mapping and the scales are choices.

## 5. Training protocol (`src/rmps/train.py`, new 2026-11-27)

None of the following is specified by the patent. All of it is recorded in `train_config.json`.

- **Data:**
  - `data/processed/nio_tcir/nio_tcir_128.h5` and `nio_tcir_labels.csv`, opened read-only. Their size and mtime are checked before and after the run.
  - Chronological split: train 2003–2012 (54 storms, 2,194 frames), validation 2013–2014 (11 storms, 577 frames), test 2015–2016 (10 storms, 434 frames).
  - Inputs are channel-standardised with the train-split mean and std from the preparation report.
  - Vmax is standardised with the train mean of 38.66 kt and std of 20.92 kt.
- **Training samples:** windows of 8 consecutive 3-hourly frames within one storm, stride 1. This gives 1,815 windows; 1 train frame falls in no window.
- **Optimisation:** AdamW, lr 1e-3, weight decay 1e-4, batch 16, grad-clip 1.0, ReduceLROnPlateau (×0.5, patience 4), at most 60 epochs, early stopping with patience 12, seed 20261127.
- **Model selection:** validation MAE of Vmax(t) with clean inputs. **The test split is used once**, with the best-validation checkpoint.
- **Evaluation:** causal and over every frame.
  - Each storm's frames in a split form contiguous segments, using the same 3 h gap rule.
  - The GRU runs over each whole segment from a zero state, so the prediction at frame t uses only frames up to t.
  - All 577 validation and 434 test frames are predicted.
- **Stress test (p14):** on test, after training. One modality at a time is degraded on every segment (remove, noise, contamination, blur, invert). The script records MAE, the mean r_m before and after degradation on the altered frames, and the fusion weight.

## 6. Assumptions and limitations

1. Four of the six patent modality types are present, and two of them only approximately (rain rate for "Microwave", VIS for "satellite observation"). There is no SST or environmental field, so no physical-consistency term.
2. There is no observation age, viewing geometry, contamination flag or sensor flag. Q_m sees only coverage, status and image content.
3. The track head is not built (`track_head=false`). The patent lists track as an output (p4), but its loss (p12) has no track term. This is a decision for the project owner.
4. The data is small: 54 training storms. The test set has 10 storms, and the RI positives come from very few storms. Metrics have wide uncertainty.
5. Intensity labels are JTWC best-track 1-min winds. They are not independent observations and differ from IMD by about +8 kt.
6. The reliability signal is trained against pseudo-labels from synthetic degradation. It is not validated against real sensor faults, because no such labels exist.
