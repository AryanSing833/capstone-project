# Reliability-Aware Multimodal System for Tropical Cyclone Intensity Prediction (RMPS)

## Complete Technical Documentation

**Document type:** Evidence-based technical record  
**Repository inspected:** `C:\Users\aryan\Downloads\CAPSTONE PROJECT`  
**Evidence cutoff:** 7 December 2026  
**Primary implementation:** `src/rmps/`  
**Primary deliverable:** this document; the companion DOCX is generated from it.

> **How to read this record.** “Verified” means supported by code, configuration, stored output, or a report that identifies its input evidence. “Reported” marks historical experiment results taken from existing metrics or audit reports; no experiment was rerun to create this document. “Interpretation” identifies a reasoned reading rather than a direct measurement. “Proposed” marks future work. The work for this document was read-only apart from creation of this file and its DOCX companion.

## Contents

1. [Executive summary](#1-executive-summary)
2. [Project purpose and scope](#2-project-purpose-and-scope)
3. [Repository inventory](#3-repository-inventory)
4. [Patent architecture and implemented stages](#4-patent-architecture-and-implemented-stages)
5. [Data sources and dataset inventory](#5-data-sources-and-dataset-inventory)
6. [Preprocessing and sample construction](#6-preprocessing-and-sample-construction)
7. [RMPS model architecture](#7-rmps-model-architecture)
8. [Training and evaluation methodology](#8-training-and-evaluation-methodology)
9. [Experiments and results](#9-experiments-and-results)
10. [Reliability and robustness evidence](#10-reliability-and-robustness-evidence)
11. [Applications and inference interfaces](#11-applications-and-inference-interfaces)
12. [Technical patent-alignment matrix](#12-technical-patent-alignment-matrix)
13. [Limitations and unresolved evidence](#13-limitations-and-unresolved-evidence)
14. [Future scope](#14-future-scope)
15. [Remaining patent-alignment work](#15-remaining-patent-alignment-work)
16. [Project workflows and artifact map](#16-project-workflows-and-artifact-map)
17. [Glossary](#17-glossary)
18. [Evidence index](#18-evidence-index)

## 1. Executive summary

RMPS is an image-based research prototype for tropical-cyclone intensity estimation in the North Indian Ocean (NIO). It encodes four TCIR image channels independently—infrared (IR), water vapour (WV), visible reflectance (VIS), and a passive-microwave-derived rain-rate channel (PMW)—then estimates observation quality, cross-channel disagreement, reliability, fusion weights, and a recurrent temporal state. Its heads predict current maximum sustained wind, a +24-hour wind value, uncertainty, and rapid-intensification (RI) probability.

The trained NIO data are the 3,205-frame TCIR `IO` subset, prepared as `data/processed/nio_tcir/nio_tcir_128.h5`. The storm-disjoint chronological split has 54 training storms / 2,194 frames (2003–2012), 11 validation storms / 577 frames (2013–2014), and 10 test storms / 434 frames (2015–2016). The test split contains 354 usable +24-hour labels and 17 RI positives across two storms.

Three full RMPS runs are present: a 530,817-parameter SmallCNN baseline and two 28,336,577-parameter DenseNet-121 Stage A variants. On this held-out split, DenseNet v2 has the best current-intensity scores (MAE 7.91 kt, RMSE 12.73 kt, R² 0.734), but its +24-hour scores and RI ROC-AUC are worse than DenseNet v1. All three models have F1 0 at the default 0.5 RI threshold. The 10-storm test set is too small for strong generalization claims.

The model includes the patent’s core computational building blocks, but important distinctions matter. It has no SST or atmospheric/environmental input. VIS is not an environmental field, and PMW is a rain-rate retrieval/product rather than raw microwave brightness temperature. The trained fusion mode is normalized and does not enforce that a modality’s contribution must decrease as its reliability falls. A saved magnitude sweep records IR reliability falling while its normalized fusion share rises; the final application audit calls this a measured behavioral mismatch for that configuration, not a code bug or legal conclusion. There is no track prediction head, no explicit temporal-reliability head, and no per-pixel or graph-based reliability implementation.

A separate `rmps_live/` Flask application contains code for loading all three checkpoints, selecting saved validation/test windows, accepting a documented `.npz` sequence, running real PyTorch inference, and applying supported degradations. A verification script documents intended checks, but no verification run transcript or result artifact was found during this inspection. Therefore this record describes implemented routes and verification-script checks without claiming a live-app verification run.

## 2. Project purpose and scope

### 2.1 Problem statement

Tropical-cyclone intensity estimates inform warning decisions, emergency planning, evacuation readiness, and operational monitoring. Satellite scenes and derived observations can be unavailable, incomplete, stale, or corrupted. A model that silently treats every channel as equally trustworthy may be brittle when a sensor product fails or when observations are missing. RMPS explores per-modality quality and reliability estimates, adaptive fusion, missing-modality latent reconstruction, and recurrent use of a storm’s recent history.

### 2.2 Project objectives

The implemented image-based RMPS pipeline aims to:

- estimate current best-track maximum wind speed (`Vmax`, knots) from a sequence of satellite-derived image fields;
- estimate `Vmax` 24 hours after the final observed time in each sequence;
- estimate the probability of a ≥30 kt wind increase during the following 24 hours;
- emit uncertainty and per-modality diagnostics, including reliability, normalized fusion weight, availability, and reconstruction flags;
- train with controlled single-modality degradation to evaluate sensitivity to missing or degraded channels.

The repository also contains an earlier tabular NIO track workflow built from IMD and IBTrACS best-track fields. It is a distinct baseline and data-processing pipeline, not the image RMPS model.

### 2.3 Intended users and use

The code and reports are research and capstone artifacts for researchers, examiners, and developers investigating satellite-based cyclone intensity prediction and reliability-aware multimodal fusion. The saved dashboards are demonstration/analysis interfaces. No evidence establishes operational readiness, real-time data ingestion, forecast-center integration, or safety-critical deployment.

### 2.4 Scope and reference architecture

The architectural reference is the final `Patent Application.docx` in the repository root. Earlier planning and implementation notes also refer to a superseded `Patent.pdf` draft. Where those versions differ, the final-application audit (`outputs/analysis/nio_chrono_v1/experiment03_magnitude_sweep/FINAL_PATENT_ALIGNMENT_AUDIT.md`) is the current technical reference. This document reports implementation facts and alignment gaps; it makes no legal determination about claim scope, infringement, or compliance.

## 3. Repository inventory

The following map covers major directories and important files; bytecode caches, plot images, and individual repeated output rows are grouped rather than described one by one.

| Path | Purpose and important contents |
|---|---|
| `README.md` | Project entry point for the earlier IMD/IBTrACS analysis flow, baseline training and the older `dashboard/` app. Some introductory text predates the completed RMPS runs; the RMPS reports and saved run manifests give the later status. |
| `Patent Application.docx` | Final architectural reference used by the latest patent-alignment audit. It is a DOCX, not executable project code. |
| `src/inspect_datasets.py` | Inspects supplied best-track workbooks, CSVs, and archives without training. |
| `src/inspect_cyclone_h5.py` | Restricted/read-only inspection of the original image HDF5 and pickled object labels. |
| `src/preprocessing/` | Normalization, matching, deduplication, splitting, TCIR transformation, missing-channel masks, and NIO dataset preparation. Key modules are listed in §16. |
| `src/models/train_models.py` | Scikit-learn tabular baselines for intensity, grade, 12-hour position, and storm clustering. It is separate from `src/rmps/`. |
| `src/rmps/` | RMPS configuration, sequence dataset, encoders, quality/reliability/fusion/reconstruction/temporal stages, losses, degradation, training, and ONNX export. |
| `configs/` | `rmps_default.yaml` for SmallCNN; `rmps_densenet121.yaml` for DenseNet Stage A v1; `rmps_densenet121_v2.yaml` for the single-field `lambda_latent` v2 ablation. |
| `data/external/tcir_io/` | TCIR `CPAC_IO_SH` archive, extracted source HDF5, and download/integrity notes. The source HDF5 contains CPAC, IO (NIO), and SH, not only NIO. |
| `data/external/tcir_atln/` | Matching/cache material used to confirm the original local image subset’s TCIR provenance and channel mapping. |
| `data/external/ibtracs_v04r01/` | Local IBTrACS source CSV used in matching and validation. |
| `data/processed/nio_tcir/` | RMPS input HDF5, per-row labels, and storm-disjoint chronological split. This is the model’s NIO training/evaluation dataset. |
| `data/processed/cyclone_images_unique.h5`, `cyclone_labels_unique.npy` | De-duplicated copy of the original 21,076-row non-NIO image set; 10,538 distinct sample pairs retained, with no image cleaning or physical-unit restoration. |
| `data/processed/cyclone_channel_masks.h5` | Original-set channel availability/status/spatial validity masks; ch 3 is unavailable in 11 retained samples. Not the NIO RMPS mask source. |
| `data/processed/cyclone_split_by_storm.csv`, `cyclone_split_chronological.csv` | Earlier local-image split artifacts. They are not the active NIO RMPS split. |
| `outputs/inspection/` | Machine-readable dataset inspection, provenance comparisons, missing-channel reports, and split/preparation summaries. Includes `nio_tcir/` subreports. |
| `outputs/processed/`, `outputs/comparisons/` | Normalized IMD/IBTrACS/ADT files and source-comparison artifacts for the tabular workflow. |
| `outputs/models/` | Saved scikit-learn `.joblib` baselines. |
| `outputs/models/rmps/nio_chrono_v1/` | SmallCNN checkpoint, resolved config, run metadata, histories, validation/test predictions and metrics; also ONNX export and saved per-frame stress audit artifacts. |
| `outputs/models/rmps/nio_densenet121_v1/` | DenseNet-121 Stage A v1 checkpoint and run outputs. |
| `outputs/models/rmps/nio_densenet121_v2/` | DenseNet-121 Stage A v2 checkpoint and run outputs. |
| `outputs/models/rmps/smoke/`, `diag_intensity_only/`, `nio_densenet121_v1_smoke_archive/` | Smoke/diagnostic or archived run material; not among the three compared full runs. Treat their files as separate artifacts rather than full benchmark scores. |
| `outputs/analysis/nio_chrono_v1/` | Read-only scientific analysis, per-basin/intensity/storm summaries, figures, reliability audit reports, magnitude sweep, patent alignment audit, and related JSON/CSV outputs. |
| `dashboard/` | Flask UI for tabular scikit-learn predictions and historical track display, port 8501. Not RMPS image inference. |
| `dashboard_rmps/` | Static presentation dashboard. `build_data.py` extracts existing run data to local JSON; HTML/JS presents metrics, predictions, stress results, and training curves. It does not train or run model inference. `_verification/` stores hash comparison manifests. |
| `rmps_live/` | Separate Flask/PyTorch inference frontend. It contains `app.py`, `inference.py`, upload-format documentation, browser assets, package requirements and `verify.py`. |
| `tests/` | Unit tests for preprocessing, matching, data validation, split behavior, RMPS stages/configs/encoders and inference-related code. Test files were inspected; no tests were run for this documentation task. |
| `requirements.txt` | Root dependencies for the historical/tabular workflow. It does not declare all RMPS dependencies (notably PyTorch/torchvision and h5py). `rmps_live/requirements.txt` lists the live-app packages but uses unpinned package names. |

### 3.1 Version-control state

At inspection time, `git status --short` showed the project tree largely as untracked files/directories, with only one recent commit visible (`c68aaf9 docs: add DenseNet-121 Stage A audit report`). This means the checked-in history is not a complete provenance log for the current workspace contents. The project’s file reports, resolved configs, run metadata, metrics and raw prediction CSVs are therefore important evidence and are cited directly below.

## 4. Patent architecture and implemented stages

The final application describes IR, WV, microwave observations, SST, atmospheric wind/environmental fields, and temporal information. It describes observation quality, cross-modal consistency, dynamic modality reliability, reliability-conditioned adaptive fusion, missing-modality latent representations, temporal reliability, uncertainty, degradation training, and optional spatial/graph embodiments. The original architecture’s functional order is: observe/encode modalities; estimate quality; compare modalities; estimate reliability; produce reliability-conditioned fusion; reconstruct missing latent representations as applicable; update temporal state; generate predictions and uncertainty.

The runtime code computes reconstructed representations after reliability and before the fusion call, because they must be available to fill missing slots. This ordering detail does not change the stage functions. `model.py` gives the core tensor flow; `stages.py` supplies individual components.

### Figure 1. RMPS information flow

```text
Per storm: 8 frames, 4 channels/frame
               │
               ▼
    Per-channel value + validity mask
       ┌───────┼────────┬────────┐
       ▼       ▼        ▼        ▼
      IR       WV       VIS      PMW
   encoder  encoder  encoder  encoder   (independent E_m)
       └───────┴────────┴────────┘
               │ z_m ∈ R^64
               ├── quality q_m (coverage, status, image features)
               ├── pairwise consistency/disagreement d_m
               └── reliability r_m; reconstruct ẑ_m and r*_m if missing
                              │
                              ▼
                 adaptive modality scores w_m
                              │
                    normalized weights ŵ_m
                              │
                       fused z_F ∈ R^64
                              │
                     GRU state h_t ∈ R^64
                ┌─────────────┼─────────────┐
                ▼             ▼             ▼
          current Vmax     +24 h Vmax    RI probability
           + sigma          + sigma
```

### 4.1 Stage-by-stage implementation

| Patent stage | Purpose; inputs → outputs | Actual implementation | Status and evidence |
|---|---|---|---|
| Modality-specific encoding | Independently encode observation `x_m` into latent `z_m`. Input is one channel and its validity mask; output is 64-dimensional. | `src/rmps/stages.py`: `ModalityEncoders`, `SmallCNNEncoder`; optional `src/rmps/encoders_densenet.py`: `DenseNet121ModalityEncoders`, `DenseNet121Encoder`. | **Implemented, modified to available four data channels.** Two encoder families exist; all four channels receive separate encoder instances. |
| Observation quality | Estimate `q_m` from image evidence and metadata. | `ObservationQuality` in `stages.py`: learned convolutional branch plus coverage, 201-grid coverage fraction, masked mean/std, and one-hot acquisition status. Optional age decay exists in code but config disables it. | **Partially implemented.** Available quality features are used; per-modality age, geometry, contamination flags, and sensor flags are absent from the data. |
| Cross-modal consistency | Compute pairwise similarity `c_ij`, disagreement `d_ij=1-c_ij`, and modality disagreement aggregated over observed partners. | `CrossModalConsistency` in `stages.py`: linear projection to 32 dimensions, cosine similarity by default, learned softmax partner weights. | **Implemented for statistical image-latent consistency.** Physical consistency with SST/shear/moisture is absent because those fields are not inputs. |
| Dynamic reliability | Estimate `r_m=R(z_m,q_m,d_m,h_prev)` for each observed modality. | `ReliabilityEstimator` in `stages.py`: independent MLP and sigmoid per modality; separate reconstruction-confidence head returns `r*_m`. | **Implemented structurally.** Reliability is a learned scalar in `[0,1]`; formal calibration to a real confidence target is not established. |
| Reliability-aware fusion scores | Compute modality-specific score using `z_m`, `r_m`, `d_m`, and previous hidden state. | `AdaptiveFusion` in `stages.py`: per-modality MLP then softplus in normalized/multiplicative modes. | **Implemented structurally; directional behavior is not guaranteed by the active formula.** The final audit finds a measured IR case where normalized share rises as reliability falls. |
| Fusion normalization and fused representation | Convert scores to modality coefficients and combine available/reconstructed latents. | Active run config is `fusion: normalized`; `ŵ_m=w_m/Σw`, `z_F=Σŵ_m z_m`. Multiplicative and softmax branches also exist in code, but are not active for the three trained runs. | **Implemented; normalized variant is the trained choice.** In multiplicative mode, code uses raw `w` in `r*w`; it does not use normalized `ŵ` for the coefficient. |
| Missing-modality latent reconstruction | Infer missing latent `ẑ_m` from other observed modality latents, quality features, and prior state; estimate separate `r*_m`. | `LatentReconstruction` in `stages.py`, used by `RMPSModel.step` when the channel is unavailable and at least one other modality is observed. It does not reconstruct pixels or raw images. | **Implemented for latent-space reconstruction.** This path is naturally exercised mostly by VIS in held-out clean data; other channels are almost always available. |
| Temporal model | Update state `h_t=T(z_F,t,h_{t−1})`. | `TemporalState` in `stages.py`, default/trained `GRUCell`, zero state at sequence start, 64 hidden units. `model.py` carries state if no modality is usable. | **Implemented with a GRU choice.** No separate learned temporal-reliability score is produced. Optional `dt` input is off. |
| Prediction and uncertainty heads | Produce intensity estimates, RI score, and uncertainty. | `RMPSModel` creates an MLP for standardized current/+24 h winds, a log-variance MLP, and an RI logit MLP. | **Partially implemented relative to full patent outputs.** Current intensity, +24 h intensity, RI probability and Gaussian-style uncertainty exist. No track head, intensity-change output head, or explicit prediction-error diagnostic head is trained. |
| Controlled degradation | Train/evaluate the model under realistic missing or degraded observations. | `src/rmps/degradation.py`: remove, regional mask, Gaussian noise, contamination blob, blur/block averaging, time shift, frame drop, sign inversion of standardized values. | **Implemented.** Training can select all eight; the regular saved stress table covers only five (remove/noise/contamination/blur/invert). |
| Reliability pseudo-labels | Create a training target when measured sensor reliability labels do not exist. | `pseudo_labels.py`: `r̃=clean_target × exp(−(a·prediction_shift+b·disagreement_increase))` for altered observed modality; undegraded observed modalities are labeled 1. | **Implemented as a synthetic proxy.** It is not ground-truth sensor confidence and cannot by itself establish calibration. |
| Spatial/graph reliability | Optional per-pixel reliability maps or a graph over modality nodes. | No spatial reliability map or graph module found in `model.py`/`stages.py`. | **Not implemented.** Optional architectural embodiments, not present in the model. |

## 5. Data sources and dataset inventory

### 5.1 Image datasets

| Dataset | Source and role | Coverage/counts | Format and limitations |
|---|---|---|---|
| Original `Cyclone_Images.h5` and `Cyclone_Labels h5.npy` | Historical project image set. Pixel-level provenance reports match its 10,538 unique samples to TCIR `ATLN_EPAC_WPAC` by storm/time and labels. The exact Kaggle listing/uploader/source URL is **not verified in the inspected repository**; do not cite “Kaggle” as established provenance without that external evidence. | Original 21,076 rows; exactly 10,538 unique image-label pairs and 10,538 exact duplicates. 485 storms across ATLN (150), EPAC (103), WPAC (232), 2003–2016. No native NIO storms. | `/Images` shape `(21076,128,128,4)`, float32 containing integer levels 0–255; labels `(21076,8)` object/pickled array with no field names. This is not the RMPS held-out NIO dataset. |
| Deduplicated local copy | `data/processed/cyclone_images_unique.h5` and `cyclone_labels_unique.npy`, made by exact image-and-label duplicate identity. | 10,538 unique sample pairs; first occurrence retained; 11 retained samples have unusable channel 3. | `(10538,128,128,4)` float32 image tensor. Values remain as stored, including NaN/inf; no resizing, physical-unit restoration, or scaling. |
| TCIR `CPAC_IO_SH` source | TCIR-linked archive under `data/external/tcir_io/`; IO subset verified as North Indian Ocean by latitude/longitude and IBTrACS match. | Source HDF5 has 23,118 frames / 424 storms: CPAC 1,479 / 19; IO 3,205 / 75; SH 18,434 / 330. RMPS uses only IO. IO dates 2003–2016, with 1,310 Arabian Sea frames, 1,857 Bay of Bengal frames, 21 WP/MM, and 17 unmatched to a same-time IBTrACS fix within 100 km. | `/matrix` is `(23118,201,201,4)`, float32; `/info` stores per-row labels and IDs. File has no channel-name/unit attributes. The local archive hash identifies the downloaded copy; no authoritative upstream checksum was reported. |
| Prepared NIO TCIR data | Derived by `src/preprocessing/prepare_nio_tcir.py` and used by all three full RMPS runs. | 3,205 IO frames, 75 storms; split years 2003–2016. | `nio_tcir_128.h5`: `(3205,128,128,4)` float32 in TCIR physical units, plus masks/status/coverage/row metadata and labels. `nio_tcir_labels.csv` aligns one-to-one by HDF5 row. Not all frames have four fully valid channels; no row is silently discarded for channel missingness. |
| TCIR `ATLN_EPAC_WPAC` archive | Used for local-set provenance and reconstruction of its 201→128 preprocessing; not used to train NIO RMPS. | Reported archive size 8,631,131,863 bytes; matching recovered 10,538 local unique image rows. | Used to verify channel index correspondence and transform; it is not the NIO evaluation data. |

### 5.2 Channel semantics and modality caveat

The channel order is documented as IR1, WV, VIS, PMW, and index identity was verified against co-located TCIR frames. The channel files themselves do not carry semantic metadata; the semantic names come from TCIR documentation and physical/statistical behavior.

| Channel | Meaning | Evidence/limitation |
|---|---|---|
| 0 | IR1 brightness temperature, approximately kelvin-scale in prepared NIO data | Verified index mapping; typical channel range reported 166–345 K. |
| 1 | WV brightness temperature, approximately kelvin-scale | Verified index mapping; typical range around 123–269 K. |
| 2 | VIS visible reflectance | A satellite observation, not an atmospheric or environmental field. Missing, partial or constant at night. The NIO preparation report says it carries no useful information in 950/3,205 frames (30%) under the chosen status handling. |
| 3 | PMW-derived precipitation/rain-rate field | A microwave-derived rain-rate product (reported as a PMW+IR blend/CMORPH product), not raw microwave brightness-temperature measurements. Typical NIO values are nonnegative, rain-rate-like, mostly zero. |

Neither SST, ocean heat content, wind shear, environmental moisture, atmospheric wind fields, nor any other distinct environmental modality appears in the trained image tensors. VIS and PMW are not substitutes for those missing data types.

### 5.3 Best-track and other numerical datasets

| Data | Actual usage and scope |
|---|---|
| TCIR `info` labels | Primary RMPS training targets: current Vmax and matched future Vmax from the IO subset. TCIR Vmax matches IBTrACS `USA_WIND` (JTWC one-minute winds) for 99.84% of matched frames; it differs from IMD 3-minute winds by approximately +8 kt on average. RMPS does not train on the tabular IMD/IBTrACS feature table. |
| IBTrACS v04r01 | Used to identify/validate storms and regions, and support TCIR matching and provenance. Project contains the North Indian Ocean CSV plus a source archive and a broader processed NI track output. It is not an extra image modality. |
| IMD best-track workbook | Used by the historical tabular preprocessing/comparison workflow, normalized from the workbook. Project reports say raw workbook coverage is not continuous across years; processed normalized data are a separate artifact. Not a learned RMPS input. |
| ADT-HURSAT archive | Read for track/time/intensity corroboration and matching in the historical data workflow. ADT-HURSAT contains Advanced Dvorak Technique intensity histories derived from HURSAT IR imagery, not the image tensor modalities consumed by RMPS. |
| Numerical/environmental fields | No environmental or SST dataset was incorporated into RMPS training. No numerical weather prediction, reanalysis, ocean heat content, or physical consistency field is present in the model input contract. |
| Other TCIR subsets | CPAC and SH are present in the source HDF5; they are not included in the NIO training/evaluation set. Local ATLN/EPAC/WPAC data are retained for provenance and historical analysis, not mixed into these NIO runs. |

### 5.4 Dataset provenance and quality notes

- The original local image file has no attributes, channel names, scaling metadata, or embedded ID/time. Its duplicate pattern is exact: rows 10,538–21,075 repeat rows 0–10,537.
- TCIR local provenance reports co-location by storm/time for every unique local sample; it reproduces the source transform on all 10,538 samples to 98.29% exact pixels on average, with maximum discrepancy 1 gray level in nearly all channels and 2 in one channel. The local file therefore loses absolute physical units due to per-frame min-max scaling.
- The local file’s 11 broken channel-3 cases comprise six all-NaN channels and five fill-row artifacts; the existing channel masks mark all 11 unavailable. They are not part of NIO RMPS training.
- In the NIO source, channel status is assessed on the raw 201×201 grids, and finite fill values with magnitude over `1e30` are made invalid before resize. This prevents those values from leaking into neighboring resized pixels.
- The NIO label-to-image association uses source row order plus strict equality checks between the HDF5 `storm_id`/`time` arrays and label CSV rows. The dataset loader fails if row counts, row index, storm ID, or time do not align.
- The 17 NIO rows unmatched to an IBTrACS fix within 100 km are retained and assigned an unmatched region; they are not filled or dropped.

## 6. Preprocessing and sample construction

### Figure 2. NIO data-to-model pipeline

```text
TCIR CPAC_IO_SH source HDF5
(matrix N×201×201×4; info labels/IDs/time)
             │ select data_set == IO
             │ match/validate storm IDs and TCIR row identity
             │ mark non-finite and |value| > 1e30 invalid on raw grid
             ▼
Full-frame resize: area 201→200, then bilinear 200→128
(no crop; physical values retained)
             │ save images, valid_mask, status, valid_fraction_201
             │ build storm-disjoint chronological label split
             ▼
Train-only per-channel mean/std normalization at load time
             │ apply status policy; mask invalid values; zero invalid standardized pixels
             ▼
8 ordered frames × 4 modalities → model tensors (B,T,M,H,W)
```

### 6.1 Image preprocessing

1. **Source representation.** TCIR source images are float32 `(N,201,201,4)` full frames. The NIO preparation selects 3,205 records where TCIR `data_set == IO`. Source channel order is `[IR1,WV,VIS,PMW]`.
2. **Invalid value screening.** On the original 201×201 data, non-finite values and values whose magnitude is greater than `1e30` are considered invalid. Fill values are converted to NaN and invalidity is retained in a spatial mask before resizing.
3. **Resize.** The full frame is processed using area interpolation from 201 to 200, then linear/bilinear interpolation from 200 to 128. There is no center crop, rotation, or flip. The verified local historical transform additionally applies a per-frame, per-channel min-max scaling to 0–255; **the NIO RMPS preparation does not reproduce that scaling**. NIO retains TCIR physical values and applies train-split normalization at load time.
4. **Validity/status metadata.** `valid_mask` has shape `(N,128,128,4)` and marks valid pixels. `channel_status` has shape `(N,4)` with values: 0 fully valid, 1 partially valid, 2 unavailable, 3 constant. `valid_fraction_201` is the valid-pixel fraction on the original 201×201 grid before resizing.
5. **Availability policy.** Shipped configs set `constant_channel_policy: unavailable`: status 2 or 3 is not usable; a channel also needs at least one valid pixel. In particular, constant/night-time VIS is treated as unavailable rather than imputed.
6. **Normalization.** Each modality is standardized using its own mean and standard deviation from the training split only, recorded in `nio_tcir_preparation_report.json`. The training labels use mean `38.6608933455 kt` and standard deviation `20.9166826669 kt` for Vmax. Those same target values are used to standardize current and future wind labels.
7. **Invalid pixel values.** After per-channel standardization, invalid pixels are set to zero in `x`, and the boolean validity mask is passed separately. Thus a standardized zero is distinguishable from a real observed standardized zero. Model layers concatenate value and mask channels; image values are not silently used where invalid.
8. **Layout and type.** Stored images are NHWC `(N,H,W,M)` float32. The loader transposes to `(T,M,H,W)`, and batched model input is `(B,T,M,H,W)` float32. The matching validity tensor is boolean with the same shape.
9. **Augmentation/degradation.** The training loop creates clean and degraded passes. The degradation operations work on standardized input values and preserve validity/status semantics. A removed/dropped channel is marked unavailable; no image augmentation is documented as a separate random flip/rotation/color transform.

### 6.2 Numerical fields and exact batch keys

The dataset yields one item with time dimension `T=8`, then the DataLoader adds batch dimension `B`.

| Key | Meaning and derivation | Shape / dtype at model boundary |
|---|---|---|
| `x` | Standardized image values. Source NHWC images are moved to `(T,M,H,W)`, standardized using train-only channel stats, then invalid/unavailable pixels are zeroed. | `(B,T,4,128,128)`, float32. |
| `valid` | Per-pixel validity after intersection of stored mask, finite image values, and frame-level channel availability. True means the pixel is observed/usable. | `(B,T,4,128,128)`, bool. |
| `status` | Per-frame/per-channel source quality state: 0 ok, 1 partial, 2 unavailable, 3 finite-but-constant. | `(B,T,4)`, integer/long in model. |
| `cov201` | `valid_fraction_201`: fraction valid on original 201×201 grid before resize. It is passed separately to quality estimation. | `(B,T,4)`, float32. |
| `avail` | Derived availability. True only if status is not unavailable (and not constant under shipped policy) and at least one `valid` pixel exists. The model also intersects it with any-valid-pixel status. | `(B,T,4)`, bool. |
| `dt` | Time since preceding sequence frame in hours; first value is 0. Computed from `time` values. The model config has `temporal_dt_input: false`, so this is not appended to the GRU input in the trained runs. | `(B,T)`, float32, present in dataset items but unused by trained temporal cell. |
| `y` | Standardized current Vmax plus the configured future Vmax label. With `[24]` horizons, last axis length is 2; future target remains NaN if no actual +24h row exists. | `(B,T,2)`, float32. |
| `ri` | Binary target `ri_24h_ge30kt` (equivalent to `dv24_kt >= 30` where an exact 24-hour pair exists); missing future-pair labels remain NaN. | `(B,T)`, float32. |
| `index` | Original HDF5/CSV row indices used for joining predictions to labels and metadata. | `(B,T)`, integer/long. |

Additional metadata used in the data path include `storm_id`, `time`, `lon`, `lat`, `vmax_kt`, `r35_4qavg`, `mslp_hpa`, `region`, and `split`; not every field is forwarded as a model feature. In particular, longitude/latitude/pressure/size are not direct RMPS model inputs in the trained image model.

### 6.3 Temporal windows, labels, and split

- Input window length: **8** frames.
- Nominal cadence: 3 hours; stride between training window starts: **1** frame.
- Sequence-builder maximum gap: **3 hours**. A window may not cross a larger gap, non-increasing time, storm boundary, or split boundary.
- Forecast horizon: **24 hours**. No 6- or 12-hour RMPS forecast heads are trained in the three main runs.
- RI definition: at least **30 kt increase over 24 hours**, a project decision rather than a threshold specified by the patent.
- `dv24_kt` and future Vmax are created only if the same storm has a frame exactly 24 hours later. No future value is interpolated or filled. The source report gives 2,605/3,205 frames with an exact +24h label overall.
- Split is storm-disjoint and chronological by each storm’s first observation year. Train seasons 2003–2012; validation 2013–2014; test 2015–2016. No storm crosses splits.
- Train has 2,194 frames and 1,815 full sliding windows; one train frame appears in no length-8 window. Evaluation uses contiguous segments that cover every split frame exactly once and resets the GRU at the beginning of each segment.
- The test set has 434 frames, 354 with a valid 24-hour label, and 17 RI-positive frames in two storms. All test RI positives are in the Arabian Sea; there are no Bay of Bengal RI events.

## 7. RMPS model architecture

### 7.1 SmallCNN baseline

For each of four modalities, a separate encoder receives two channels: standardized value with invalid pixels zeroed, and the float validity mask. The convolutional stack uses four 3×3 convolutions with stride 2 and widths `[16,32,64,64]`, each followed by GroupNorm and GELU. A global spatial mean followed by a linear layer produces a 64-dimensional latent.

At 128×128 input, spatial dimensions reduce approximately as `128→64→32→16→8`. The four independent outputs are stacked as `(B,4,64)`. The complete RMPS model has **530,817 parameters** in the SmallCNN configuration, including downstream stages and heads.

### 7.2 DenseNet-121 v1 and Stage A

`encoders_densenet.py` provides an alternative stage-1 encoder; downstream RMPS stages are retained. Each modality receives its own torchvision DenseNet-121, initialized from `DenseNet121_Weights.IMAGENET1K_V1`. The original RGB stem is adapted to two input channels: value-channel kernels are the mean of pretrained RGB kernel slices; mask-channel kernels are zero initialized; available bias is copied. The classifier is omitted. DenseNet feature output has 1,024 channels, globally averaged to 1,024 values, then projected by a trainable `Linear(1024,64)` layer.

Stage A freezes the pretrained feature weights and BatchNorm affine parameters. Its BatchNorm running statistics are allowed to update during training on training batches and are fixed under eval mode for validation/test. Only the 1,024→64 projection and all downstream RMPS layers receive gradients. In Stage A, the zero-initialized mask kernel remains frozen, so the DenseNet stem does not directly learn a pixel-mask filter in this stage; masks still govern invalid pixel zeroing and separate quality/availability inputs.

The full Stage A model has **28,336,577 parameters**. It is about 53.4 times the SmallCNN parameter count. DenseNet v1 is a Stage A experiment with `lambda_latent=1.0`.

### 7.3 DenseNet-121 v2

DenseNet v2 uses the same architecture, initialization strategy, Stage A, data, split, seed, and all other resolved config fields as v1. The only changed configuration value is `loss.lambda_latent`, reduced from **1.0 to 0.05**. It still has 28,336,577 parameters. The Stage A audit diagnosed that the unweighted latent reconstruction loss term was on the scale of tens while other terms were generally below one. Lowering its coefficient reduces its relative contribution to total weighted loss; it does not make the raw latent reconstruction term itself smaller.

The saved comparison supports a current-intensity improvement for this run and regression in other metrics (see §9). It does not establish that v2 is universally better, that it fixes calibration, or that 0.05 is an optimal value. **Stage B** code exists and was forward/backward smoke-checked, but no Stage B training run or checkpoint is present in the reviewed experiment results.

### 7.4 Fusion, GRU, and prediction heads

At each frame, the model performs the following computations:

1. Each modality encoder returns `z_m∈R^64`.
2. `ObservationQuality` returns `q_m∈R^16`, from learned image features and the available coverage/status statistics. `use_age=false`.
3. `CrossModalConsistency` projects each latent to 32 dimensions, computes cosine similarities for pairs jointly available, then disagreement `d_ij=1-c_ij`. Learned softmax coefficients aggregate partner disagreements into `d_m`.
4. `ReliabilityEstimator` receives `[z_m,q_m,d_m,has_partner,h_prev]` and returns `r_m=sigmoid(MLP(...))`. A separate head produces `r*_m` for a reconstructed latent.
5. For missing modalities, `LatentReconstruction` receives the other latents plus their availability bits, all quality vectors, and `h_prev`. It returns `ẑ_m`; this path is used only if at least one other modality is observed. Reconstruction is in latent space, not image pixels.
6. `AdaptiveFusion` produces a nonnegative raw score `w_m=softplus(f_m([z_m or ẑ_m,r_m or r*_m,d_m,h_prev]))` for usable modalities. In the active normalized mode, `ŵ_m = w_m / Σ_j w_j`, and `z_F=Σ_m ŵ_m z_m`. The normalized score is a learned function of reliability, not a hard monotone gate.
7. `TemporalState` runs a 64-unit `GRUCell` with input `z_F` and prior hidden state; initialization is all zeros. If no usable modality is present, the prior state is carried forward. The optional `dt` input is disabled.
8. Three MLP heads produce standardized `[Vmax_now,Vmax_plus24h]`, their log variances, and one RI logit. The RI probability is sigmoid(logit). Inference returns knots and knot-scale standard deviation by reversing train-target standardization.

The model input shapes are `x/valid=(B,T,4,128,128)`, status/coverage/availability `(B,T,4)`, with `T=8` in shipped configs. The per-frame latent tensor is `(B,T,4,64)`, fused vector `(B,T,64)`, hidden state `(B,T,64)`, intensity means/log-variances `(B,T,2)`, and RI logits `(B,T)`.

### 7.5 Losses and degradation objective

For the baseline and v1, all six loss coefficients are 1.0; v2 changes only `lambda_latent=0.05`.

`L = λ_int L_intensity + λ_RI L_RI + λ_latent L_latent + λ_cons L_consistency + λ_rel L_reliability + λ_unc L_uncertainty`

- `L_intensity`: L1 on standardized current and +24h wind targets; missing labels are masked.
- `L_RI`: binary cross-entropy with logits for the 24-hour RI flag.
- `L_latent`: mean squared error between reconstructed and observed latent, with target detached; only eligible observed/reconstructed pairs count.
- `L_consistency`: clean pass rewards pair agreement using mean disagreement; degraded pass includes a margin hinge on pairs involving the altered modality.
- `L_reliability`: BCE between predicted reliability and pseudo-labels derived from prediction shift and increased disagreement.
- `L_uncertainty`: Gaussian negative log likelihood using predicted log variance (clamped to ±10).

Training makes a degraded copy of each batch with probability 0.5, at most one modality per sample, severity uniformly sampled from 0.2 to 1.0. All eight configured operations have equal weights. The test-time training-script stress evaluation is narrower and applies five operations to each modality.

## 8. Training and evaluation methodology

### 8.1 Recorded training choices

| Choice | Recorded value |
|---|---|
| Optimizer | AdamW |
| Learning rate | `1e-3` |
| Weight decay | `1e-4` |
| Batch size | 16 |
| Maximum epochs | 60 |
| Early-stop patience | 12 epochs without validation current-Vmax MAE improvement |
| Scheduler | ReduceLROnPlateau, factor 0.5, patience 4 |
| Gradient clipping | Global norm 1.0 |
| Random seed | 20261127 |
| Selection criterion | Clean validation MAE of current Vmax in knots |
| Device in run manifests | CUDA; NVIDIA GeForce RTX 3050 Laptop GPU |
| PyTorch in manifests | 2.6.0+cu124 |
| Parameters | 530,817 SmallCNN; 28,336,577 DenseNet Stage A |

The DenseNet GPU smoke-test report records 4.294 GB VRAM, `torchvision 0.21.0+cpu`, and CUDA PyTorch. The torchvision build string is unusual beside the CUDA torch record and should be reconciled against the actual environment if exact package reproducibility is needed. Python version is not recorded consistently in the main run manifests. Root `requirements.txt` does not fully pin/install the RMPS training stack.

### 8.2 Selection, test protocol, and resume behavior

Training windows are drawn from train storms only. Validation drives learning-rate scheduling and checkpoint selection. `best.pt` is saved when clean validation current-wind MAE improves; before final validation/test predictions, that selected checkpoint is reloaded. Evaluation over contiguous storm segments is causal: frame t uses only prior/current frames within the segment. Missing target values are masked rather than filled.

SmallCNN’s run was resumed once from an earlier checkpoint at epoch 3. The original checkpoint did not contain optimizer/scheduler state, so AdamW and ReduceLROnPlateau were reinitialized at resume. The reported `train_seconds` values consequently are not directly comparable as uninterrupted wall-clock totals. DenseNet v1 and v2 are recorded as completed Stage A runs; the audit reports 14 epochs/best epoch 2 and 22 epochs/best epoch 10 respectively. All run manifests record input file size/mtime stamps; the audit reports inputs unchanged.

### 8.3 Reproducibility evidence and gaps

The implementation seeds Python, NumPy, Torch CPU and CUDA, plus DataLoader/degradation generators. Checkpoints contain model weights, epoch, selected validation MAE, resolved config, training choices, Vmax normalization values and horizon count. Run directories also store `train_config.json`, `rmps_config.yaml`, histories, metrics, and per-frame validation/test predictions.

There is one seed per architecture/configuration in the three headline runs. No multi-seed variation or confidence interval across independent training runs is reported. The 10-storm test split is fixed and small. These results support comparison on this split, not population-level confidence intervals.

## 9. Experiments and results

### 9.1 Main checkpoint comparison

Values below are read from each run’s `metrics.json` and cross-checked with the saved post-training audits. All current intensity metrics use 434 test frames / 10 storms. Future and RI metrics use the 354 frames with an exact +24-hour label; there are 17 RI positives.

| Run | Encoder / change | Params | Best epoch / epochs run | Current MAE (kt) | Current RMSE (kt) | Current R² | +24h MAE (kt) | +24h R² | RI ROC-AUC | RI F1 @0.5 | Test n (current / future) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nio_chrono_v1` | SmallCNN | 530,817 | 17 / 29 | 12.03 | 19.39 | 0.384 | 17.05 | −0.052 | 0.345 | 0.000 | 434 / 354 |
| `nio_densenet121_v1` | DenseNet-121 Stage A, λlatent=1.0 | 28,336,577 | 2 / 14 | 9.31 | 13.67 | 0.693 | 14.20 | 0.289 | 0.559 | 0.000 | 434 / 354 |
| `nio_densenet121_v2` | DenseNet-121 Stage A, λlatent=0.05 | 28,336,577 | 10 / 22 | **7.91** | **12.73** | **0.734** | 14.66 | 0.228 | 0.370 | 0.000 | 434 / 354 |

The SmallCNN model beats the held-out train-mean reference on current intensity (reference MAE 16.66 kt, R² −0.079) but has no demonstrated +24h skill (R² −0.052) and below-chance RI ROC-AUC on this test set. DenseNet v1 improves all reported headline measures over SmallCNN in this particular experiment/split, but its RI threshold F1 remains zero. DenseNet v2 has the best current-intensity scores but is worse than v1 on +24h MAE/R² and RI ROC-AUC. Thus no single run is best on every objective.

The v2 training audit reports that test-set 0.5-threshold RI classification produces no true positives for any of the three runs. v2 has Brier score 0.0482 but ROC-AUC 0.370 and predicts no positives at 0.5; the lower Brier score should not be read as improved discrimination.

### 9.2 DenseNet v2 ablation interpretation

The v1→v2 ablation changes only the latent-loss multiplier from 1.0 to 0.05 in resolved config. The report attributes the current-intensity gain to reducing latent loss’s relative share of the weighted total so other objectives contribute more to optimization. The raw latent loss magnitude itself did not shrink due to changing lambda; the coefficient rescales its contribution to the total.

On this run, current MAE changes from 9.31 to 7.91 kt, RMSE from 13.67 to 12.73 kt, and R² from 0.693 to 0.734. At the same time, +24h MAE worsens from 14.20 to 14.66 kt and R² falls from 0.289 to 0.228; RI ROC-AUC falls from 0.559 to 0.370. PMW noise/inversion stress behavior also regresses sharply (see §10). One seed and one split cannot establish a general causal claim beyond this controlled pair of runs.

### 9.3 Reliability audits and controlled magnitude sweep

- **Experiment 1 / stored stress audit:** the baseline `metrics.json` holds aggregate results for 4 modalities × 5 operations (remove, noise, contamination, blur, invert). An 8,680-row per-frame file (`stress_frames/per_frame_stress_audit.csv`) later enabled same-frame analysis. `EXPERIMENT_01_RELIABILITY_AUDIT.md` contains an audit and proposed improvements; later Experiment 2 reports use the per-frame artifact, so the earlier document’s “not implemented yet” wording is historical, not the current artifact inventory.
- **Experiment 2:** read-only analysis of the per-frame stress outputs (4×5×434 rows). It finds reliability reacts to some, not all, modality/operation combinations. Among 16 defined reliability-change/fusion-weight-change correlations, 7 are positive; down-weighting is inconsistent. Clean reliability is strongly saturated near 1.0, and no ground-truth continuous confidence target exists, so formal calibration is not established. Only 10 storms are sampled; storm-clustered bootstrap intervals remain wide.
- **Experiment 3:** a saved degradation magnitude sweep uses common random numbers across severity levels and per-frame results. The primary reported in-range levels are 0.2, 0.4, 0.6, 0.8, and 1.0 (plus clean baseline 0). IR’s mean reliability falls from 0.944 to 0.210 while its normalized fusion share rises from 0.0635 to 0.1176. PMW reliability and weight both fall as severity increases, with PMW MAE rising from 13.88 kt at 0.2 to 17.07 kt at 1.0 compared with 12.03 kt clean. WV’s response to this Gaussian-noise sweep is small; VIS is operation-dependent. Extrapolation levels 1.2/1.4 are not established as completed from the saved results.
- **Experiment 3 metadata conflict:** the report headline says “Test frames: 10,” while the per-frame table and saved 10,416-row CSV imply 434 frame rows over 24 modality/severity cells; the run JSON also records `n_test_frames: 10` and a severity list only through 1.0 despite report text mentioning L6–L7. Interpret 10 as likely storm count only as a hypothesis, not a verified correction. The quantitative levels described above are limited to the populated result rows; empty extrapolation table cells are not results.
- **Final patent-alignment/root-cause audits:** later read-only reports compare the measured IR fusion response against the final `Patent Application.docx` claim wording. They report a technical behavioral mismatch for deployed normalized fusion. Raw pre-normalization `w_m` was not logged in Experiment 3, so the exact contribution of the IR raw-score change versus shared normalization denominator remains unresolved.

### 9.4 Results that should not be overstated

No result demonstrates broad geographic transfer, robust high-intensity performance, dependable RI classification, operational 24-hour forecast skill for SmallCNN, formal reliability calibration, or performance under real sensor faults. A test-set regional gap is driven by a few intense storms and reverses direction in validation. Treat per-basin differences as descriptive for the small fixed test sample.

## 10. Reliability and robustness evidence

### 10.1 Reliability and weights

Reliability is a per-modality scalar in `[0,1]`; normalized fusion weights are nonnegative and sum to one for usable channels. Reliability is not identical to fusion weight. In active normalized fusion, `r_m` is one feature supplied to a free-form modality MLP that creates `w_m`; no architectural monotonic constraint forces a lower reliability value to yield a lower normalized contribution. Missing channels can be reconstructed and use separate `r*_m` diagnostics.

### 10.2 Supported degradation operations

| Operation | Implementation |
|---|---|
| `remove` | Marks one modality unavailable in all frames of a sample. |
| `mask_region` | Masks a square spatial region and zeros standardized values under that invalid mask. |
| `noise` | Adds Gaussian noise to valid standardized pixels. |
| `contamination` | Adds a spatial Gaussian blob to valid standardized pixels. |
| `blur` | Validity-aware block averaging and nearest upsampling, with invalid regions retained. |
| `time_shift` | Replaces a modality’s frames by stale earlier frames within a sequence. |
| `drop_frames` | Marks some frames unavailable for one modality. |
| `invert` | Negates standardized valid values; this is the implementation’s reading of “exact opposites.” |

The saved training configuration gives all eight equal sampling weight, applies degradation with probability 0.5, and limits a sample to one modality. Standard `train.py` test stress uses only `remove`, `noise`, `contamination`, `blur`, and `invert`; `mask_region`, `time_shift`, and `drop_frames` are implemented and used in training augmentation but not represented in the standard 20-row test stress table.

### 10.3 Evidence from the SmallCNN baseline

Across the five standard test operations, PMW is the only modality whose corruption consistently and substantially raises baseline current-intensity error: reported MAE increase ranges approximately +1.3 to +5.1 kt (PMW removal +5.12 kt). The baseline clean PMW normalized fusion share is about 0.448, the largest share. IR, WV and VIS changes are small or mixed for this trained checkpoint. This identifies PMW rain-rate as load-bearing for this model and split; it does not establish that other image channels contain no useful information.

Experiment 2 reports drops in reliability for many noise, contamination and inversion cases but inconsistent coupling to fusion weights. Only 7 of 16 defined modality/op correlation cases show the expected positive direction between reliability and weight change. Clean reliability averages cluster around 0.997–0.999 for the baseline, which limits clean reliability/error correlation analysis. There is no actual reliability label or calibrated probability target.

### 10.4 IR behavior and v2 PMW regression

In the Experiment 3 IR magnitude sweep, average IR reliability decreases by about 78% (0.944→0.210) as severity moves 0.2→1.0; normalized IR weight increases by about 85% (0.0635→0.1176). Weight normalization still sums to 1.0. The saved per-frame results contain normalized weights only, so an exact raw-score/denominator decomposition is unavailable. The final audit calls this a direct technical mismatch with the final application’s directional claim language for the deployed normalized configuration; it does not establish legal non-compliance.

For DenseNet v2, PMW noise and inversion are especially adverse. Relative to its clean 7.91 kt MAE, PMW noise adds about 4.36 kt and inversion about 5.34 kt. The v2 audit reports near-zero correlation between internal reliability and known PMW noise (about `3.9e-10`), compared with a substantial positive reported value for v1; PMW noise/inversion therefore represent a v2-specific risk under this synthetic stress protocol.

### 10.5 What the robustness tests establish

These are synthetic, single-modality interventions on one fixed checkpoint/test split. They establish that certain model outputs and diagnostics change under specified transforms, and that PMW perturbation can materially affect this trained model. They do not establish robustness to real satellite sensor failure, arbitrary corruption distributions, different basins, new storm seasons, or future operational feed conditions. Reliability-score sensitivity is not calibration; a correlation or mean drop alone does not make it a calibrated probability of correctness.

## 11. Applications and inference interfaces

### 11.1 `dashboard/`: historical tabular prediction app

`dashboard/app.py` is a Flask app on `127.0.0.1:8501`. It loads normalized tabular training data, saved scikit-learn models and `outputs/model_metrics.json`. Its prediction API accepts numeric features (latitude, longitude, wind/pressure and derived motion/change features) and returns wind, a category, and a 12-hour predicted position. It also exposes storm history. This is model-backed inference for the earlier tabular workflow, not image RMPS inference. The README describes it as a research baseline, not an operational forecast.

### 11.2 `dashboard_rmps/`: static showcase

`dashboard_rmps/build_data.py` reads RMPS metrics, history CSVs, per-frame test predictions and docs, and writes JSON only into `dashboard_rmps/data/`. The static browser UI presents project overview, metrics, prediction traces, stress results, training curves, methodology and limitations. It does not import checkpoints, execute RMPS inference, or train. Its values are serialized from existing files and carry source paths in the export data. Verification manifests record project-file hashes before/after dashboard construction.

### 11.3 `rmps_live/`: Flask/PyTorch inference frontend

`rmps_live/app.py` exposes:

| Route | Function |
|---|---|
| `GET /` | Serves the frontend page. |
| `GET /api/models` | Lists the three registered model IDs. |
| `GET /api/test_samples?split=validation\|test&limit=...` | Lists sequence-window samples; route rejects other splits. |
| `GET /api/degradation_ops` | Lists supported degradation names and modalities. |
| `POST /api/predict/test_sample` | Runs a saved validation/test window through the selected model and returns prediction plus ground-truth display metadata. |
| `POST /api/predict/upload` | Accepts `.npz`, validates/preprocesses it, and returns prediction and warnings. |
| `POST /api/degrade/test_sample` | Runs clean and degraded inference side-by-side for a selected op and modality. |

The local server binds to `127.0.0.1:8600`, debug disabled, with a 64 MiB request limit. The inference registry maps each model ID to a config and `best.pt`. Config is parsed; for DenseNet, pretrained initialization is disabled when constructing the architecture, then every tensor is strictly overwritten by the checkpoint via `load_state_dict(strict=True)`. Checkpoints load once and are cached in memory. Device selection is CUDA if available, otherwise CPU. Model execution uses `torch.inference_mode()`.

Held-out sample access is supported in code: `NIOSequenceDataset` builds windows from the existing chronological split, the API accepts only `test` or `validation`, and persisted `predictions_test.csv` files contain real evaluation rows. Ground-truth labels are returned as display metadata by the sample route; only `x`, `valid`, `status`, `cov201`, and `avail` are passed into the model.

The upload format is one `.npz` with required arrays: `images (8,128,128,4)` floating input, `valid_mask` same shape boolean/0-1, `channel_status (8,4)` integer in `{0,1,2,3}`, and `valid_fraction_201 (8,4)` finite in `[0,1]`. Extra keys are ignored. The server converts NHWC to channel-first, applies the same constant-channel policy and training-split normalization as the dataset, zeroes invalid standardized values while preserving masks, and warns if the whole sequence/final frame has no usable modality. It does not infer labels or impute a missing channel.

The serialized prediction fields are `vmax_now_kt`, `vmax_now_sigma_kt`, `vmax_plus24h_kt`, `vmax_plus24h_sigma_kt`, `ri_24h_probability`, `reliability_by_modality`, `fusion_weight_by_modality`, `availability_by_modality`, `reconstructed_by_modality`, and `fused_ok_last_frame`. For test samples, `ground_truth` metadata is also returned. Upload predictions include preprocessing warnings. Degradation route returns `clean`, `degraded`, `applied`, `op`, and `modality` in addition to metadata. Intensity means and sigmas are converted from standardized units to knots using train Vmax mean/std; the RI logit is sigmoid-transformed.

`rmps_live/verify.py` describes checks intended to load each checkpoint, run a real held-out sample, compare direct-dataset and a real-sample `.npz` round trip within `1e-3` knots, reject malformed uploads, run one degradation, and compare hashes of protected inputs/checkpoints before and after. The script itself creates temporary synthetic malformed arrays for rejection tests, but it does not create mock inference results; its valid upload sample is exported from a real held-out window. No saved stdout/report proving this script was run was found. This documentation did not run it. Therefore endpoint behavior is code-inspected; execution status remains **not independently verified in this task**.

### 11.4 Comparison of the three interfaces

| Interface | Input and output | Does it execute RMPS image inference? |
|---|---|---|
| `dashboard/` | Manual tabular track/intensity features; scikit-learn wind/category/position predictions and historical views. | No. Runs separate tabular models. |
| `dashboard_rmps/` | Static JSON export of existing RMPS runs; charts/tables/prediction examples. | No. Presentation only; no checkpoints loaded. |
| `rmps_live/` | Held-out sequence selection or custom four-array `.npz`; intensity/RI/reliability/fusion outputs and optional degradation comparison. | Yes, according to implementation code. The verification script exists, but no persisted run result was located in this inspection. |

## 12. Technical patent-alignment matrix

Statuses below describe technical correspondence against the final application and implementation evidence. They are not legal conclusions.

| Patent requirement | Intended function | Actual implementation | Status | Evidence | Remaining work |
|---|---|---|---|---|---|
| IR imagery | Infrared modality encoder and fusion contribution | TCIR ch 0, independent encoder | Implemented | `modalities.py`, channel mapping audit, TCIR preparation report | Validate on larger independent datasets/seasons. |
| WV imagery | Water-vapor modality encoder and fusion contribution | TCIR ch 1, independent encoder | Implemented | Same sources as above | Validate modality utility and transfer. |
| Microwave observations | Microwave modality contributes to joint representation | TCIR ch 3 PMW-derived rain-rate product, not raw brightness temperature | Modified | `CHANNEL_MAPPING_VERIFICATION.md`; TCIR IO inspection | Integrate documented raw microwave radiance/brightness-temperature observations if that is the intended modality. |
| SST | Environmental ocean-state input | No SST variable or channel | Not implemented | Four-channel input schema; no SST in dataset | Obtain, match, validate and add SST data/encoder/quality handling. |
| Atmospheric wind/environmental fields | Physical context such as shear/moisture/atmospheric state | No distinct environmental tensor | Not implemented | Data inventory and final patent audit | Add aligned environmental fields and define units/missingness/physical consistency. |
| Fourth prototype observation | Additional satellite/environmental channel | Ch 2 VIS, a daylight-dependent visible-reflectance observation; not environmental data | Modified | Verified channel mapping and status report | Keep semantics explicit; do not present VIS as SST or atmospheric fields. |
| Modality-specific encoding | `z_m=E_m(x_m)` independently | Four independent SmallCNN or DenseNet encoders | Implemented | `stages.py`, `encoders_densenet.py` | External evaluation and further modality coverage. |
| Observation quality | `q_m=Q_m(x_m,a_m)` | Learned image features, coverage, status, masked statistics; no age/geometry/sensor flags | Partially implemented | `ObservationQuality`, dataset schema | Add observed quality/age metadata where available and document unavailable features. |
| Cross-modal consistency | Compare latent representations, optionally physical relationships | Projected cosine/euclidean consistency with learned partner weights; no physical term | Partially implemented | `CrossModalConsistency`; no SST/environment inputs | Add physical consistency only when supported data exists; validate semantic alignment. |
| Dynamic reliability | Per-modality reliability conditioned on latent, quality, disagreement and temporal state | Scalar sigmoid; synthetic pseudo-label supervision; separate reconstruction reliability | Implemented structurally | `ReliabilityEstimator`, `pseudo_labels.py` | Calibrate against measured quality/error evidence; test real faults; prevent saturation. |
| Fusion conditioned on reliability | Modality contribution varies with reliability | MLP receives reliability as an input; active normalized mode does not enforce monotone decrease | Partially implemented; measured mismatch for IR | Final patent audit and Experiment 3 per-frame CSV | Enforce/validate intended directional relationship and log raw scores. |
| Normalized fusion | `ŵ=w/Σw`; weighted latent sum | Implemented; trained mode | Implemented | `AdaptiveFusion`; sum-to-one audit | None for equation; investigate behavioral coupling. |
| Multiplicative/softmax alternatives | Alternative reliability-coupled fusion formulas | Both branches exist in code but are not active in trained configs | Partially implemented | `AdaptiveFusion`, final alignment audit | Evaluate with approved training/evaluation and verify claim-directed behavior. |
| Missing-modality latent reconstruction | Recover latent rather than treating missing observation as real zeros | MLP reconstructs missing latent from other latents, quality, previous state; no image reconstruction | Implemented | `LatentReconstruction`; `RMPSModel.step` | Broaden natural missing cases and evaluate reconstruction usefulness across modalities. |
| Temporal modeling | Track sequence evolution | 64-unit GRU, zero initial state, 8-frame inputs; optional dt disabled | Implemented | `TemporalState`, configs | Explore longer context and explicit elapsed-time use. |
| Temporal reliability | Account for temporal consistency/staleness | No separate temporal reliability head or explicit age decay in trained model | Not implemented | `use_age=false`; no per-channel acquisition times | Add per-modality time metadata and temporal reliability if source supports it. |
| Intensity and RI prediction | Current/future intensity and RI risk | Current Vmax, +24h Vmax, RI logit | Implemented | model heads and saved metrics/predictions | Improve RI classification and longer-horizon validation. |
| Uncertainty | Quantify predictive uncertainty | Gaussian log variance for both intensity outputs | Implemented | `head_logvar`, Gaussian NLL, sigma metrics | Assess calibration on larger independent data. |
| Track forecast output | Predict future cyclone position/track | `track_head=false`; model raises `NotImplementedError` if enabled | Not implemented | `config.py`, `RMPSModel.__init__` | Add position/track head, labels, objective and evaluation if required. |
| Controlled degradation training | Learn under missing/noisy/corrupted modalities | Eight synthetic operations; one modality per sample; p=0.5 | Implemented | `degradation.py`, configs, `training.py` | Expand validation to ops omitted by the standard stress table and real sensor cases. |
| Reliability pseudo-labels | Train reliability when true labels unavailable | Exponential pseudo-label from prediction shift and disagreement increase | Modified proxy | `pseudo_labels.py` | Obtain quality/confidence target or demonstrate useful calibration without overclaiming. |
| Spatial reliability | Pixel/region reliability map | No spatial reliability map; quality has spatial conv features but reliability output is scalar | Not implemented | No spatial reliability tensor in model outputs | Add spatial reliability only with a defined target and validated use case. |
| Graph-based consistency | Model interactions among modality nodes | No graph neural network/node graph implementation | Not implemented | Source inventory of RMPS model/stages | Optional future design if justified. |

## 13. Limitations and unresolved evidence

### 13.1 Scientific and data limitations

- Only 75 TCIR NIO storms are represented; the test is 10 storms over two seasons. One intense storm can materially move aggregate error.
- The data are NIO-focused and do not establish transfer to other basins or satellite systems.
- Test test set has only 17 RI-positive frames, all in two Arabian Sea storms; the Bay of Bengal test portion has no RI positives. RI ROC-AUC is unstable and F1 at 0.5 is zero in all three headline runs.
- The chronological training split has few high-intensity examples; SmallCNN audit shows large high-intensity underestimation. DenseNet improvements do not remove the limited-tail-data problem.
- The SmallCNN +24-hour R² is negative. DenseNet v1/v2 have positive but modest +24h R² on this split, and no outside validation is supplied.
- Labels are JTWC/TCIR best-track estimates, not independent direct measurements; they differ systematically from IMD operational winds.
- PMW is a derived rain-rate product, not raw microwave observations. VIS is not environmental data and is structurally unavailable/constant at night. SST and environmental fields are absent.
- Per-modality acquisition age, viewing geometry, contamination/sensor flags and hardware status are unavailable. Quality estimation therefore uses only image content, coverage and status.
- Only one random seed is reported for each main configuration; no cross-seed confidence interval is available.
- Synthetic degradation is not a substitute for real sensor faults. Some operation types are not represented in the standard training-script stress metrics.
- Reliability scores can saturate near one on clean inputs and are trained from proxy labels. Formal calibration to true sensor confidence is unverified.
- Experiment 3 does not store raw pre-normalization fusion scores, so the exact source of IR normalized-weight increase cannot be decomposed from saved values.
- Experiment 3’s “test frames 10” metadata conflicts with 434-frame tables and 10,416 per-frame rows; extrapolation results above severity 1.0 are not populated/verified.

### 13.2 Engineering and interface limitations

- DenseNet Stage B has implementation and smoke-test evidence but no trained/evaluated Stage B checkpoint.
- `rmps_live` supports one fixed sequence length of eight and one 24-hour horizon, with four modalities only.
- A recorded endpoint verification run was not located; this document did not execute the Flask app or `verify.py`.
- Root dependency files do not provide a fully pinned RMPS environment; the smoke-test torchvision build label should be reconciled with CUDA runtime details.
- The current inference checkpoint path uses `torch.load(..., weights_only=False)` and strict state loading. The weights are local project artifacts; no external checkpoint behavior was assessed here.
- The three interfaces serve different purposes. Only `rmps_live` routes through the RMPS model. The static showcase must not be interpreted as live inference.
- Git history captures only one commit while much of the workspace is untracked; repository history is insufficient to reconstruct all file changes by itself.

### 13.3 Conflicts and facts not verified

- The local image corpus may be described historically as a Kaggle dataset, but the repository’s pixel-level provenance evidence points to a re-saved TCIR ATLN/EPAC/WPAC subset. The exact Kaggle listing and acquisition chain are not established by inspected files.
- The patent DOCX contains no stable page markers in the text extraction used by the audit. The final audit quotes section headings rather than inventing page references.
- Python version is not recorded consistently in the full-run manifests. CUDA torch version and GPU model are recorded. A separate smoke-test report records torchvision as `0.21.0+cpu`, which is retained as a noted environment inconsistency.
- The original project README describes older pipeline phases and can be stale relative to late-2026 RMPS experiments; run configs and run directories are authoritative for what was trained.
- `rmps_live/verify.py` says what it will check, not proof that checks have passed. No saved output establishes its execution in the reviewed tree.

## 14. Future scope

### A. Scientific and technical future scope

1. Integrate time-matched SST and atmospheric/environmental fields with source provenance, units, spatial/temporal alignment, missingness masks, and a clear physical-consistency objective.
2. Add better microwave data if the intended input is raw microwave observation rather than the current rain-rate proxy; retain the existing PMW product as a separately named channel if useful.
3. Improve temporal modeling with longer sequences, explicit elapsed-time features, and temporal reliability/staleness handling once per-modality acquisition times are available.
4. Evaluate longer forecast horizons with exact label alignment and sufficient storm counts; compare against persistence and climatology baselines.
5. Improve RI prediction: class imbalance strategy, threshold selection on validation only, probability calibration, event-level evaluation, and more positive storms.
6. Evaluate reliability calibration using a defensible target or task-linked correctness measure; save per-frame clean/degraded reliability, raw and normalized weights, and error pairs.
7. Run multiple independent training seeds and report variability; preserve the fixed final test for a single prespecified evaluation.
8. Validate on later seasons, additional basins, other satellite platforms, and independent datasets. Report transfer separately from within-source evaluation.
9. Expand robustness tests to all eight implemented operations and representative real corruption/missingness patterns; measure storms rather than treating all frames as independent.
10. Improve latent reconstruction evaluation by holding out each modality on natural and synthetic cases and comparing reconstruction against the observed latent where ground truth is available.
11. Evaluate DenseNet Stage B only as a separately configured, clearly logged experiment; compare parameter/compute tradeoffs against Stage A and SmallCNN.
12. Reconcile experiment metadata and package versions; pin the tested environment before future reproductions.

### B. Remaining patent-alignment work

Concrete tasks are listed in §15. The status matrix in §12 remains the evidence-based state of the inspected implementation; all items below are proposed work, not completed features.

## 15. Remaining patent-alignment work

| Priority | Gap | Concrete work needed |
|---|---|---|
| **Critical** | Environmental/SST modalities are missing; VIS does not fill that role. | Source and validate time-aligned SST, atmospheric wind/shear, and environmental fields; add separate modality encoders and missingness/quality handling; update the input contract and evaluate data coverage. |
| **Critical** | Final application describes fusion weights decreasing with reliability; normalized active model violates that behavior for IR in the saved sweep. | Define the exact tested quantity (raw `w`, normalized `ŵ`, or effective coefficient); log raw scores; add a monotonic/coupled fusion constraint or compare allowed multiplicative/softmax alternatives; test across all modalities and degradation levels. |
| **High** | PMW rain-rate is only an approximation to generic “microwave observations.” | Integrate documented raw microwave observations if available, or continue explicitly naming PMW rain-rate and define its role relative to the final application. |
| **High** | Observation-age and sensor/geometry quality inputs are unavailable. | Obtain per-modality observation timestamps, coverage/geometry, sensor/acquisition flags and quality metadata; validate their semantics; add Q/R features only where measured. |
| **High** | Track output is absent; temporal-reliability output is absent. | Add forecast position/track labels, an explicit track loss and metrics; add temporal reliability only with supported temporal observations and evaluation targets. |
| **High** | Reliability is pseudo-label trained and uncalibrated. | Design reliability validation using known injected degradation and independent quality/error evidence; report calibration limits; avoid calling proxy scores calibrated confidence absent a target. |
| **High** | RI classification is poor on the test set and underpowered. | Expand positive-event sample count, run event-level evaluation and threshold analysis using validation only, and externally validate. |
| **Medium** | Spatial/graph reliability embodiments are absent. | Decide whether they serve a real project objective; if so, define pixel/region targets or modality graph semantics and compare against scalar reliability. |
| **Medium** | Standard evaluation stress tests five of eight supported operations. | Extend a separate evaluation artifact to include region masking, time shift and frame dropping; keep the original benchmark outputs immutable and identify any new test protocol. |
| **Medium** | Limited seeds and limited external data. | Perform multi-seed and later-season/basin validation, with uncertainty summarized at storm level. |
| **Optional** | DenseNet Stage B and longer temporal encoders are available as code choices but not trained. | Run only as independent, documented experiments with matching data split, compute, checkpoint selection and ablation reports. |

## 16. Project workflows and artifact map

### 16.1 Image RMPS training/evaluation

```text
src/preprocessing/prepare_nio_tcir.py
  → data/processed/nio_tcir/nio_tcir_128.h5
  → data/processed/nio_tcir/nio_tcir_labels.csv
  → outputs/inspection/nio_tcir/*reports.json
  → configs/rmps_*.yaml + src/rmps/*.py
  → outputs/models/rmps/<run>/{best.pt,history.*,metrics.json,predictions_*.csv}
  → outputs/analysis/nio_chrono_v1/* read-only experiment reports
```

### 16.2 Important source-file groups

| File(s) | Role |
|---|---|
| `src/rmps/modalities.py` | Defines four channel keys and axis checks. |
| `src/rmps/layers.py` | MLP, convolution stack, and value+mask helper. |
| `src/rmps/config.py` | Dataclass schemas, defaults, value provenance tags, validation, YAML loader. |
| `src/rmps/dataset.py` | Read-only NIO HDF5/CSV loader; train-stat normalization; windows, masks, targets. |
| `src/rmps/stages.py` | SmallCNN encoders and quality/consistency/reliability/fusion/reconstruction/temporal modules. |
| `src/rmps/encoders_densenet.py` | DenseNet-121 modality encoders and Stage A/B policy. |
| `src/rmps/model.py` | Wires stages frame by frame and constructs prediction heads. |
| `src/rmps/degradation.py`, `pseudo_labels.py` | Synthetic degradation and reliability target construction. |
| `src/rmps/losses.py`, `training.py` | Six objective terms and per-batch clean/degraded loss orchestration. |
| `src/rmps/train.py` | Main training, validation/test prediction, checkpoint selection, metrics and five-op stress evaluation. |
| `src/rmps/export_onnx.py` | Exports selected model to ONNX and compares runtime outputs (existing export only for baseline run). |
| `src/preprocessing/prepare_nio_tcir.py` | Selects/validates NIO TCIR data, masks invalid source pixels, resizes and generates labels/report. |
| `src/preprocessing/tcir_resize_pipeline.py` | Records recovered 201→128 local-set transform. |
| `src/preprocessing/chronological_split.py` | Storm-disjoint chronological split builder. |
| `src/preprocessing/missing_channel_masks.py` | Original-set missing-channel classification and spatial masks. |
| `src/preprocessing/normalize_sources.py`, `compare_sources.py`, `merge_sources.py`, `prepare_training.py`, `integrate_adt.py` | Earlier tabular IMD/IBTrACS/ADT processing and training-table preparation. |
| `src/models/train_models.py` | Scikit-learn baseline trainer; distinct from RMPS. |
| `rmps_live/app.py`, `inference.py`, `verify.py` | Live inference routes, shared model/data load and preprocessing, and verification procedure. |
| `dashboard_rmps/build_data.py` | Read-only export of existing RMPS run artifacts to static JSON. |
| `dashboard/app.py` | Flask interface to tabular models. |

### 16.3 Evidence files for main runs

Each full run directory contains its best checkpoint, `rmps_config.yaml`, `train_config.json`, `history.csv`, `history.json`, `metrics.json`, and validation/test prediction CSVs. The SmallCNN run also contains an ONNX export and later per-frame stress output. DenseNet v1/v2 reports document Stage A results and state no Stage B training. Main numerical evidence for this document comes from those artifacts and the specific analyses listed in §18.

## 17. Glossary

| Term | Meaning in this project |
|---|---|
| ADT-HURSAT | Advanced Dvorak Technique intensity record associated with HURSAT satellite imagery; the repository uses it as a matching/intensity history source, not as the model’s image tensor. |
| Availability (`avail`) | Boolean indicating that a modality has valid pixels and is not status 2 or status 3 under the active policy. |
| Best track | Post-event/operationally curated storm positions and intensities used as targets/reference labels. |
| `cov201` | Valid-pixel fraction measured on the source 201×201 grid before resizing. |
| Cross-modal disagreement (`d`) | A learned weighted aggregate of `1 - similarity` between projected latents of observed modalities. |
| DenseNet Stage A | Frozen pretrained DenseNet feature backbone with trainable projection and downstream RMPS network. |
| DenseNet Stage B | Optional code path that also fine-tunes DenseNet denseblock4 and norm5; not trained in the reported full experiments. |
| Fusion weight (`w`, `ŵ`) | `w` is the raw positive modality score; `ŵ` is its normalized share in the active normalized mode. They are not interchangeable. |
| `h_t` | GRU hidden state representing sequence context through time. |
| `latent_dim` | Width of each modality embedding and fused vector; 64 in all main configs. |
| PMW | Channel described as passive-microwave-derived rain rate; not raw microwave brightness temperature. |
| RI | Rapid intensification; this project labels an event as Vmax increase ≥30 kt in 24 hours when exact paired observations exist. |
| Reliability (`r_m`) | Learned per-modality scalar score in [0,1], trained against synthetic-degradation pseudo-labels. |
| Reconstruction reliability (`r*_m`) | Separate confidence head for a modality’s inferred missing latent. |
| Status | Per-channel data state: 0 ok, 1 partial, 2 unavailable, 3 constant. |
| TCIR | Tropical Cyclone Image-based dataset family; local reports establish the inspected image lineage and channel index mapping. |
| VIS | Visible reflectance channel; it is daylight-dependent and is not an environmental field. |
| Vmax | Maximum sustained wind speed, in knots; TCIR/JTWC target convention in RMPS. |

## 18. Evidence index

### 18.1 Core implementation and configuration

- `src/rmps/config.py`
- `src/rmps/dataset.py`
- `src/rmps/model.py`
- `src/rmps/stages.py`
- `src/rmps/encoders_densenet.py`
- `src/rmps/layers.py`
- `src/rmps/losses.py`
- `src/rmps/training.py`
- `src/rmps/degradation.py`
- `src/rmps/pseudo_labels.py`
- `src/rmps/train.py`
- `src/rmps/export_onnx.py`
- `configs/rmps_default.yaml`
- `configs/rmps_densenet121.yaml`
- `configs/rmps_densenet121_v2.yaml`

### 18.2 Data and architecture reports

- `docs/FINAL_DATA_PREPARATION_REPORT.md`
- `docs/CHANNEL_MAPPING_VERIFICATION.md`
- `docs/TCIR_LOCAL_PROVENANCE.md`
- `docs/TCIR_IO_DATASET_INSPECTION.md`
- `docs/TCIR_IO_PATENT_COMPATIBILITY.md`
- `docs/NIO_DATASET_COVERAGE.md`
- `docs/NIO_STORM_MATCHING_REPORT.md`
- `docs/NIO_EVALUATION_SPLIT.md`
- `docs/RMPS_IMPLEMENTATION_NOTES.md`
- `docs/PATENT_IMPLEMENTATION_PLAN.md`
- `docs/CYCLONE_DATASET_INSPECTION.md`
- `docs/CYCLONE_DATASET_VALIDATION.md`

### 18.3 Metrics and experiment reports

- `outputs/models/rmps/nio_chrono_v1/metrics.json`
- `outputs/models/rmps/nio_chrono_v1/train_config.json`
- `outputs/models/rmps/nio_chrono_v1/predictions_test.csv`
- `outputs/models/rmps/nio_densenet121_v1/metrics.json`
- `outputs/models/rmps/nio_densenet121_v1/train_config.json`
- `outputs/models/rmps/nio_densenet121_v2/metrics.json`
- `outputs/models/rmps/nio_densenet121_v2/train_config.json`
- `docs/NIO_EXPERIMENT_RESULTS.md`
- `docs/EXPERIMENT_01_RELIABILITY_AUDIT.md`
- `docs/DENSENET121_STAGE_A_POST_TRAINING_AUDIT.md`
- `docs/DENSENET121_V2_POST_TRAINING_AUDIT.md`
- `outputs/analysis/nio_chrono_v1/validation_report.md`
- `outputs/analysis/nio_chrono_v1/experiment02_reliability_audit/experiment02_report.md`
- `outputs/analysis/nio_chrono_v1/experiment03_magnitude_sweep/experiment03_report.md`
- `outputs/analysis/nio_chrono_v1/experiment03_magnitude_sweep/FINAL_PATENT_ALIGNMENT_AUDIT.md`
- `outputs/analysis/nio_chrono_v1/experiment03_magnitude_sweep/IR_RELIABILITY_FUSION_ROOT_CAUSE_REPORT.md`

### 18.4 Frontends and run artifacts

- `rmps_live/app.py`, `rmps_live/inference.py`, `rmps_live/UPLOAD_FORMAT.md`, `rmps_live/verify.py`
- `dashboard/app.py`, `dashboard/templates/`, `dashboard/static/`
- `dashboard_rmps/README.md`, `dashboard_rmps/build_data.py`, `dashboard_rmps/data/`, `dashboard_rmps/_verification/`
- `outputs/inspection/nio_tcir/nio_tcir_preparation_report.json`
- `outputs/inspection/nio_tcir/chronological_split_report.json`
- `outputs/analysis/nio_chrono_v1/experiment03_magnitude_sweep/experiment03_per_frame_results.csv`
- `outputs/models/rmps/nio_chrono_v1/stress_frames/per_frame_stress_audit.csv`

---

**End of technical documentation.** Metrics and experimental findings above are historical saved results, not new inference or training output. The work recorded here created this Markdown file and its DOCX companion only; no source code, configurations, datasets, checkpoints, dashboards, or existing experiment reports were intentionally modified.