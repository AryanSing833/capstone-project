# Reliability-Aware Multimodal System for Tropical Cyclone Intensity Prediction (RMPS)

## A Semi-Finished Research Paper for the B.Tech Capstone Project

**Lovely Professional University (LPU)**  
Phagwara, Punjab, India

### Submitted by

| Student | Registration number |
|---|---|
| Aryan Singh | 12313583 |
| Akshat Kumar | 12313644 |
| Kailash Agarwal | 12315834 |
| Kunal Awsthi | 12318213 |
| Ayushman Battacharaya | 12313805 |
| Ritika Kaushik | 12314523 |

**Department:** [Department name to be confirmed]  
**Programme:** [Programme name to be confirmed]  
**Project supervisor:** [Supervisor name to be confirmed]  
**Academic session:** [Academic session to be confirmed]  
**Submission date:** [To be confirmed]

> **Project status:** Semi-finished research work. This paper records implemented code and saved experimental evidence available in the repository. It does not claim that every proposed patent component is complete, that the model is operationally ready, or that results have been independently reproduced for this paper.

## Contents

1. Abstract  
2. Introduction  
3. Problem Statement and Objectives  
4. Proposed RMPS Architecture  
5. Dataset Description and Preprocessing  
6. Mathematical Formulation of RMPS  
7. Model Implementation  
8. Experimental Setup  
9. Experimental Results  
10. Reliability and Robustness Evaluation  
11. Patent Alignment and Current Implementation Status  
12. Current Limitations  
13. Work Completed and Future Work  
14. Conclusion  
15. References

\newpage

## Abstract

Tropical cyclones are rotating storms that can produce destructive winds, heavy rainfall, storm surge, and coastal flooding. Estimating their intensity in time can support warning and preparedness decisions. Satellite imagery is useful because it provides repeated observations over ocean areas where direct measurements are limited. However, a satellite channel may be missing, noisy, partly covered, or less useful at a particular time. This project studies a Reliability-Aware Multimodal System for tropical-cyclone intensity prediction (RMPS), which learns separate representations from four satellite image channels, estimates observation quality and reliability, combines channel features, and models a sequence of observations. The implementation uses a prepared North Indian Ocean subset of the Tropical Cyclone Image-based dataset (TCIR): 3,205 frames from 75 storms, resized to 128 × 128. Each model input sequence contains eight ordered frames. A storm-disjoint chronological split contains 2,194 training, 577 validation, and 434 test frames. Three saved models were evaluated: a SmallCNN baseline and two DenseNet-121 Stage A models. The best current-intensity result is from DenseNet v2, with a test mean absolute error (MAE) of 7.91 kt and root mean squared error (RMSE) of 12.73 kt. DenseNet v1 has a better +24-hour MAE and rapid-intensification (RI) ROC-AUC than v2. Reliability audits show that clean reliability scores are strongly saturated and that reliability changes do not consistently correspond to fusion-weight changes. The work therefore demonstrates a functioning research prototype, while environmental inputs, track prediction, temporal reliability, calibration, and broader validation remain future work.

**Keywords:** tropical cyclone, satellite imagery, multimodal learning, reliability estimation, adaptive fusion, DenseNet-121, North Indian Ocean

## 1. Introduction

A tropical cyclone is an organized rotating storm that forms over warm ocean water. Its hazards can include strong winds, heavy rain, storm surge, and flooding. The term “intensity” in this paper mainly refers to the storm’s maximum sustained wind speed, denoted by Vmax and measured in knots (kt). Forecasts of intensity change can help agencies decide when to issue or update warnings. Cyclone intensity is difficult to estimate because storms evolve over time and direct measurements over the ocean are sparse.

Satellites provide repeated views of storms over large ocean regions. Infrared (IR) images show cloud-top temperature and structure. Water-vapour (WV) images show features related to upper-atmosphere moisture. Visible (VIS) images show reflected sunlight, but are limited at night. Passive microwave imagery can reveal information about precipitation and storm structure through cloud cover. Satellite-based methods, including the Dvorak technique, have long been used for estimating cyclone intensity [4]. Machine-learning systems can learn patterns in these images, but their outputs depend on the quality and coverage of the input observations.

A model that always treats each input channel as equally informative can be affected when a channel is unavailable or corrupted. A missing channel may contain no pixels. A noisy channel may contain values but provide misleading evidence. In this project, a **modality** means one type of observation, such as IR or WV. **Multimodal learning** means learning from more than one type of observation and combining them [7]. A reliability-aware system tries to estimate how useful each available modality is for the prediction.

RMPS was proposed to combine independent image encoders with observation quality, cross-modal comparison, reliability estimation, adaptive fusion, missing-feature reconstruction, and temporal modelling. The existing system implements many of these computational stages, but the available dataset contains only four satellite channels and does not include the separate SST or atmospheric-environmental variables described in the project’s patent application. The paper distinguishes the intended architecture from the trained implementation and reports saved results without presenting the project as complete.

### 1.1 Research contribution in the current project stage

The current contribution is an implemented image-based research pipeline that: (i) prepares a storm-disjoint NIO dataset; (ii) trains SmallCNN and DenseNet-121 Stage A variants; (iii) predicts current and +24-hour Vmax and RI probability; and (iv) records per-modality reliability and normalized fusion diagnostics under clean and synthetic degraded inputs. The contribution is experimental and project-specific. It is not a new operational forecast system, and the saved evaluation covers one fixed test split.

## 2. Problem Statement and Objectives

### 2.1 Problem statement

Given a time-ordered sequence of satellite observations from a tropical cyclone, estimate the current maximum sustained wind speed, its value 24 hours later, and the probability of rapid intensification, while allowing image channels to be partially available or degraded. The project also seeks to represent uncertainty and diagnose how the model uses each channel. The current model’s input is limited to four TCIR image modalities—IR, WV, VIS, and PMW-derived rain rate—and does not include explicit SST or atmospheric-wind/environmental tensors.

### 2.2 Objectives and implementation status

| Objective | Current status |
|---|---|
| Process multiple satellite image modalities | Implemented for IR, WV, VIS, and PMW rain rate. |
| Extract features from each modality | Implemented with independent SmallCNN and DenseNet encoders. |
| Estimate observation quality | Partially implemented using image features, coverage, channel status, and masked statistics; observation age is disabled. |
| Compare information across modalities | Implemented using projected latent cosine similarity and disagreement. This is feature-space comparison, not physical atmospheric consistency. |
| Estimate modality reliability | Structurally implemented as a learned scalar; formal real-world calibration is not established. |
| Combine available modalities adaptively | Implemented using learned positive fusion scores and normalized weights. Monotonic reliability-to-weight behaviour is not guaranteed. |
| Handle missing modalities with reconstruction | Implemented in latent space when at least one other modality is available. It does not reconstruct satellite pixels. |
| Model cyclone change over time | Implemented using a 64-unit GRU over eight observations. A separate temporal-reliability head is absent. |
| Predict current and future intensity | Implemented for current Vmax and +24-hour Vmax. |
| Estimate RI probability and prediction uncertainty | Implemented as an RI logit and Gaussian-style intensity log variances. RI discrimination remains weak on the fixed test split. |

## 3. Proposed RMPS Architecture

### 3.1 Proposed architecture

The project’s reference architecture is described in the patent-application document stored in the repository. Its general processing sequence is:

1. Receive several satellite or environmental observations at each time step.
2. Screen invalid values, preserve masks, and prepare the observations for modelling.
3. Encode each modality independently into a feature vector.
4. Estimate the quality of each modality using image and metadata evidence.
5. Compare representations from modalities that are simultaneously available.
6. Estimate modality reliability from its feature, quality, disagreement, and temporal context.
7. Select modality weights and combine the feature representations.
8. Estimate missing feature representations from the available modalities.
9. Update a temporal state over a sequence of observations.
10. Produce intensity, RI, uncertainty, and potentially track-related outputs.

The complete patent proposal also discusses SST and atmospheric/environmental observations, temporal reliability, and optional spatial or graph-based components. The current trained data and model do not provide all of these inputs or outputs.

### 3.2 Implemented architecture

The trained implementation uses four image channels, a 64-dimensional latent representation per channel, a quality vector, cross-modal feature disagreement, scalar reliability, normalized fusion, optional latent reconstruction, a GRU, and prediction heads for current Vmax, +24-hour Vmax, uncertainty, and RI probability. The runtime computes latent reconstruction before the fusion operation when a modality is missing, so the reconstructed feature is available for the fused representation.

**Figure 1. Verified data flow of the current trained RMPS implementation**

```text
Eight ordered frames, each with IR / WV / VIS / PMW
                         │
            Value images + validity masks
                         │
        Four independent modality encoders
                         │
          Four latent vectors z_m (64-D)
             ┌───────────┼───────────┐
             │           │           │
          Quality    Consistency  Availability
             └───────────┼───────────┘
                         │
                Reliability r_m
                         │
       Reconstruct missing latent if possible
                         │
        Learned scores → normalized weights
                         │
               Fused vector z_F (64-D)
                         │
                 64-unit GRU state
          ┌──────────────┼─────────────┐
          │              │             │
      Current Vmax     +24h Vmax    RI probability
      + uncertainty    + uncertainty
```

*The diagram describes the implemented image model. SST, atmospheric fields, track prediction, spatial reliability maps, and graph-based consistency are not shown because they are not implemented in the trained runs.*

## 4. Dataset Description and Preprocessing

### 4.1 Numerical data

The project includes two related but distinct uses of numerical cyclone records. The earlier tabular workflow processes IMD best-track data and IBTrACS data for the North Indian Ocean. Best-track records contain cyclone identifiers, timestamps, positions, wind estimates, pressure, and related fields. The source preparation code reads and normalizes the records, standardizes field names and types, filters the IBTrACS source to the NI basin, and compares or merges agency values while retaining source information. Timestamps are parsed into a common time representation; positions are numerical latitude and longitude; wind and pressure are kept as numerical measurements with source/imputation flags where available.

The leakage-aware tabular training extract is `outputs/processed/ibtracs_training_2010_onward.csv`. The README states that it uses 2010 onward and excludes rows whose wind or pressure depends on interpolation. The extract maps the processed analysis fields to the input schema used by `src/models/train_models.py`. The saved scikit-learn baselines use eight model features: latitude, longitude, current wind, current pressure, six-hour wind change, six-hour pressure change, translation speed, and movement direction. The baseline trainer generates change and motion features from ordered track rows, fits intensity models at 6-, 12-, and 24-hour horizons, and also trains category and 12-hour path baselines.

These tabular records are a separate baseline workflow. They are not appended as extra channels to the image RMPS model. The repository does not establish that every numerical record was matched to a satellite image. The fact that a track dataset and an image dataset both appear in the project does not mean their rows are one-to-one paired.

IBTrACS is an international archive that combines best-track information from multiple agencies [1], [2]. IMD best-track records provide a separate agency source. The project preserves different source values rather than assuming that they are identical. ADT-HURSAT material is also present for track/time/intensity comparison and matching, but the tabular model training README says ADT-derived features were not included as baseline inputs.

### 4.2 Original HDF5 image dataset

HDF5 (Hierarchical Data Format version 5) is a container that can store large arrays and metadata in named datasets. The original local image file, `Cyclone_Images.h5`, was inspected as an HDF5 array with shape `(21076, 128, 128, 4)` and float32 storage. The accompanying `Cyclone_Labels h5.npy` is an object array with eight columns but without a self-describing header. Repository provenance reports match the local image rows to TCIR Atlantic, East Pacific, and West Pacific records. Project materials have referred to this collection as the original Kaggle data, but the exact Kaggle listing and acquisition chain are not retained in the inspected repository; this paper therefore does not treat that external origin as verified.

An exact duplicate inspection found that rows 10,538–21,075 repeat rows 0–10,537 as image-label pairs. After retaining one copy of each pair, 10,538 unique samples remain. Eleven retained samples have a broken fourth-channel image and are marked unavailable by the project’s channel-mask analysis. This local dataset is geographically distinct from the final NIO TCIR subset used for the RMPS runs. Its values were stored as 0–255-like per-frame/channel scaled data, so they are not directly interchangeable with the physical-unit NIO preparation. The statistics above describe only this original local image set and are not mixed with the NIO statistics below.

### 4.3 Final NIO TCIR image dataset

The three headline RMPS runs use the North Indian Ocean `IO` subset extracted from a TCIR source archive. The source contains IR, WV, VIS, and PMW channels; the local mapping is verified against source records and TCIR documentation [3]. The prepared file `data/processed/nio_tcir/nio_tcir_128.h5` contains 3,205 frames from 75 storms, resized from 201 × 201 to 128 × 128. Among the NIO rows, 3,188 track positions are matched to the project’s track reference within the reported matching procedure; 17 unmatched rows are retained and marked rather than silently removed. This is a project-local matching result, not a claim that every image frame has an independent ground-truth fix from all sources.

The image channels are:

| Index | Channel | Meaning used in this paper |
|---:|---|---|
| 0 | IR | Infrared brightness-temperature image. |
| 1 | WV | Water-vapour brightness-temperature image. |
| 2 | VIS | Visible reflectance; daylight-dependent and sometimes constant/unavailable. |
| 3 | PMW | Passive-microwave-derived rain-rate product; not raw microwave brightness temperature. |

The input has no separate SST, ocean heat-content, wind-shear, atmospheric-wind, or environmental-field tensor. VIS must not be described as an environmental field. The channel called PMW is a rain-rate product and must not be described as raw passive-microwave radiance.

### 4.4 Image and label preprocessing

The NIO preparation screens non-finite and extreme fill values on the source grid, preserves a validity mask, then resizes a full frame using area interpolation from 201 to 200 followed by linear interpolation to 128. NIO values remain in physical units before normalization. At load time, each channel is standardized using statistics calculated from the training split only. Invalid pixels are zeroed after standardization, and their validity mask is supplied separately to the model. Channel status codes are 0 (valid), 1 (partial), 2 (unavailable), and 3 (constant). Under the shipped configuration, status 2 and status 3 channels are treated as unavailable.

The labels are aligned to the HDF5 row order and checked against storm and time metadata. The image model uses current Vmax and a future Vmax target only where a same-storm observation exists exactly 24 hours later; a missing future value is not interpolated. RI is labelled as a wind increase of at least 30 kt over 24 hours when such a pair is available. The training-split Vmax mean and standard deviation used for standardization are approximately 38.66 kt and 20.92 kt.

Each sequence contains eight chronological observations, normally separated by three hours. The sequence builder rejects a window that crosses a storm boundary, split boundary, non-increasing timestamp, or a gap greater than three hours. The trained forecast horizon is 24 hours.

### 4.5 Storm-disjoint chronological split

| Split | Storms | Frames | Calendar years |
|---|---:|---:|---|
| Training | 54 | 2,194 | 2003–2012 |
| Validation | 11 | 577 | 2013–2014 |
| Testing | 10 | 434 | 2015–2016 |
| **Total** | **75** | **3,205** | **2003–2016** |

The split keeps every storm in exactly one partition. This prevents one cyclone’s frames from appearing in both training and test data, which could otherwise make performance appear better because the model had already seen the same storm. The test set has 354 frames with an exact +24-hour target and 17 RI-positive frames across two storms. All 17 RI positives are in two Arabian Sea storms; the test portion from the Bay of Bengal has no RI positives. RI performance is therefore especially uncertain.

## 5. Mathematical Formulation of RMPS

The following equations summarize the implemented computations. Symbols with a subscript `m` refer to one modality; `t` refers to one time step. The formulas describe the implementation at a useful level, while the code contains the exact layer widths and masking details.

### 5.1 Modality-specific encoding

\[
z_m = E_m(x_m)
\]

Here, `x_m` is one channel’s image input and its validity mask, `E_m` is that channel’s encoder, and `z_m` is its learned feature vector. The four encoders are independent, so IR and WV do not share the same encoder weights. The current SmallCNN and DenseNet configurations produce a 64-dimensional feature per modality. **Status: implemented.**

### 5.2 Observation quality estimation

\[
q_m = Q_m(x_m,\; \text{coverage}_m,\; \text{status}_m)
\]

`q_m` is a learned 16-dimensional quality representation. In code, a small convolutional branch extracts image features. Additional inputs include valid-pixel coverage, original-grid coverage, masked mean and standard deviation, and a one-hot representation of channel status. These describe how much usable data exist and some characteristics of the observed image. The project configuration disables observation-age handling, and no per-channel sensor-age field is available in the training data. **Status: partially implemented.**

### 5.3 Cross-modal consistency

\[
c_{ij}=\frac{z_i\cdot z_j}{\|z_i\|\,\|z_j\|},\qquad d_{ij}=1-c_{ij}
\]

The dot product measures whether two feature vectors point in a similar direction. The denominator scales for vector length, so `c_ij` is cosine similarity. Values closer to 1 mean similar directions; values closer to 0 mean less similarity; negative values indicate opposing directions. `d_ij` converts similarity to disagreement. The implementation first projects each latent to 32 dimensions and learns partner weights when aggregating disagreement for a modality. This is a comparison of learned image features. It is not a check of physical consistency between wind shear, SST, moisture, or other environmental variables. **Status: implemented for latent-feature consistency.**

### 5.4 Dynamic reliability estimation

\[
r_m=\sigma\!\left(\operatorname{MLP}([z_m,q_m,d_m,h_{t-1}])\right)
\]

The inputs are the modality feature `z_m`, quality representation `q_m`, its disagreement `d_m`, and the previous temporal state `h_(t−1)`. The MLP is a small neural network. The sigmoid function `σ(a)=1/(1+e^(−a))` maps its result to a value between 0 and 1. The value is the model’s learned reliability score, not a proven probability that a sensor is correct. A separate head estimates reliability for reconstructed latents. Training uses pseudo-labels built from synthetic corruption and prediction/disagreement changes. **Status: structurally implemented; calibration against ground-truth sensor confidence is not established.**

### 5.5 Adaptive fusion

\[
w_m=\operatorname{softplus}\!\left(\operatorname{MLP}([z_m,r_m,d_m,h_{t-1}])\right)
\]

\[
\hat w_m=\frac{w_m}{\sum_{j\in\mathcal U} w_j},\qquad
z_F=\sum_{m\in\mathcal U}\hat w_m z_m
\]

The set `U` contains modalities usable at that time step. Softplus, `log(1+e^a)`, makes each raw score `w_m` positive. Normalization turns the scores into shares `ŵ_m` that add to one. The fused feature `z_F` is the weighted sum of modality features. The active trained configuration uses this normalized mode. Reliability is one input to a flexible MLP; the equation does **not** force a smaller reliability score to always produce a smaller raw score or normalized share. The saved magnitude sweep shows an IR case where reliability decreases while its normalized share rises. **Status: implemented structurally, with a measured behavioural limitation.**

### 5.6 Missing-modality latent reconstruction

\[
\hat z_m=R_m(z_{\text{available}},q,h_{t-1})
\]

If modality `m` is missing but at least one other modality is available, an MLP estimates its latent representation from the observed latent features, availability indicators, quality representations, and prior temporal state. The hat in `ẑ_m` means an estimate. This fills the representation used downstream; it does not recreate the original image or restore measured pixels. **Status: implemented for latent features.**

### 5.7 Temporal modelling

\[
h_t=\operatorname{GRU}(z_F,h_{t-1})
\]

A gated recurrent unit (GRU), a gated form of recurrent neural network, updates a hidden state from the current fused feature and prior state [6]. Gates allow it to retain or replace information as the sequence advances. Here `h_t` summarizes information from the current and earlier observations in the window. The implemented hidden width is 64, and the initial state is zero. Optional elapsed-time input is disabled in the trained configuration. **Status: implemented; a separate temporal-reliability output is not.**

### 5.8 Prediction heads

\[
[\hat V_{\text{now}},\;\hat V_{+24h}]=H_V(h_t),\qquad
P(RI)=\sigma(l_{RI})
\]

The intensity head returns standardized current and +24-hour Vmax estimates. They are converted back to knots using training-split mean and standard deviation. The RI head returns a logit `l_RI`; applying sigmoid converts it to a value between 0 and 1. This RI value is a model score and is not demonstrated to be calibrated. No future-position/track head is enabled in the image RMPS model. **Status: current/future intensity and RI heads implemented; track head not implemented.**

### 5.9 Prediction uncertainty

\[
\sigma=\exp\!\left(\frac{\text{logvar}}{2}\right)
\]

The network predicts log variance (`logvar`). Exponentiating half of it produces a positive standard-deviation estimate in standardized target units. Multiplication by the training-split Vmax standard deviation converts this estimate to knots. This is a model-based uncertainty output; the project does not establish full calibration on an independent large sample. **Status: implemented.**

### 5.10 Combined training loss

\[
\begin{aligned}
L={}&\lambda_{int}L_{intensity}+\lambda_{RI}L_{RI}
+\lambda_{latent}L_{latent}\\
&+\lambda_{cons}L_{consistency}+\lambda_{rel}L_{reliability}
+\lambda_{unc}L_{uncertainty}
\end{aligned}
\]

The model is trained to reduce a weighted sum of six losses. A lambda (`λ`) sets the contribution of one loss term:

| Loss | Simple meaning in the code |
|---|---|
| `L_intensity` | L1 error between predicted and observed standardized current/+24h wind targets, with missing targets masked. |
| `L_RI` | Binary cross-entropy for the RI label. It penalizes incorrect RI logits. |
| `L_latent` | Mean squared difference between a reconstructed latent and its observed latent target, for eligible cases. |
| `L_consistency` | Rewards agreement for clean modality pairs and adds a margin term for disagreements involving a synthetically degraded modality. |
| `L_reliability` | Binary cross-entropy between predicted reliability and a synthetic pseudo-label derived from degradation impact. |
| `L_uncertainty` | Gaussian negative log likelihood using predicted log variance. |

The saved SmallCNN and DenseNet v1 configurations use `lambda_latent=1.0`; DenseNet v2 changes it to `0.05`. Other resolved loss coefficients are unchanged in this pair of runs. This is a one-variable ablation on the saved configuration, not evidence that 0.05 is universally optimal. **Status: all six losses are implemented; the coefficient change was tested in one saved v1/v2 comparison.**

## 6. Model Implementation

### 6.1 SmallCNN baseline

The baseline has four independent modality encoders. Each receives a value plane and a validity-mask plane. Its convolutional widths are `[16, 32, 64, 64]`; the output is globally pooled and projected to 64 values. The full model, including quality, fusion, temporal and output components, contains 530,817 parameters. It serves as the initial RMPS image-model baseline.

### 6.2 DenseNet-121 v1

The DenseNet variant uses four independent torchvision DenseNet-121 feature backbones initialized from ImageNet weights. DenseNet connects each layer to subsequent layers to promote feature reuse [5]. The RGB input stem is adapted to two planes: the value-plane weights are initialized from the mean of the RGB weights and the mask-plane weights are zero initialized. DenseNet produces 1,024 feature values after global pooling, followed by a trainable 1,024-to-64 projection. In Stage A, the pretrained DenseNet features are frozen while the projection and downstream RMPS modules are trained. The model has 28,336,577 parameters. Stage B code exists, but no Stage B training run is reported.

### 6.3 DenseNet-121 v2

DenseNet v2 uses the same Stage A architecture and the same saved data split. Its resolved config changes only the latent reconstruction loss coefficient from 1.0 to 0.05 compared with v1. It also has 28,336,577 parameters. The v2 result improves current Vmax error on the fixed test set but regresses on +24-hour MAE and RI ROC-AUC compared with v1. It is therefore not uniformly superior.

## 7. Experimental Setup

The saved run configurations report AdamW optimization, learning rate `0.001`, weight decay `0.0001`, batch size 16, up to 60 epochs, early-stop patience 12, ReduceLROnPlateau learning-rate reduction with factor 0.5 and patience 4, gradient-norm clipping at 1.0, and random seed `20261127`. Training uses train-storm sequences; validation determines checkpoint selection by current-intensity MAE; test predictions are produced from the best validation checkpoint.

The run manifests identify an NVIDIA GeForce RTX 3050 Laptop GPU and PyTorch `2.6.0+cu124`. A separate DenseNet smoke-test report records `torchvision 0.21.0+cpu`; that package build string should be reconciled if the environment is to be reproduced exactly. This paper reports the saved settings and does not claim to have rerun training.

Evaluation is performed on contiguous sequences from each held-out split. The GRU state begins at zero for each segment, and predictions are causal within that segment. The SmallCNN training run was resumed once, and the optimizer and scheduler were reinitialized because the earlier checkpoint did not include those states. Its total recorded training time is not directly comparable with a single uninterrupted run.

### 7.1 Evaluation metrics

Mean absolute error (MAE) is the average absolute distance between predicted and observed wind speed. It is easy to interpret in knots. Root mean squared error (RMSE) squares errors before averaging and taking a square root, so large errors affect it more. The coefficient of determination (`R²`) compares the model with a constant-mean reference; values closer to 1 indicate a better fit, while a negative value means the model is worse than that reference under the evaluated sample. ROC-AUC measures how well a score ranks positive RI cases above negative cases over thresholds. None of these aggregate metrics alone establishes operational usefulness.

## 8. Experimental Results

### 8.1 Main model comparison

**Table 2. Saved held-out test results**

| Metric | SmallCNN | DenseNet v1 | DenseNet v2 |
|---|---:|---:|---:|
| Current Vmax MAE (kt) | 12.03 | 9.31 | **7.91** |
| Current Vmax RMSE (kt) | 19.39 | 13.67 | **12.73** |
| Current Vmax R² | 0.384 | 0.693 | **0.734** |
| +24h Vmax MAE (kt) | 17.05 | **14.20** | 14.66 |
| +24h Vmax R² | -0.052 | **0.289** | 0.228 |
| RI ROC-AUC | 0.345 | **0.559** | 0.370 |
| RI F1 at threshold 0.5 | 0.000 | 0.000 | 0.000 |
| Number of current-Vmax test frames | 434 | 434 | 434 |
| Number of valid +24h test frames | 354 | 354 | 354 |

The numbers are from saved `metrics.json` files and the related post-training audits. They are research results on one small fixed test split, not real-time forecasts. DenseNet v2 has the best current-intensity MAE and RMSE. DenseNet v1 has the lower +24-hour MAE, the higher +24-hour R², and the higher RI ROC-AUC than v2. All models have zero RI F1 at the default probability threshold of 0.5. The RI AUC values are included for all three runs because the saved baseline metrics report 0.345 for SmallCNN.

**Figure 2. Current-intensity MAE (lower is better)**

```text
SmallCNN       12.03 kt  ████████████████████████
DenseNet v1     9.31 kt  ███████████████████
DenseNet v2     7.91 kt  ████████████████
```

**Figure 3. Current-intensity RMSE (lower is better)**

```text
SmallCNN       19.39 kt  ████████████████████████
DenseNet v1    13.67 kt  █████████████████
DenseNet v2    12.73 kt  ████████████████
```

**Figure 4. +24-hour intensity MAE (lower is better)**

```text
SmallCNN       17.05 kt  ████████████████████████
DenseNet v1    14.20 kt  ████████████████████
DenseNet v2    14.66 kt  █████████████████████
```

**Figure 5. R² comparison (higher is better)**

```text
Current intensity:  SmallCNN 0.384  | DenseNet v1 0.693 | DenseNet v2 0.734
+24-hour intensity: SmallCNN -0.052 | DenseNet v1 0.289 | DenseNet v2 0.228
```

*Figures 2–5 are direct displays of the saved values in Table 2. Bar lengths in Figures 2–4 are scaled proportionally to their respective largest value; the R² values are listed exactly because a negative score requires a clear zero reference. No additional observations or synthetic samples are plotted.*

### 8.2 Interpretation

The DenseNet variants improve current-intensity error relative to the SmallCNN baseline on this split. The v2 ablation is associated with a lower current-intensity MAE, but its +24-hour and RI results are worse than v1. The available experiment changes only one loss coefficient, which helps isolate that configuration difference; however, each architecture/configuration has one reported seed, and the test contains only 10 storms. The results cannot establish that the same ranking will hold for other years, basins, or random seeds.

RI classification needs additional work. The test set has 17 positive frames from two storms, all in the Arabian Sea. The zero F1 at threshold 0.5 and the ROC-AUC values should be interpreted with this event scarcity in mind. Threshold selection, event-level evaluation, and probability calibration would require a larger validation design and additional positive storms.

## 9. Reliability and Robustness Evaluation

The project applies controlled synthetic changes to one modality and measures predictions and internal diagnostics. Supported operations include channel removal, region masking, Gaussian noise, contamination, blur, time shift, frame dropping, and value inversion. The standard saved stress table covers five operations: removal, noise, contamination, blur, and inversion. Stress testing is on the fixed test set, not on real instrument failures.

Experiment 2 reports that 99.7% of clean-input reliability scores exceed 0.95. This means clean reliability is strongly saturated near the upper end, leaving little variation for a clean-case reliability/error analysis. Across 16 modality/operation pairs where reliability-change/fusion-weight-change correlation was defined, 7 (44%) were positive. In some corruption cases reliability and fusion share move in the intended direction; in others, their relationship is weak or reversed. This is observational evidence from one forced-corruption test, not proof of causal behaviour or formal calibration.

A magnitude-sweep report also records a notable IR response: as synthetic-noise severity increases from 0.2 to 1.0, mean IR reliability decreases from 0.9440 to 0.2104, while normalized IR fusion share increases from 0.0635 to 0.1176. This is an example where the observed share does not follow the intended “lower reliability, lower contribution” direction. The report’s metadata has an unresolved conflict: it states 10 test frames in one field while its populated tables and per-frame outputs correspond to 434 test frames; text also mentions severity levels beyond the populated results. This paper reports only the populated levels and identifies the metadata discrepancy rather than silently correcting it.

No continuous ground-truth sensor-confidence labels exist in the training pipeline. Reliability uses pseudo-targets based on synthetic degradation effects and model response. Therefore a score change shows that the mechanism reacts under tested corruptions; it does not establish that, for example, a score of 0.8 means an 80% chance that a sensor is trustworthy. Reliability diagrams or expected calibration error against true confidence cannot be computed from the present data because that target is unavailable.

The earlier SmallCNN stress analysis reports PMW as the channel whose corruption most consistently increases current-intensity MAE, with a clean normalized fusion share near 0.448. This is a finding about the saved baseline and synthetic transformations. It does not show that PMW rain rate is always the most important channel for other storms or models.

## 10. Patent Alignment and Current Implementation Status

The implementation is inspired by the project’s patent-application architecture. The table compares described functions with evidence in the trained code. “Implemented” means a corresponding computational stage exists; it does not imply legal compliance or successful validation of a patent claim.

**Table 3. Technical alignment and remaining work**

| Component | Intended function | Actual implementation | Status | Remaining work |
|---|---|---|---|---|
| Modality-specific encoding | Encode each observation independently | Four independent IR/WV/VIS/PMW encoders | Implemented | Add modalities only with validated data and labels. |
| Observation quality | Use image and metadata quality | Image features, coverage, masked statistics, channel status; age disabled | Partially implemented | Add reliable age/geometry/sensor flags if measured fields become available. |
| Cross-modal consistency | Compare modalities, potentially physical relationships | Projected latent cosine similarity and learned disagreement aggregation | Partially implemented | Current comparison is feature-space only; environmental physical variables are absent. |
| Dynamic reliability | Score per-modality trustworthiness | Sigmoid scalar and separate reconstruction-reliability head; synthetic pseudo-labels | Structurally implemented | Obtain defensible confidence targets and evaluate calibration. |
| Adaptive fusion | Weight features by reliability and context | Learned positive score followed by normalized weights | Implemented with behavioural limitation | Add/test a monotonic constraint or redesign; capture raw and normalized scores. |
| Missing-modality reconstruction | Infer missing modality representation | MLP predicts missing latent from available latent, quality, and prior state | Implemented | Evaluate on broader natural and controlled missingness. |
| Temporal modelling | Learn storm evolution | 64-unit GRU, eight-frame sequences | Implemented | Test longer sequences and elapsed-time input. |
| Temporal reliability | Represent stale or inconsistent timing | No separate temporal reliability head; age feature disabled | Not implemented | Add only when observation times and suitable evaluation are available. |
| Uncertainty | Return predictive uncertainty | Log-variance head and Gaussian NLL | Implemented | Assess calibration with larger independent data. |
| RI prediction | Estimate ≥30 kt / 24h event | Binary logit head | Implemented | Improve event coverage, discrimination, and calibration. |
| Track prediction | Forecast future position/track | No image-model track head | Not implemented | Add track targets, head, loss, and evaluation if required. |
| SST/environmental inputs | Add ocean/environmental state | No SST or distinct environmental field in trained tensor | Not implemented | Source, align, validate, and integrate these observations. |
| Spatial reliability | Estimate per-pixel/region trust | No reliability map; final reliability output is scalar per modality | Not implemented | Define a spatial target and prove its value before adding. |
| Graph-based consistency | Model modality nodes and links | No graph module | Not implemented | Optional research direction; no current implementation. |
| Controlled degradation training | Train with missing/corrupted observations | Eight synthetic operations configured in training | Implemented | Extend evaluation and compare with real sensor-quality cases. |

The patent application additionally describes microwave observations and environmental inputs. The current channel called PMW is a derived rain-rate product, while VIS is a visible-reflectance channel. Neither is a substitute for SST or atmospheric wind/environmental fields. The trained normalized fusion score also does not hard-code a monotonic reliability-to-weight rule, and the IR magnitude sweep supplies a measured counterexample. These are technical gaps and are not legal conclusions about the patent.

## 11. Current Limitations

1. **Small storm sample.** Only 75 storms are available in the prepared NIO dataset, and only 10 storms form the test set. Frame-level rows from the same storm are not independent events.
2. **Few RI events.** Seventeen positive test frames occur in two Arabian Sea storms. This is not enough for a stable estimate of RI performance across storm populations.
3. **Missing environmental observations.** SST and atmospheric/environmental fields described in the proposal are absent from trained inputs. Current cross-modal consistency is learned from imagery rather than physical state variables.
4. **Channel semantics.** PMW is a passive-microwave-derived rain-rate product, and VIS is daylight-dependent. The model’s four channels do not cover all modalities described in the patent document.
5. **Reliability calibration.** Reliability targets are synthetic proxies. Clean reliability exceeds 0.95 for 99.7% of audited rows, and reliability-to-fusion behaviour is inconsistent. The score is not a calibrated sensor confidence.
6. **Forecast performance.** SmallCNN has negative +24h R². DenseNet v1/v2 improve that result, but their split-level evidence needs independent validation. V2’s current-intensity improvement comes with a +24h/RI regression against v1.
7. **No image-model track output.** The image RMPS heads do not forecast future latitude/longitude. This is separate from the earlier tabular 12-hour path baseline.
8. **No Stage B training.** DenseNet Stage B exists in code but has not been trained and evaluated in the reported full experiment.
9. **Synthetic robustness only.** The stress tests do not establish performance under real satellite sensor faults, new satellite systems, or other basins.
10. **Experiment metadata.** The magnitude-sweep report has a conflict between a 10-frame metadata value and populated 434-frame results. Severity levels above 1.0 are not supported by populated result rows.
11. **Reproducibility.** One seed per main run is reported. The exact torchvision build record should be reconciled before reproducing the environment.
12. **Model development stage.** The results are from a research prototype and must not be presented as operational forecasts or guaranteed warning guidance.

## 12. Work Completed and Future Work

| Work completed and evidenced | Remaining or proposed work |
|---|---|
| Inspected and normalized numerical IMD/IBTrACS source records; prepared an IBTrACS-centered 2010-onward training extract. | Document the exact source/version and feature lineage for each historical tabular model checkpoint where run provenance is incomplete. |
| Inspected the original HDF5 image set, identified exact duplicate image-label pairs, and generated channel masks. | Establish the exact external listing/acquisition provenance of the original local set if it is to be cited as Kaggle-origin. |
| Prepared the 3,205-frame NIO TCIR image dataset with channel status, masks, labels, and a storm-disjoint chronological split. | Add and validate separate environmental/SST data if those proposed inputs remain part of the research goal. |
| Built eight-frame sequence input and current/+24h/RI targets. | Explore longer sequences and elapsed-time features with a prespecified split and reproducible runs. |
| Trained a SmallCNN baseline and DenseNet-121 v1/v2 Stage A models. | Stage B fine-tuning is optional future work; it has not been completed. |
| Saved test metrics and predictions for three full model variants. | Repeat training across seeds and evaluate on later seasons or another basin. |
| Ran saved synthetic modality-stress and reliability analyses, including a populated magnitude sweep through severity 1.0. | Reconcile the magnitude-sweep metadata and extend the audit to any additional conditions with complete records. |
| Implemented image-model inference routes and a separate static results showcase. | Improve reliability calibration and ensure fusion behaviour matches the intended directional relationship. |
| Implemented current Vmax, +24h Vmax, RI, uncertainty, and modality diagnostics. | Improve RI event sample size/metrics, 24-hour forecasting, and independent uncertainty calibration. |
| Created a numerical tabular baseline for intensity, category, and 12-hour position. | Treat this numerical baseline and image RMPS model as separate pipelines unless a justified, leakage-safe integration is designed. |

## 13. Conclusion

This capstone project has implemented and evaluated an initial reliability-aware multimodal image system for North Indian Ocean cyclone intensity prediction. The current model uses four TCIR-derived image channels, eight observations per input sequence, modality-specific encoders, feature-space consistency, scalar reliability estimates, normalized fusion, optional latent reconstruction, and a GRU. It predicts current and +24-hour Vmax, RI probability, and intensity uncertainty.

On the saved test split, DenseNet v2 provides the strongest current-intensity result, with MAE 7.91 kt and RMSE 12.73 kt. DenseNet v1 performs better than v2 on +24-hour MAE and RI ROC-AUC. The reliability audit shows that a decrease in reliability does not consistently lead to a decrease in normalized fusion share, while the clean reliability scores are strongly saturated. The limited number of test storms and RI events further restricts conclusions.

The project is therefore a meaningful research prototype, not a complete implementation of every patent-described feature. Future work should prioritize environmental inputs, reliability calibration, fusion behaviour, RI evaluation, and independent storm-level validation. Track prediction, spatial reliability, graph-based consistency, and DenseNet Stage B remain unimplemented or unevaluated in the reported experiments.

## 14. References

[1] K. R. Knapp, M. C. Kruk, D. H. Levinson, H. J. Diamond, and C. J. Neumann, “The International Best Track Archive for Climate Stewardship (IBTrACS): Unifying tropical cyclone best track data,” *Bulletin of the American Meteorological Society*, vol. 91, no. 3, pp. 363–376, 2010, doi: 10.1175/2009BAMS2755.1.

[2] J. Gahtan, K. R. Knapp, C. J. Schreck III, H. J. Diamond, J. P. Kossin, and M. C. Kruk, *International Best Track Archive for Climate Stewardship (IBTrACS) Project, Version 4.01*. NOAA National Centers for Environmental Information, 2024, doi: 10.25921/82ty-9e16. [The project uses the North Indian Ocean subset; local access date and file lineage should be added if required by the evaluator.]

[3] B. Chen, B.-F. Chen, and H.-T. Lin, “Rotation-blended CNNs on a New Open Dataset for Tropical Cyclone Image-to-intensity Regression,” in *Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, 2018, pp. 90–99, doi: 10.1145/3219819.3219926.

[4] C. Velden et al., “The Dvorak Tropical Cyclone Intensity Estimation Technique: A Satellite-Based Method that Has Endured for over 30 Years,” *Bulletin of the American Meteorological Society*, vol. 87, no. 9, pp. 1195–1210, 2006, doi: 10.1175/BAMS-87-9-1195.

[5] G. Huang, Z. Liu, L. van der Maaten, and K. Q. Weinberger, “Densely Connected Convolutional Networks,” in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2017, pp. 4700–4708, doi: 10.1109/CVPR.2017.243.

[6] K. Cho et al., “Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation,” arXiv:1406.1078, 2014. [The RMPS implementation uses a GRU cell; this paper is a background reference for gated recurrent modelling, not a cyclone-specific method.]

[7] T. Baltrušaitis, C. Ahuja, and L.-P. Morency, “Multimodal Machine Learning: A Survey and Taxonomy,” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 41, no. 2, pp. 423–443, 2019, doi: 10.1109/TPAMI.2018.2798607.

[8] Project team, *Patent Application: Reliability-Aware Multimodal System for Tropical Cyclone Intensity Prediction*. Unpublished project document, local repository copy. Application number, filing date, and publication details were not verified in the inspected repository; no legal status is asserted.

[9] Project team, “Final Data Preparation Report,” “NIO Evaluation Split,” “NIO Experiment Results,” “DenseNet-121 Stage A Post-Training Audit,” “DenseNet-121 v2 Post-Training Audit,” and “Experiment 2 Reliability Audit.” Internal project reports and saved run artifacts, local repository, accessed 7 December 2026.

[10] Project team, “Experiment 3 Magnitude Sweep,” “Final Patent Alignment Audit,” and “IR Reliability Fusion Root Cause Report.” Internal project reports and saved per-frame stress outputs, local repository, accessed 7 December 2026.

---

**Submission note:** Replace only the bracketed academic placeholders after confirming the information with the project team or department. The reported results, model status, and limitations above are based on inspected repository records; no model was retrained and no new experiment was run to prepare this paper.
