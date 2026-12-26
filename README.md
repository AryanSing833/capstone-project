<div align="center">
  <h1>🌪️ RMPS</h1>
  <p><strong>Reliability-Aware Multimodal System for Tropical Cyclone Intensity Prediction</strong></p>
  <p>A research prototype exploring how satellite channels with different quality and availability can be fused for cyclone intensity estimation.</p>
  <p>
    <img src="https://img.shields.io/badge/Project-Research%20Prototype-176B87" alt="Research prototype">
    <img src="https://img.shields.io/badge/Domain-Tropical%20Cyclones-1F6FEB" alt="Tropical cyclones">
    <img src="https://img.shields.io/badge/Framework-PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  </p>
</div>

---

## ✨ Project at a glance

RMPS processes time-ordered satellite imagery with separate modality encoders,
estimates quality and reliability, and fuses the resulting features before
temporal prediction. The repository includes the model, preprocessing and
validation code, experiment reports, a research-paper draft, and two RMPS
visualization/inference interfaces.

> **Research prototype only.** This project is not an operational forecasting
> system. The paper is still a draft, and the available data covers only part
> of the broader patent proposal.

### What the prototype explores

- **Four image channels:** infrared (IR), water vapour (WV), visible (VIS), and
  a passive-microwave-derived rain-rate product (PMW).
- **Reliability-aware fusion:** modality-specific quality, cross-modal
  consistency, reliability estimates, and normalized fusion weights.
- **Temporal modeling:** an eight-frame sequence processed by a GRU.
- **Robustness experiments:** controlled single-modality degradation and
  evaluation on a storm-disjoint chronological North Indian Ocean (NIO) split.
- **Prediction heads:** current and +24-hour maximum wind speed, rapid
  intensification (RI) probability, and uncertainty estimates.

## 📊 Experiment snapshot

`nio_chrono_v1` was evaluated on **434 frames from 10 held-out storms
(2015–2016)**. These figures apply to that run and split—not to all RMPS
variants or future storms.

| Test target | MAE | RMSE | R² | Interpretation |
|---|---:|---:|---:|---|
| Current intensity | 12.03 kt | 19.39 kt | 0.384 | Better MAE than the run's climatological reference (16.66 kt) |
| Intensity at +24 h | 17.05 kt | 27.01 kt | −0.052 | **No validated skill on this test split** |

The full [experiment summary](docs/NIO_EXPERIMENT_RESULTS.md) and
[validation report](outputs/analysis/nio_chrono_v1/validation_report.md)
include breakdowns and caveats. Reliability scores do not yet demonstrate
formal calibration, and adaptive down-weighting is inconsistent.

## 🧠 Model flow

```mermaid
flowchart LR
    A["8 ordered frames<br/>IR · WV · VIS · PMW"] --> B["Independent<br/>modality encoders"]
    B --> C["Quality +<br/>cross-modal consistency"]
    C --> D["Reliability estimates"]
    D --> E["Reliability-conditioned<br/>fusion"]
    B -. "when a modality is missing" .-> F["Latent reconstruction"]
    F --> E
    E --> G["GRU temporal state"]
    G --> H["Current / +24 h intensity<br/>RI probability · uncertainty"]
```

## 🚧 Scope and limitations

- The trained dataset contains four channels; SST and atmospheric/environmental
  fields in the broader proposal are not present.
- PMW is a **rain-rate product**, not raw microwave brightness-temperature
  imagery. VIS is a satellite observation, not an environmental field.
- Test coverage is limited to 10 storms, including only two RI storms. RI
  conclusions are therefore not statistically strong.
- The +24-hour intensity result has no validated skill on the reported test
  split.
- Reliability response to synthetic corruption does not establish real-world
  sensor-fault calibration.

Read the [patent-alignment audit](outputs/analysis/nio_chrono_v1/experiment03_magnitude_sweep/FINAL_PATENT_ALIGNMENT_AUDIT.md)
and [paper draft](docs/research_paper/RMPS_SEMI_FINISHED_RESEARCH_PAPER.md)
before interpreting or presenting results.

## 🚀 Getting started

### Requirements

Use Python and install dependencies for the component you plan to run. The
root `requirements.txt` supports the historical tabular workflow. RMPS
training and live inference also require PyTorch, torchvision, h5py, and the
packages listed in [`rmps_live/requirements.txt`](rmps_live/requirements.txt).
Choose a PyTorch build compatible with your hardware.

### Prepare data and train

The raw datasets are not stored in this repository. Follow the
[data-preparation report](docs/FINAL_DATA_PREPARATION_REPORT.md) and
[provenance notes](docs/DATASET_PROVENANCE_TCIR.md) before preparing the
storm-disjoint NIO dataset.

The default training configuration expects:

```text
data/processed/nio_tcir/nio_tcir_128.h5
data/processed/nio_tcir/nio_tcir_labels.csv
outputs/inspection/nio_tcir/nio_tcir_preparation_report.json
```

Train the default RMPS configuration:

```powershell
python -m src.rmps.train --config configs/rmps_default.yaml --out outputs/models/rmps/my_run --device cuda
```

For CPU-only execution, replace `cuda` with `cpu`. DenseNet Stage A
configurations are available in `configs/rmps_densenet121.yaml` and
`configs/rmps_densenet121_v2.yaml`. Checkpoints and generated run products are
written under `outputs/` and are intentionally excluded from Git.

### Run tests

```powershell
python -m pytest -q
```

### Explore the RMPS interfaces

**Static experiment showcase** (uses the checked-in presentation snapshot):

```powershell
cd dashboard_rmps
python -m http.server 8000
```

Open `http://localhost:8000`.

**Live inference app** requires local datasets and trained model artifacts;
see [`rmps_live/UPLOAD_FORMAT.md`](rmps_live/UPLOAD_FORMAT.md).

## 🗂️ Repository map

| Path | Contents |
|---|---|
| [`src/rmps/`](src/rmps/) | Model, training, losses, degradation, and export |
| [`src/preprocessing/`](src/preprocessing/) | Dataset preparation, inspection, and validation |
| [`configs/`](configs/) | Baseline and DenseNet experiment configurations |
| [`tests/`](tests/) | Model, preprocessing, and pipeline tests |
| [`docs/`](docs/) | Technical notes, dataset audits, and experiment summaries |
| [`docs/research_paper/`](docs/research_paper/) | Editable Markdown draft and exported paper copies |
| [`dashboard_rmps/`](dashboard_rmps/) | Static RMPS results showcase |
| [`rmps_live/`](rmps_live/) | Flask/PyTorch inference interface |
| [`dashboard/`](dashboard/) | Earlier tabular-model dashboard retained as project context |

## 🔒 Data and patent-document policy

Raw and processed datasets, model checkpoints, generated metrics, and
intermediate outputs stay local and are excluded by `.gitignore`. Only selected
reviewed Markdown analysis reports are versioned under `outputs/analysis/`.
The separate `Patent Application.docx` is also kept locally and excluded;
patent-related technical reports in this repository remain versioned.
