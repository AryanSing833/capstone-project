# RMPS Cyclone Intensity Research Project

This repository contains the implementation and experimental record for a reliability-aware multimodal system (RMPS) for tropical-cyclone intensity prediction. It supports the project patent work and the current research paper. The paper is still marked semi-finished; it records the implementation and results available here and describes important limitations.

## Start here

- Research paper source and exports: [`docs/research_paper/`](docs/research_paper/)
- Patent implementation plan and technical notes: [`docs/PATENT_IMPLEMENTATION_PLAN.md`](docs/PATENT_IMPLEMENTATION_PLAN.md), [`docs/RMPS_IMPLEMENTATION_NOTES.md`](docs/RMPS_IMPLEMENTATION_NOTES.md)
- Detailed implementation record: [`docs/RMPS_COMPLETE_TECHNICAL_DOCUMENTATION.md`](docs/RMPS_COMPLETE_TECHNICAL_DOCUMENTATION.md)
- Data provenance and preparation: [`docs/DATASET_PROVENANCE_TCIR.md`](docs/DATASET_PROVENANCE_TCIR.md), [`docs/FINAL_DATA_PREPARATION_REPORT.md`](docs/FINAL_DATA_PREPARATION_REPORT.md), and the other reports in `docs/`
- RMPS source: [`src/rmps/`](src/rmps/)
- Experiment configurations: [`configs/`](configs/)
- Tests: [`tests/`](tests/)

The patent application is a separate document in the project root. It is kept locally and excluded from Git by `.gitignore`; patent-related technical reports remain in the project.

## Main workflow

1. Prepare the storm-disjoint North Indian Ocean (NIO) dataset using `src/preprocessing/prepare_nio_tcir.py`. The default output is under `data/processed/nio_tcir/`; the preparation report is written under `outputs/inspection/nio_tcir/`.
2. Train/evaluate an RMPS configuration with `src/rmps/train.py`. For example:

   ```powershell
   python -m src.rmps.train --config configs/rmps_default.yaml --out outputs/models/rmps/nio_chrono_v1 --device cuda
   ```

   Select `configs/rmps_densenet121.yaml` or `configs/rmps_densenet121_v2.yaml` for the DenseNet Stage A variants. Training writes metrics, predictions, histories, and a checkpoint into the selected output directory. Use `--device cpu` when CUDA is unavailable.
3. Review the saved run metrics and predictions alongside the provenance, reliability, and limitation reports before interpreting results. The recorded runs are evidence for this fixed dataset split; they are not operational forecasts or independent reproductions.

The default training config expects these local files:

- `data/processed/nio_tcir/nio_tcir_128.h5`
- `data/processed/nio_tcir/nio_tcir_labels.csv`
- `outputs/inspection/nio_tcir/nio_tcir_preparation_report.json`

The raw TCIR and IBTrACS inputs needed to prepare them are not included in Git. Follow the provenance reports to locate the documented sources and reproduce the preparation. Do not replace a source dataset without recording its version and checksum.

## What the implementation currently covers

The trained image model uses four TCIR channels (IR, WV, VIS, and PMW-derived rain rate), an eight-frame sequence, current and +24-hour maximum wind speed, and rapid-intensification probability. The current data does not provide the separate SST or atmospheric-environment inputs described in the broader patent proposal. The paper and technical reports document this and other implementation limits.

## Repository layout

```text
configs/                 RMPS baseline and DenseNet experiment configs
src/rmps/                RMPS model, training, losses, and inference export
src/preprocessing/       Dataset preparation, validation, and provenance tools
tests/                   Unit and pipeline tests
docs/                    Patent alignment, dataset audits, and technical record
docs/research_paper/     Paper source and current exports
outputs/                 Saved metrics, predictions, analyses, and figures
rmps_live/               Optional live inference demo
dashboard_rmps/          Static RMPS experiment showcase
dashboard/               Earlier tabular-model dashboard
```

The repository also contains an earlier IMD/IBTrACS tabular baseline. It is separate from the RMPS image-model pipeline and is retained as related project context; its workflow is documented in the source modules and existing reports.

## Git and local data

`.gitignore` excludes generated caches, local settings, raw and processed datasets, trained model files, and generated outputs. It allows only selected reviewed Markdown experiment reports under `outputs/analysis/` into Git; generated metrics, predictions, logs, model weights, and figures remain local. The patent application document is also excluded. No project data or model artifacts are deleted by this policy.
