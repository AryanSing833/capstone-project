# RMPS Frontend Showcase Dashboard

A standalone, read-only showcase dashboard for the RMPS (Reliability-Aware
Multimodal System for Tropical Cyclone Intensity Prediction) capstone
project. It presents real metrics, real per-frame predictions, and real
stress-test results from the three trained runs:

- `nio_chrono_v1` — SmallCNN baseline
- `nio_densenet121_v1` — DenseNet-121 encoder, Stage A, λ_latent = 1.0
- `nio_densenet121_v2` — DenseNet-121 encoder, Stage A, λ_latent = 0.05

## Isolation & safety

This folder (`dashboard_rmps/`) is fully self-contained. Nothing in it
modifies, moves, or deletes any file outside this directory. Specifically:

- **Not touched:** `src/`, `configs/`, `dashboard/` (the existing Flask app),
  `outputs/models/rmps/*` (checkpoints, metrics, history, predictions,
  configs), any `docs/*.md` report.
- **Read-only access:** `build_data.py` opens the existing `metrics.json`,
  `history.csv`, `predictions_test.csv`, and `train_config.json` files
  under `outputs/models/rmps/*` strictly for reading, and the relevant
  `docs/*.md` files were manually transcribed (not programmatically
  altered) into `build_data.py`'s `build_methodology()`/`build_overview()`
  functions for the Overview/Methodology/Limitations text.
- **No training or inference** of any kind happens anywhere in this folder.
- A pre-build hash manifest of every project file (`.py`, `.yaml`, `.json`,
  `.csv`, `.pt`, `.onnx`, `.md`, `.html`, `.css`, `.js`) outside this folder
  is recorded in `_verification/baseline_hashes_pre_build.txt`, and a
  post-build re-hash + diff is in `_verification/post_build_diff.txt`.

## How to run (Windows)

No new dependencies are required — the data export script uses only the
Python standard library, and the frontend uses only the browser and a CDN
copy of Chart.js (no npm/Node install needed).

1. **Generate the dashboard's data files** (reads existing project
   artifacts, writes JSON only into `dashboard_rmps/data/`):

   ```powershell
   cd "C:\Users\aryan\Downloads\CAPSTONE PROJECT"
   python dashboard_rmps\build_data.py
   ```

   Re-run this any time the underlying experiment outputs change; it is
   always safe to re-run.

2. **Serve the folder locally** (any static file server works; this uses
   Python's built-in one):

   ```powershell
   cd dashboard_rmps
   python -m http.server 8000
   ```

3. Open `http://localhost:8000` in a browser.

The existing `dashboard/app.py` (the earlier sklearn-based Flask app) is
unrelated to this dashboard and continues to run independently on port
8501 if you still need it — this new dashboard uses port 8000 and shares
no code with it.

## Pages

| # | Page | What it shows |
|---|---|---|
| 1 | Project Overview | Title, problem statement, objectives, 8-stage architecture table, modality table (with VIS/PMW disclosures) |
| 2 | Model Performance | Current-intensity and +24h MAE/RMSE/R², RI ROC-AUC, parameter counts, full comparison table, v2 trade-off callout |
| 3 | Prediction Showcase | Actual-vs-predicted scatter (current & +24h), per-storm intensity trace with model selector |
| 4 | Reliability & Robustness | Stress-test Δ MAE by modality/operation, fusion-weight doughnuts, PMW v1→v2 regression callout |
| 5 | Training Analytics | Training loss & validation MAE curves, per-loss-term trajectories (single-model view), best-epoch/early-stopping table |
| 6 | Dataset & Methodology | Chronological storm-disjoint split table + caveats, patent-compliance gap disclosure, λ_latent ablation summary |
| 7 | Limitations & Future Work | +24h/RI/PMW limitations, dataset limitations, planned improvements |

## Interactive features

- **Model selector** (sidebar): "All models" or any single model. Model
  Performance, Prediction Showcase, Reliability & Robustness, and Training
  Analytics all update to reflect the selection. Single-model selection
  additionally reveals per-loss-term training curves (Training Analytics)
  and per-modality fusion-weight doughnuts (Reliability & Robustness) for
  that model.
- **Presentation mode** (sidebar button, or Ctrl+P): hides the sidebar,
  widens the content area, and enables arrow-key / on-screen arrow
  navigation between sections — for full-screen demo use. Esc or the ✕
  button exits.

## Data traceability

Every number on every page carries a `source:` tag naming the exact file
it was read from (e.g. `outputs/models/rmps/nio_densenet121_v2/metrics.json`).
`build_data.py` performs no computation beyond unit-preserving extraction,
renaming, and JSON serialization — it does not compute any metric that
is not already present in the source file. Where a data point does not
exist in the source artifacts (none were found missing during Phase 1
inspection), the intended convention is an explicit "data unavailable"
badge rather than a fabricated value.

## Verification performed after build

See `_verification/` for:
- `baseline_hashes_pre_build.txt` — SHA-256 of all tracked project files
  before any dashboard files were written.
- `post_build_diff.txt` — confirmation that re-hashing those same files
  after the build produced an identical result (no changes outside
  `dashboard_rmps/`).
