"""Read-only data export for the RMPS Frontend Showcase Dashboard.

This script ONLY reads from existing project artifacts under
outputs/models/rmps/*, docs/*, and configs/*. It NEVER writes, moves,
or modifies anything outside dashboard_rmps/data/. It does not train,
infer, or alter any model, checkpoint, config, or report.

Run from the project root:
    python dashboard_rmps/build_data.py

Safe to re-run any number of times; it only overwrites files inside
dashboard_rmps/data/.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RUNS = {
    "smallcnn": {
        "label": "SmallCNN (baseline)",
        "dir": ROOT / "outputs" / "models" / "rmps" / "nio_chrono_v1",
        "short": "SmallCNN",
    },
    "densenet_v1": {
        "label": "DenseNet-121 v1 (λ_latent = 1.0)",
        "dir": ROOT / "outputs" / "models" / "rmps" / "nio_densenet121_v1",
        "short": "DenseNet v1",
    },
    "densenet_v2": {
        "label": "DenseNet-121 v2 (λ_latent = 0.05)",
        "dir": ROOT / "outputs" / "models" / "rmps" / "nio_densenet121_v2",
        "short": "DenseNet v2",
    },
}


def read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def read_csv_rows(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader)


def to_number(value):
    if value is None or value == "":
        return None
    try:
        if "." in value or "e" in value.lower():
            f = float(value)
            return f
        return int(value)
    except (ValueError, TypeError):
        try:
            return float(value)
        except (ValueError, TypeError):
            return value


def numify_row(row: dict) -> dict:
    return {k: to_number(v) if not isinstance(v, (int, float)) else v for k, v in row.items()}


def build_model_comparison() -> dict:
    comparison = {}
    for key, info in RUNS.items():
        metrics = read_json(info["dir"] / "metrics.json")
        train_config_path = info["dir"] / "train_config.json"
        n_params = None
        if train_config_path.exists():
            tc = read_json(train_config_path)
            n_params = tc.get("n_parameters")
        comparison[key] = {
            "label": info["label"],
            "short_label": info["short"],
            "n_parameters": n_params,
            "best_epoch": metrics.get("best_epoch"),
            "epochs_run": metrics.get("epochs_run"),
            "train_seconds": metrics.get("train_seconds"),
            "validation": metrics.get("validation"),
            "test": metrics.get("test"),
            "source_file": str((info["dir"] / "metrics.json").relative_to(ROOT)).replace("\\", "/"),
        }
    return comparison


def build_training_curves() -> dict:
    curves = {}
    for key, info in RUNS.items():
        history_csv = info["dir"] / "history.csv"
        rows = [numify_row(r) for r in read_csv_rows(history_csv)]
        curves[key] = {
            "label": info["label"],
            "short_label": info["short"],
            "rows": rows,
            "source_file": str(history_csv.relative_to(ROOT)).replace("\\", "/"),
        }
    return curves


def build_predictions() -> dict:
    """Full per-frame test predictions for each run (real data, not sampled/fabricated)."""
    out = {}
    keep_cols = [
        "row", "storm_id", "time", "region", "split", "vmax_kt", "ri_24h_ge30kt",
        "dv24_kt", "vmax_t_plus_24h_kt", "seg_pos", "seg_len",
        "pred_vmax_kt", "sigma_vmax_kt", "p_ri", "fused_ok",
        "pred_vmax_t_plus_24h_kt", "sigma_vmax_t_plus_24h_kt",
        "r_ir", "r_wv", "r_vis", "r_pmw", "w_ir", "w_wv", "w_vis", "w_pmw",
    ]
    for key, info in RUNS.items():
        pred_csv = info["dir"] / "predictions_test.csv"
        rows = read_csv_rows(pred_csv)
        trimmed = []
        for r in rows:
            trimmed.append({c: to_number(r.get(c)) for c in keep_cols if c in r})
        out[key] = {
            "label": info["label"],
            "short_label": info["short"],
            "rows": trimmed,
            "n_rows": len(trimmed),
            "source_file": str(pred_csv.relative_to(ROOT)).replace("\\", "/"),
        }
    return out


def build_stress_test() -> dict:
    out = {}
    for key, info in RUNS.items():
        metrics = read_json(info["dir"] / "metrics.json")
        test_block = metrics.get("test", {})
        out[key] = {
            "label": info["label"],
            "short_label": info["short"],
            "test_stress": metrics.get("test_stress", []),
            "mean_reliability_clean": test_block.get("mean_reliability_clean"),
            "mean_fusion_weight_clean": test_block.get("mean_fusion_weight_clean"),
            "availability_rate": test_block.get("availability_rate"),
            "source_file": str((info["dir"] / "metrics.json").relative_to(ROOT)).replace("\\", "/"),
        }
    return out


def build_methodology() -> dict:
    """Structured facts transcribed from docs (RMPS_IMPLEMENTATION_NOTES.md,
    NIO_EVALUATION_SPLIT.md, TCIR_IO_PATENT_COMPATIBILITY.md). Each fact
    carries its literal source document for traceability. No numeric model
    results are embedded here -- those come only from build_model_comparison /
    build_stress_test / build_training_curves above.
    """
    return {
        "modalities": {
            "source_file": "docs/RMPS_IMPLEMENTATION_NOTES.md",
            "rows": [
                {"slot": "IR", "tensor_index": 0, "channel": "TCIR ch 0, IR1", "note": "Verified, physically consistent."},
                {"slot": "WV", "tensor_index": 1, "channel": "TCIR ch 1, WV", "note": "Verified, physically consistent."},
                {"slot": "Satellite observation", "tensor_index": 2, "channel": "TCIR ch 2, VIS", "note": "A satellite observation, NOT environmental data. Missing or constant at night."},
                {"slot": "Microwave", "tensor_index": 3, "channel": "TCIR ch 3, PMW rain rate", "note": "A blended PMW+IR rain-rate product, NOT raw microwave brightness temperature."},
                {"slot": "SST / atmospheric / environmental fields", "tensor_index": None, "channel": "Absent", "note": "Not fabricated -- no tensor is produced. The physical-consistency embodiment of the patent cannot be implemented without it."},
            ],
        },
        "dataset_split": {
            "source_file": "docs/NIO_EVALUATION_SPLIT.md",
            "rule": "Storm-disjoint, chronological. Each storm assigned by first-observation year to exactly one partition.",
            "table": [
                {"partition": "Train", "seasons": "2003-2012", "storms": 54, "frames": 2194, "ri_positives": 93},
                {"partition": "Validation", "seasons": "2013-2014", "storms": 11, "frames": 577, "ri_positives": 29},
                {"partition": "Test", "seasons": "2015-2016", "storms": 10, "frames": 434, "ri_positives": 17},
            ],
            "caveats": [
                "The test set is small: 10 storms in 2 seasons. One storm can move the metrics noticeably.",
                "The Arabian Sea test set is 6 storms; results carry wide uncertainty.",
                "The Bay of Bengal test set has 0 of 154 labelled frames with an RI event -- RI detection cannot be measured there, only false-alarm rate.",
                "Only 17 RI positives exist in the test set, all in the Arabian Sea -- RI skill scores are indicative, not conclusive.",
                "VIS (ch2) is unavailable or constant in 728/2194 train, 139/577 validation, and 83/434 test frames. Missing VIS is never imputed, only masked.",
                "The RI threshold of 30 kt in 24h is a draft choice, not a meteorological standard.",
            ],
        },
        "patent_compliance_gaps": {
            "source_file": "docs/TCIR_IO_PATENT_COMPATIBILITY.md",
            "summary": "The patent specifies 128x128x4 inputs: IR, WV, Microwave, and a satellite/environmental observation. This dataset covers IR and WV directly; the \"Microwave\" slot is served by a derived PMW rain-rate proxy (not raw brightness temperature), and the \"satellite/environmental\" slot is served by VIS (a satellite observation, not an environmental/SST field). No SST or atmospheric/environmental field exists in this dataset. This is a disclosed limitation, not patent compliance.",
        },
        "architecture": {
            "source_file": "docs/RMPS_IMPLEMENTATION_NOTES.md",
            "stages": [
                {"n": 1, "name": "Encoding", "formula": "z_m = E_m(x_m)", "note": "One encoder per modality (SmallCNN or DenseNet-121), run in parallel."},
                {"n": 2, "name": "Quality", "formula": "q_m = Q_m(x_m, a_m)", "note": "Conv branch + coverage/status/valid-fraction statistics. Observation age term is off (no per-modality age in this data)."},
                {"n": 3, "name": "Consistency", "formula": "c_ij = C(z_i,z_j), d_i = Σ α_ij d_ij", "note": "Cosine similarity on projected latents; learned softmax weighting over observed partners."},
                {"n": 4, "name": "Reliability", "formula": "r_m = R(z_m, q_m, d_m, h_t)", "note": "MLP -> sigmoid scalar in [0,1] per modality."},
                {"n": 5, "name": "Fusion weights", "formula": "w_m = F(z_m, r_m, d_m, h_t)", "note": "MLP -> softplus; unusable modalities get weight 0."},
                {"n": 6, "name": "Fused representation", "formula": "z_F = Σ ŵ_m z_m", "note": "Normalized fusion of per-modality latents."},
                {"n": 7, "name": "Latent reconstruction", "formula": "ẑ_m = G_m({z_j}_{j≠m}, h, q)", "note": "Used only when a modality is missing and at least one other is observed. Never zero-fills."},
                {"n": 8, "name": "Temporal state + prediction", "formula": "h_t = T(z_F,t, h_{t-1})", "note": "GRU cell. Heads give standardised Vmax at t and t+24h, log-variance for each, and an RI logit."},
            ],
        },
        "lambda_latent_ablation": {
            "source_file": "docs/DENSENET121_V2_POST_TRAINING_AUDIT.md, configs/rmps_densenet121_v2.yaml",
            "summary": "v2 changes exactly one hyperparameter from v1: loss.lambda_latent 1.0 -> 0.05 (latent-reconstruction loss weight reduced). This reduces the emphasis on latent reconstruction fidelity relative to the other 5 loss terms.",
            "effect": "v2 improves current-intensity MAE/RMSE/R² over v1, but regresses on +24h forecasting R², RI classification ROC-AUC, and PMW noise/invert stress robustness relative to v1. Neither version is universally better.",
        },
    }


def build_overview() -> dict:
    return {
        "title": "RMPS: Reliability-Aware Multimodal System for Tropical Cyclone Intensity Prediction",
        "subtitle": "North Indian Ocean basin · IR / WV / VIS / PMW multimodal fusion · BTech capstone project",
        "problem_statement": "Tropical cyclone intensity estimation from satellite imagery must tolerate missing or degraded sensor channels in real deployments. RMPS fuses four image modalities per frame, learns a per-modality reliability score, and reweights fusion accordingly, rather than assuming every channel is always clean and available.",
        "objectives": [
            "Predict current cyclone intensity (Vmax, knots) from the last 8 timesteps of multimodal imagery.",
            "Forecast intensity 24 hours ahead from the same inputs.",
            "Classify rapid intensification (RI) risk over the next 24 hours.",
            "Estimate per-modality reliability and reweight fusion under missing/degraded/noisy input, instead of failing silently.",
        ],
        "modalities_short": ["IR", "WV", "VIS", "PMW"],
    }


def main():
    model_comparison = build_model_comparison()
    training_curves = build_training_curves()
    predictions = build_predictions()
    stress_test = build_stress_test()
    methodology = build_methodology()
    overview = build_overview()

    (OUT_DIR / "model_comparison.json").write_text(json.dumps(model_comparison, indent=2), encoding="utf-8")
    (OUT_DIR / "training_curves.json").write_text(json.dumps(training_curves, indent=2), encoding="utf-8")
    (OUT_DIR / "predictions.json").write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    (OUT_DIR / "stress_test.json").write_text(json.dumps(stress_test, indent=2), encoding="utf-8")
    (OUT_DIR / "methodology.json").write_text(json.dumps(methodology, indent=2), encoding="utf-8")
    (OUT_DIR / "overview.json").write_text(json.dumps(overview, indent=2), encoding="utf-8")

    print("Wrote:")
    for f in sorted(OUT_DIR.glob("*.json")):
        print(f"  {f.relative_to(ROOT)}  ({f.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
