"""Flask backend for the cyclone prediction dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.train_models import FEATURES


DATA_PATH = ROOT / "outputs" / "processed" / "ibtracs_training_2010_onward.csv"
MODEL_DIR = ROOT / "outputs" / "models"
METRICS_PATH = ROOT / "outputs" / "model_metrics.json"

app = Flask(__name__, template_folder="templates", static_folder="static")


def _load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH, parse_dates=["timestamp"])


def _load_model(filename: str):
    return joblib.load(MODEL_DIR / filename)


def _load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/bootstrap")
def bootstrap():
    data = _load_data()
    return jsonify(
        {
            "storms": sorted(data["storm_id"].unique().tolist()),
            "rows": len(data),
            "storm_count": int(data["storm_id"].nunique()),
            "metrics": _load_metrics(),
        }
    )


@app.get("/api/history/<path:storm_id>")
def history(storm_id: str):
    data = _load_data()
    storm = data[data["storm_id"].eq(storm_id)].sort_values("timestamp")
    if storm.empty:
        return jsonify({"error": "Storm not found"}), 404
    records = storm[["timestamp", "latitude", "longitude", "wind_kt", "pressure_hpa"]].copy()
    records["timestamp"] = records["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    return jsonify(records.to_dict(orient="records"))


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "A JSON request body is required"}), 400
    try:
        horizon = int(payload["horizon"])
        model_name = str(payload["model_name"])
        if horizon not in {6, 12, 24}:
            raise ValueError("horizon must be 6, 12, or 24")
        if model_name not in {"linear_regression", "random_forest", "gradient_boosting"}:
            raise ValueError("unsupported intensity model")
        values = {feature: float(payload[feature]) for feature in FEATURES}
    except (KeyError, TypeError, ValueError) as error:
        return jsonify({"error": str(error)}), 400

    features = pd.DataFrame([values], columns=FEATURES)
    intensity = _load_model(f"intensity_{horizon}h_{model_name}.joblib")
    category = _load_model("category_random_forest.joblib")
    path = _load_model("path_12h_random_forest.joblib")
    path_prediction = path.predict(features)[0]
    return jsonify(
        {
            "wind_kt": float(intensity.predict(features)[0]),
            "category": str(category.predict(features)[0]),
            "predicted_latitude": float(path_prediction[0]),
            "predicted_longitude": float(path_prediction[1]),
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8501, debug=False)
