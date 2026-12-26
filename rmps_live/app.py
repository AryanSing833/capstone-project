"""Flask backend for the standalone RMPS live-inference frontend.

Lives entirely under rmps_live/. Imports src.rmps read-only (via inference.py) and never
writes to src/rmps/, configs/, data/, outputs/models/, dashboard/, or dashboard_rmps/.
"""

from __future__ import annotations

import io
import math
import traceback

import numpy as np
from flask import Flask, jsonify, render_template, request, send_file

import inference as inf

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024  # 64 MB upload cap


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/UPLOAD_FORMAT.md")
def upload_format():
    return send_file(inf.RMPS_LIVE_ROOT / "UPLOAD_FORMAT.md", mimetype="text/markdown")


@app.get("/api/models")
def api_models():
    return jsonify(inf.list_models())


@app.get("/api/test_samples")
def api_test_samples():
    split = request.args.get("split", "test")
    if split not in ("validation", "test"):
        return jsonify({"error": "split must be 'validation' or 'test'"}), 400
    limit = int(request.args.get("limit", 200))
    try:
        samples = inf.list_test_samples(split, limit=limit)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    return jsonify(samples)


@app.get("/api/degradation_ops")
def api_degradation_ops():
    from src.rmps.config import DEGRADATION_OPS
    from src.rmps.modalities import PRESENT_KEYS
    return jsonify({"ops": list(DEGRADATION_OPS), "modalities": list(PRESENT_KEYS)})


_NUMERIC_MODELS = {}
_NUMERIC_MODEL_NAMES = {"linear_regression", "random_forest", "gradient_boosting"}
_NUMERIC_HORIZONS = {6, 12, 24}


@app.post("/api/predict/numeric")
def api_predict_numeric():
    """Run the saved tabular baseline on eight manually entered cyclone features."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "A JSON request body is required"}), 400

    try:
        horizon = int(payload["horizon"])
        model_name = str(payload["model_name"])
        if horizon not in _NUMERIC_HORIZONS:
            raise ValueError("horizon must be 6, 12, or 24 hours")
        if model_name not in _NUMERIC_MODEL_NAMES:
            raise ValueError("unsupported intensity model")

        from src.models.train_models import FEATURES
        values = {feature: float(payload[feature]) for feature in FEATURES}
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError("all numerical values must be finite")
        if not -90 <= values["latitude"] <= 90:
            raise ValueError("latitude must be between -90 and 90")
        if not -180 <= values["longitude"] <= 180:
            raise ValueError("longitude must be between -180 and 180")
        if not 0 <= values["wind_kt"] <= 250:
            raise ValueError("wind speed must be between 0 and 250 kt")
        if not 800 <= values["pressure_hpa"] <= 1100:
            raise ValueError("pressure must be between 800 and 1100 hPa")
        if not 0 <= values["translation_speed_kt"] <= 150:
            raise ValueError("translation speed must be between 0 and 150 kt")
        if not 0 <= values["movement_direction_deg"] <= 360:
            raise ValueError("movement direction must be between 0 and 360 degrees")
    except (KeyError, TypeError, ValueError) as error:
        return jsonify({"error": str(error)}), 400

    import joblib
    import pandas as pd

    model_dir = inf.PROJECT_ROOT / "outputs" / "models"
    input_frame = pd.DataFrame([values], columns=FEATURES)
    filenames = {
        "intensity": f"intensity_{horizon}h_{model_name}.joblib",
        "category": "category_random_forest.joblib",
        "path": "path_12h_random_forest.joblib",
    }
    models = {}
    try:
        for key, filename in filenames.items():
            path = model_dir / filename
            if not path.is_file():
                raise FileNotFoundError(f"saved baseline model is missing: {filename}")
            cache_key = str(path)
            if cache_key not in _NUMERIC_MODELS:
                _NUMERIC_MODELS[cache_key] = joblib.load(path)
            models[key] = _NUMERIC_MODELS[cache_key]
        wind = float(models["intensity"].predict(input_frame)[0])
        category = str(models["category"].predict(input_frame)[0])
        predicted_position = models["path"].predict(input_frame)[0]
    except Exception as error:
        app.logger.exception("Numeric baseline prediction failed")
        return jsonify({"error": f"numeric prediction failed: {error}"}), 500

    return jsonify({
        "horizon_hours": horizon,
        "model_name": model_name,
        "wind_kt": wind,
        "category": category,
        "path_horizon_hours": 12,
        "predicted_latitude": float(predicted_position[0]),
        "predicted_longitude": float(predicted_position[1]),
    })


def _serialize_prediction(pred: inf.PredictionResult) -> dict:
    return {
        "vmax_now_kt": pred.vmax_now_kt,
        "vmax_now_sigma_kt": pred.vmax_now_sigma_kt,
        "vmax_plus24h_kt": pred.vmax_plus24h_kt,
        "vmax_plus24h_sigma_kt": pred.vmax_plus24h_sigma_kt,
        "ri_24h_probability": pred.ri_24h_probability,
        "reliability_by_modality": pred.reliability_by_modality,
        "fusion_weight_by_modality": pred.fusion_weight_by_modality,
        "availability_by_modality": pred.availability_by_modality,
        "reconstructed_by_modality": pred.reconstructed_by_modality,
        "fused_ok_last_frame": pred.fused_ok_last_frame,
    }


@app.post("/api/predict/test_sample")
def api_predict_test_sample():
    payload = request.get_json(silent=True) or {}
    model_id = payload.get("model_id")
    split = payload.get("split", "test")
    sample_index = payload.get("sample_index")
    if model_id is None or sample_index is None:
        return jsonify({"error": "model_id and sample_index are required"}), 400
    try:
        sample_index = int(sample_index)
        loaded = inf.get_test_sample_batch(split, sample_index)
        pred = inf.run_inference(model_id, loaded["batch"])
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"inference failed: {e}"}), 500
    return jsonify({"prediction": _serialize_prediction(pred), "ground_truth": loaded["meta"]})


@app.post("/api/predict/upload")
def api_predict_upload():
    model_id = request.form.get("model_id")
    if not model_id:
        return jsonify({"error": "model_id is required"}), 400
    if "file" not in request.files:
        return jsonify({"error": "no file part named 'file' in the request"}), 400
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "no file selected"}), 400
    try:
        raw = file.read()
        with np.load(io.BytesIO(raw)) as npz:
            npz_dict = {k: npz[k] for k in npz.files}
    except Exception as e:
        return jsonify({"error": f"could not read .npz file: {e}"}), 400

    try:
        result = inf.validate_and_preprocess_upload(npz_dict)
    except inf.UploadValidationError as e:
        return jsonify({"error": f"upload validation failed: {e}"}), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"unexpected error validating upload: {e}"}), 500

    try:
        pred = inf.run_inference(model_id, result["batch"])
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"inference failed: {e}"}), 500

    return jsonify({"prediction": _serialize_prediction(pred), "warnings": result["warnings"]})


@app.post("/api/degrade/test_sample")
def api_degrade_test_sample():
    payload = request.get_json(silent=True) or {}
    model_id = payload.get("model_id")
    split = payload.get("split", "test")
    sample_index = payload.get("sample_index")
    op = payload.get("op")
    modality = payload.get("modality")
    seed = int(payload.get("seed", 0))
    if model_id is None or sample_index is None or op is None or modality is None:
        return jsonify({"error": "model_id, sample_index, op and modality are required"}), 400
    try:
        sample_index = int(sample_index)
        loaded = inf.get_test_sample_batch(split, sample_index)
        result = inf.run_degradation(model_id, loaded["batch"], op, modality, seed=seed)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"degradation run failed: {e}"}), 500
    result["ground_truth"] = loaded["meta"]
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8600, debug=False)
