"""
Phishing Website Detector - Flask web app + JSON API.

Run:   python app.py      then open http://127.0.0.1:5000
API:   POST /api/predict   {"url": "http://example.com", "online": true}
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from features import FEATURE_INFO, FEATURE_NAMES, extract_features, red_flags

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "phishing_model.joblib"
METRICS_PATH = ROOT / "model" / "metrics.json"

app = Flask(__name__)
_bundle = None


def get_bundle():
    global _bundle
    if _bundle is None and MODEL_PATH.exists():
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def get_metrics():
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return None


def predict(url: str, online: bool = True) -> dict:
    bundle = get_bundle()
    if bundle is None:
        raise RuntimeError("Model not found. Run `python train.py` first.")

    extracted = extract_features(url, online=online)
    if online:
        model, cols, name = bundle["model"], bundle["features"], bundle.get("name", "model")
    else:
        model, cols = bundle["offline_model"], bundle["offline_features"]
        name = "Random Forest (address-bar only, offline)"
    row = pd.DataFrame([[extracted["features"][c] for c in cols]], columns=cols)
    label = int(model.predict(row)[0])
    proba = float(model.predict_proba(row)[0][1])

    return {
        "url": extracted["url"],
        "prediction": "phishing" if label == 1 else "legitimate",
        "phishing_probability": round(proba, 4),
        "model": name,
        "features": extracted["features"],
        "details": extracted["details"],
        "red_flags": red_flags(url),
    }


@app.route("/", methods=["GET", "POST"])
def index():
    result, error, url = None, None, ""
    online = True
    if request.method == "POST":
        url = request.form.get("url", "").strip()
        online = request.form.get("online") == "on"
        if not url:
            error = "Please enter a URL."
        else:
            try:
                result = predict(url, online=online)
            except Exception as exc:  # noqa: BLE001
                error = str(exc)
    return render_template(
        "index.html",
        result=result, error=error, url=url, online=online,
        metrics=get_metrics(), feature_info=FEATURE_INFO,
        feature_names=FEATURE_NAMES, model_ready=get_bundle() is not None,
    )


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True) or {}
    url = str(data.get("url", "")).strip()
    if not url:
        return jsonify({"error": "Send JSON like {\"url\": \"http://example.com\"}"}), 400
    try:
        return jsonify(predict(url, online=bool(data.get("online", True))))
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": get_bundle() is not None,
                    "metrics": get_metrics()})


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    print(f"\n  Phishing Detector running at http://{host}:{port}\n")
    app.run(host=host, port=port, debug=os.environ.get("FLASK_DEBUG") == "1")
