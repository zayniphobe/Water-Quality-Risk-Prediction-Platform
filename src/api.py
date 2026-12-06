import json
import logging
import math
import os
import time
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

from src.data import OPTIONAL

LOGGER = logging.getLogger("water.api")
MODEL_PATH = "artifacts/candidate/model.joblib"
INFO_PATH = "artifacts/candidate/model_info.json"


def load_bundle(model_path, info_path):
    info = json.loads(Path(info_path).read_text())
    return joblib.load(model_path), info


def measurement(value, name):
    if value is None:
        if name not in OPTIONAL:
            raise ValueError(f"missing field {name}")
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"invalid field {name}")
    number = float(value)
    if not math.isfinite(number) or number < 0 or (name == "ph" and number > 14):
        raise ValueError(f"invalid field {name}")
    return number


def score_request(model, info, payload):
    if not isinstance(payload, dict):
        raise ValueError("request body must be an object")
    features = list(info["features"])
    unexpected = sorted(set(payload) - set(features))
    if unexpected:
        raise ValueError(f"unexpected field {unexpected[0]}")
    row = {}
    for name in features:
        if name not in payload:
            raise ValueError(f"missing field {name}")
        row[name] = measurement(payload[name], name)
    frame = pd.DataFrame([row], columns=features)
    risk = float(model.predict_proba(frame)[:, 1][0])
    threshold = float(info["risk_threshold"])
    return {
        "risk_score": risk,
        "risk_flag": risk >= threshold,
        "model_name": info["model_name"],
        "model_version": info["model_version"],
        "risk_threshold": threshold,
    }


def metadata(info):
    return {
        "model_name": info["model_name"],
        "model_version": info["model_version"],
        "approval_status": info["approval_status"],
        "selected": info["selected"],
        "risk_threshold": info["risk_threshold"],
        "features": list(info["features"]),
        "code_version": info["code_version"],
        "dvc_version": info["dvc_version"],
        "dataset_sha256": info["dataset_sha256"],
    }


def create_app(model_path=None, info_path=None):
    model_path = Path(model_path or os.environ.get("WATER_MODEL_PATH", MODEL_PATH))
    info_path = Path(info_path or os.environ.get("WATER_MODEL_INFO", INFO_PATH))
    model, info = load_bundle(model_path, info_path)
    registry = CollectorRegistry()
    requests = Counter(
        "water_api_requests_total", "API responses by endpoint and status",
        ["endpoint", "status"], registry=registry,
    )
    latency = Histogram(
        "water_prediction_latency_seconds", "Time to score one prediction",
        registry=registry,
    )
    app = Flask(__name__)
    app.config["MODEL_INFO"] = info

    def finish(endpoint, status, body, started):
        requests.labels(endpoint, str(status)).inc()
        if endpoint == "predict":
            latency.observe(time.perf_counter() - started)
        LOGGER.info(
            "request endpoint=%s status=%s model_version=%s",
            endpoint, status, info.get("model_version"),
        )
        return jsonify(body), status

    @app.get("/health")
    def health():
        started = time.perf_counter()
        return finish("health", 200, {"status": "ok"}, started)

    @app.get("/model-info")
    def model_info():
        started = time.perf_counter()
        return finish("model-info", 200, metadata(info), started)

    @app.post("/predict")
    def predict():
        started = time.perf_counter()
        payload = request.get_json(silent=True)
        try:
            body = score_request(model, info, payload)
        except ValueError as error:
            return finish("predict", 400, {"error": str(error)}, started)
        return finish("predict", 200, body, started)

    @app.get("/metrics")
    def metrics():
        requests.labels("metrics", "200").inc()
        LOGGER.info(
            "request endpoint=metrics status=200 model_version=%s",
            info.get("model_version"),
        )
        return generate_latest(registry), 200, {"Content-Type": "text/plain; version=0.0.4; charset=utf-8"}

    return app


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    create_app().run(host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
