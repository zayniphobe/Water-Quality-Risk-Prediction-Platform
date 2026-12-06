import json
import logging
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.api import create_app
from src.data import FEATURES


def fitted_model():
    rows = []
    for index in range(6):
        row = {name: float(index + 1) for name in FEATURES}
        row["ph"] = 6.5 + index * 0.4
        rows.append(row)
    frame = pd.DataFrame(rows)
    labels = [0, 0, 0, 1, 1, 1]
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", LogisticRegression(max_iter=200)),
    ])
    return model.fit(frame, labels)


def info_for(version="test"):
    return {
        "model_name": "water_quality_risk",
        "model_version": version,
        "approval_status": "pending_review",
        "selected": "logistic_regression",
        "risk_threshold": 0.5,
        "features": list(FEATURES),
        "code_version": "test",
        "dvc_version": "test",
        "dataset_sha256": "test",
    }


@pytest.fixture
def client(tmp_path):
    model_path = tmp_path / "model.joblib"
    info_path = tmp_path / "model_info.json"
    joblib.dump(fitted_model(), model_path)
    info_path.write_text(json.dumps(info_for()))
    app = create_app(model_path, info_path)
    app.testing = True
    return app.test_client()


def sample_body(**overrides):
    body = {name: 7.0 for name in FEATURES}
    body.update(overrides)
    return body


def test_health_and_model_metadata(client):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.get_json() == {"status": "ok"}
    info = client.get("/model-info")
    assert info.status_code == 200
    payload = info.get_json()
    assert payload["model_name"] == "water_quality_risk"
    assert payload["model_version"] == "test"
    assert payload["approval_status"] == "pending_review"
    assert payload["features"] == list(FEATURES)


def test_valid_prediction_uses_the_threshold(client):
    response = client.post("/predict", json=sample_body())
    assert response.status_code == 200
    body = response.get_json()
    assert 0 <= body["risk_score"] <= 1
    assert body["risk_flag"] is (body["risk_score"] >= body["risk_threshold"])
    assert body["model_version"] == "test"
    assert "ph" not in body


def test_optional_null_is_accepted(client):
    response = client.post("/predict", json=sample_body(Sulfate=None))
    assert response.status_code == 200


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"Hardness": None}, "missing field Hardness"),
        ({"Hardness": "high"}, "invalid field Hardness"),
        ({"ph": 15}, "invalid field ph"),
        ({"Solids": -1}, "invalid field Solids"),
        ({"note": 1}, "unexpected field note"),
    ],
)
def test_invalid_requests_are_rejected(client, changes, message):
    body = sample_body()
    body.update(changes)
    response = client.post("/predict", json=body)
    assert response.status_code == 400
    assert response.get_json()["error"] == message


def test_missing_field_and_non_object(client):
    incomplete = sample_body()
    del incomplete["Turbidity"]
    missing = client.post("/predict", json=incomplete)
    assert missing.status_code == 400
    assert missing.get_json()["error"] == "missing field Turbidity"
    foreign = client.post("/predict", json=["not", "an", "object"])
    assert foreign.status_code == 400
    assert foreign.get_json()["error"] == "request body must be an object"


def test_metrics_count_the_prediction(client):
    assert client.post("/predict", json=sample_body()).status_code == 200
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    text = metrics.get_data(as_text=True)
    assert 'water_api_requests_total{endpoint="predict",status="200"}' in text
    assert "water_prediction_latency_seconds" in text
    assert 'model_version="test"' in text
    assert "water_predictions_total{" in text


def test_metrics_record_the_loaded_model_and_rejections(client):
    client.post("/predict", json=sample_body(Hardness="high"))
    client.post("/predict", json=sample_body(note=1))
    client.post("/predict", json=["not", "an", "object"])
    text = client.get("/metrics").get_data(as_text=True)
    assert (
        'water_model_info{approval_status="pending_review",model_name="water_quality_risk",'
        'model_version="test"} 1.0'
    ) in text
    assert 'water_invalid_requests_total{reason="invalid"} 1.0' in text
    assert 'water_invalid_requests_total{reason="unexpected"} 1.0' in text
    assert 'water_invalid_requests_total{reason="body"} 1.0' in text
    assert "note" not in text


def test_logs_keep_the_measurements_out(client, caplog):
    marked = sample_body(ph=6.54321)
    with caplog.at_level(logging.INFO, logger="water.api"):
        response = client.post("/predict", json=marked)
    assert response.status_code == 200
    assert "6.54321" not in caplog.text
    assert "model_version=test" in caplog.text


def test_saved_candidate_serves_a_real_row():
    model_path = Path("artifacts/candidate/model.joblib")
    info_path = Path("artifacts/candidate/model_info.json")
    if not model_path.is_file():
        pytest.skip("saved candidate is local")
    import pandas as pd

    app = create_app(model_path, info_path)
    app.testing = True
    client = app.test_client()
    row = pd.read_csv("data/raw/water_potability.csv").dropna().iloc[0]
    response = client.post("/predict", json={name: float(row[name]) for name in FEATURES})
    assert response.status_code == 200
    body = response.get_json()
    assert body["model_version"] == json.loads(info_path.read_text())["model_version"]
    assert 0 <= body["risk_score"] <= 1
