import json

import mlflow
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from src import registry
from src.data import FEATURES


@pytest.fixture
def store(tmp_path, monkeypatch):
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    experiment = mlflow.create_experiment("registry", artifact_location=(tmp_path / "artifacts").as_uri())
    client = registry.client()

    def register(roc_auc, risk_recall, gate="passed"):
        frame = pd.DataFrame([[1.0] * len(FEATURES), [2.0] * len(FEATURES)], columns=list(FEATURES))
        model = DummyClassifier(strategy="prior").fit(frame, [0, 1])
        with mlflow.start_run(experiment_id=experiment) as run:
            mlflow.log_params({"algorithm": "dummy", "risk_threshold": 0.5})
            mlflow.log_metrics({"test_roc_auc": roc_auc, "test_risk_recall": risk_recall})
            mlflow.set_tags({"quality_gate": gate, "code_version": "abc", "dvc_version": "d1",
                             "dataset_sha256": "s1", "feature_repo_version": "f1"})
            mlflow.sklearn.log_model(model, "model")
        version = mlflow.register_model(f"runs:/{run.info.run_id}/model", registry.MODEL_NAME)
        client.set_model_version_tag(registry.MODEL_NAME, version.version, "approval_status", "pending_review")
        return str(version.version)

    return client, register


def test_pending_version_is_held(store):
    client, register = store
    version = register(0.70, 0.90)
    assert registry.decision(client, version)["action"] == "hold"


def test_failed_gate_cannot_be_approved(store):
    client, register = store
    version = register(0.50, 0.40, gate="failed")
    with pytest.raises(SystemExit, match="quality gate is failed"):
        registry.approve(client, version, "reviewer")


def test_failed_metrics_are_rejected_even_if_tagged_approved(store):
    client, register = store
    version = register(0.50, 0.40)
    registry.approve(client, version, "reviewer")
    assert registry.decision(client, version)["action"] == "reject"


def test_first_approved_version_promotes(store):
    client, register = store
    version = register(0.70, 0.90)
    registry.approve(client, version, "reviewer")
    result = registry.decision(client, version)
    assert result["action"] == "promote"
    assert result["champion"] is None


def test_candidate_is_compared_with_the_champion(store):
    client, register = store
    first = register(0.72, 0.90)
    registry.approve(client, first, "reviewer")
    registry.mark_deployed(client, first, "sha-one")
    weaker = register(0.68, 0.95)
    registry.approve(client, weaker, "reviewer")
    result = registry.decision(client, weaker)
    assert result["action"] == "reject"
    assert result["champion"] == first
    stronger = register(0.80, 0.90)
    registry.approve(client, stronger, "reviewer")
    assert registry.decision(client, stronger)["action"] == "promote"


def test_rollback_restores_the_previous_champion(store):
    client, register = store
    first = register(0.72, 0.90)
    registry.mark_deployed(client, first, "sha-one")
    second = register(0.80, 0.90)
    registry.mark_deployed(client, second, "sha-two")
    assert str(registry.champion(client).version) == second
    result = registry.rollback(client)
    assert result == {"version": first, "image_tag": "sha-one", "replaced": second}
    assert str(registry.champion(client).version) == first


def test_rollback_without_history_fails(store):
    client, register = store
    registry.mark_deployed(client, register(0.72, 0.90), "sha-one")
    with pytest.raises(SystemExit, match="no previous champion"):
        registry.rollback(client)


def test_export_writes_the_serving_contract(store, tmp_path):
    client, register = store
    version = register(0.72, 0.90)
    registry.approve(client, version, "reviewer")
    registry.export(client, version, tmp_path / "model")
    info = json.loads((tmp_path / "model" / "model_info.json").read_text())
    assert info["model_version"] == version
    assert info["approval_status"] == "approved"
    assert info["features"] == list(FEATURES)
    assert info["test"] == {"roc_auc": 0.72, "risk_recall": 0.90}
    assert (tmp_path / "model" / "model.joblib").is_file()

    from src.api import create_app

    app = create_app(tmp_path / "model" / "model.joblib", tmp_path / "model" / "model_info.json")
    response = app.test_client().get("/model-info")
    assert response.status_code == 200
    assert response.get_json()["model_version"] == version
