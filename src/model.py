import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import FEATURES, LABEL
from src.features import historical_features, open_store

MODEL_NAME = "water_quality_risk"


def configuration(path):
    return json.loads(Path(path).read_text())


def split_dataset(source, output, config):
    with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        history = historical_features(open_store(source, directory), source)
    labels = 1 - history[LABEL].astype(int)
    data = history[list(FEATURES)].assign(risk=labels)
    train, remainder = train_test_split(
        data, test_size=0.4, stratify=labels, random_state=config["seed"]
    )
    validation, test = train_test_split(
        remainder, test_size=0.5, stratify=remainder["risk"], random_state=config["seed"]
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        part.to_parquet(output / f"{name}.parquet", index=False)
    print(f"split rows: train {len(train)}, validation {len(validation)}, test {len(test)}")


def partition(directory, name):
    data = pd.read_parquet(Path(directory) / f"{name}.parquet")
    return data[list(FEATURES)], data["risk"]


def classifier_pipeline(classifier, scale="passthrough"):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", scale),
        ("classifier", classifier),
    ])


def measurements(model, inputs, labels, threshold):
    risk = model.predict_proba(inputs)[:, 1]
    flags = (risk >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(labels, risk),
        "average_precision": average_precision_score(labels, risk),
        "balanced_accuracy": balanced_accuracy_score(labels, flags),
        "risk_recall": recall_score(labels, flags),
    }, flags


def tracking(experiment=True):
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    if experiment:
        mlflow.set_experiment("water_quality")


def git_version():
    if commit := os.environ.get("WATER_CODE_VERSION"):
        return commit
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def tune(splits, output, config, provenance):
    tracking()
    train, labels = partition(splits, "train")
    validation, validation_labels = partition(splits, "validation")
    seed = config["seed"]
    models = {
        "logistic_regression": classifier_pipeline(
            LogisticRegression(max_iter=1000, random_state=seed), StandardScaler()
        ),
        "random_forest": classifier_pipeline(
            RandomForestClassifier(n_estimators=200, random_state=seed)
        ),
    }
    records = []
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        with mlflow.start_run(run_name=name) as run:
            search = GridSearchCV(
                model, config["models"][name], scoring="roc_auc",
                cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=seed),
                error_score="raise",
            )
            started = perf_counter()
            search.fit(train, labels)
            duration = perf_counter() - started
            scores, flags = measurements(
                search.best_estimator_, validation, validation_labels, config["risk_threshold"]
            )
            mlflow.set_tags(provenance)
            mlflow.log_params({
                **search.best_estimator_.named_steps["classifier"].get_params(),
                "algorithm": name, "seed": seed, "cv_folds": 3,
                "risk_threshold": config["risk_threshold"],
            })
            mlflow.log_metrics({
                **{f"validation_{key}": value for key, value in scores.items()},
                "cv_roc_auc": search.best_score_, "training_seconds": duration,
            })
            mlflow.log_dict(search.best_params_, "best_params.json")
            display = ConfusionMatrixDisplay(confusion_matrix(validation_labels, flags, labels=[0, 1]))
            display.plot()
            mlflow.log_figure(display.figure_, "validation_confusion_matrix.png")
            mlflow.sklearn.log_model(
                search.best_estimator_, "model",
                signature=infer_signature(train, search.best_estimator_.predict_proba(train)),
            )
            joblib.dump(search.best_estimator_, output / f"{name}.joblib")
            records.append({"algorithm": name, "run_id": run.info.run_id, **scores})
            print(f"{name}: validation roc auc {scores['roc_auc']:.3f}")
    (output / "runs.json").write_text(json.dumps(records, indent=2))


def passes_gate(metrics, config):
    return bool(
        metrics["roc_auc"] >= config["minimum_roc_auc"]
        and metrics["risk_recall"] >= config["minimum_risk_recall"]
    )


def evaluate(splits, candidates, output, config, provenance):
    tracking()
    candidates, output = Path(candidates), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = json.loads((candidates / "runs.json").read_text())
    selected = max(records, key=lambda record: record["roc_auc"])
    model = joblib.load(candidates / f"{selected['algorithm']}.joblib")
    test, labels = partition(splits, "test")
    metrics, flags = measurements(model, test, labels, config["risk_threshold"])
    eligible = passes_gate(metrics, config)
    with mlflow.start_run(run_id=selected["run_id"]):
        mlflow.log_metrics({f"test_{key}": value for key, value in metrics.items()})
        mlflow.log_params({key: value for key, value in config.items() if key.startswith("minimum_")})
        mlflow.set_tag("quality_gate", "passed" if eligible else "failed")
        display = ConfusionMatrixDisplay(confusion_matrix(labels, flags, labels=[0, 1]))
        display.plot()
        mlflow.log_figure(display.figure_, "test_confusion_matrix.png")
    report = {
        **provenance, "selected": selected["algorithm"], "run_id": selected["run_id"],
        "validation": records, "test": metrics, "eligible": eligible,
        "test_confusion_matrix": confusion_matrix(labels, flags, labels=[0, 1]).tolist(),
        "risk_threshold": config["risk_threshold"],
        "minimum_roc_auc": config["minimum_roc_auc"],
        "minimum_risk_recall": config["minimum_risk_recall"],
        "features": list(FEATURES),
    }
    (output / "evaluation.json").write_text(json.dumps(report, indent=2))
    print(f"test roc auc {metrics['roc_auc']:.3f}, risk recall {metrics['risk_recall']:.3f}")
    print(f"quality gate: {'passed' if eligible else 'failed'}")
    return eligible


def package(candidates, results, output):
    import shutil

    tracking(experiment=False)
    output, results = Path(output), Path(results)
    output.mkdir(parents=True, exist_ok=True)
    report = json.loads((results / "evaluation.json").read_text())
    if not report["eligible"] or not passes_gate(report["test"], report):
        raise ValueError("evaluation gate closed before registration")
    version = mlflow.register_model(f"runs:/{report['run_id']}/model", MODEL_NAME)
    client = mlflow.MlflowClient()
    client.set_model_version_tag(MODEL_NAME, version.version, "approval_status", "pending_review")
    report["model_name"] = MODEL_NAME
    report["model_version"] = version.version
    report["approval_status"] = "pending_review"
    shutil.copyfile(Path(candidates) / f"{report['selected']}.joblib", output / "model.joblib")
    (output / "model_info.json").write_text(json.dumps(report, indent=2))
    print(f"registered {MODEL_NAME} version {version.version}, pending review")
