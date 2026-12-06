# Water Quality Risk Prediction Platform

We use public water chemistry measurements to estimate the risk that a sample
belongs to the class labelled unsuitable for drinking. The output is for a
course demonstration. Water safety decisions require accredited testing.

## Team responsibilities

**Member 1, Zayan Mehmood (23L-2628):** Dataset, validation, preprocessing, Feast,
DVC and DagsHub, model training, tuning, evaluation, MLflow, the training
workflow in Airflow and Kubeflow, the local Flask API in `src/api.py`, and the
source for the serving and deployment files listed below. Owns the tests for
these components. GitHub Actions has not been pushed, and the containers,
cluster, and AWS stack have not been run.

**Member 2, Anas Waheed (23L-2610):** Assigned BentoML, Docker Compose, the
remote Actions run, AWS, Kubernetes inference, and Prometheus, Grafana and
CloudWatch. He has no commits. The files for those parts are in this checkout
so the design can be read. They were not executed.

Both members review the shared interface, integrate the system, assemble the
report and take part in the demonstration.

## Reproduce the training run

From the repository root, use Python 3.11.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
dvc pull
dvc repro
MPLBACKEND=Agg python -m src.workflow
python -m pytest -q --ignore=tests/orchestration
ruff check .
```

If DagsHub access is still being set up, use the source archive in the
[training handoff](docs/training.md), then start with `dvc repro`.

The workflow retrieves the nine measurements from Feast, uses three
stratified data splits and tunes logistic regression and random forest.
Validation ROC AUC selects the winner. The held out test set checks
whether the candidate meets the ROC AUC and risk recall limits in
`configs/training.json`.

Each run records the Git commit, DVC hash, dataset SHA256, feature definitions
hash, algorithm, parameters, scores, duration and model in MLflow. A passing
candidate is registered for review. A failed candidate produces an evaluation
report and exits with a failure status.

```sh
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000 to view the experiment and registry.
The run writes `artifacts/results/evaluation.json` and, if it passes,
`artifacts/candidate/model.joblib` and `artifacts/candidate/model_info.json`.

To demonstrate Feast online retrieval, run
`python -m src.features data/raw/water_potability.csv artifacts/offline.parquet --demo`.

## Serve a local prediction

The API loads `artifacts/candidate/model.joblib` and `model_info.json`.
It does not log the measurement values.

```sh
gunicorn -b 127.0.0.1:8000 --workers 1 'src.api:create_app()'
```

`GET /health` reports status. `GET /model-info` returns the version, threshold
and feature order. `POST /predict` accepts the nine measurements as JSON and
returns `risk_score` and `risk_flag`. A missing or invalid field returns HTTP
400. `GET /metrics` exposes request counts and prediction latency in
Prometheus text format. pH, sulfate and trihalomethanes may be JSON null.
The other six fields are required.

## Files that are written and have not been run

These files are in the tree. This machine did not build the API image, start
Compose, apply the Kubernetes manifests, package a Bento, or create AWS
resources.

| Path | What it is |
| --- | --- |
| `docker/Dockerfile.api` | API image. The model is mounted, not copied. |
| `docker-compose.yml` | API, Prometheus, and Grafana. |
| `serving/service.py`, `bentofile.yaml` | BentoML wrapper around the same scorer. |
| `k8s/api-deployment.yaml`, `k8s/api-service.yaml` | Two replicas, `/health` probes, Service port 80. |
| `monitoring/` | Prometheus scrape, error-rate and latency alerts, Grafana dashboard. |
| `src/drift.py` | Missingness and mean-shift check. Used by the Airflow task when `WATER_DRIFT_BATCH` is set. |
| `src/promotion.py` | Hold, reject, or promote. The saved model is `pending_review`, so the command exits 1. |
| `scripts/rollback.sh` | `kubectl rollout undo`, and an ECS task-definition rollback when those variables are set. |
| `infra/aws/stack.yml` | ECR, CloudWatch log group, Fargate task at 256 CPU and 512 MiB, budget alarm. |
| `.github/workflows/ci.yml` | Lint, pytest, `pip-audit` on `requirements_serving.txt`, API image build with `push: false`. |
| `.github/workflows/deploy.yml` | Manual deploy. It calls the promotion command before any registry push. |

```sh
python -m pytest -q tests/test_drift.py tests/test_promotion.py tests/test_delivery.py tests/test_api.py
python -m src.promotion artifacts/candidate/model_info.json
```

The promotion command is expected to print `hold` and exit 1 while the
registry tag remains `pending_review`.

See [dataset notes](docs/dataset.md) for the source and feature definitions,
and [the training handoff](docs/training.md) for DagsHub, version recovery,
Airflow and Kubeflow, and the serving contract.

The [technical report](docs/Water%20Quality%20Risk%20Prediction%20Report.docx)
contains diagrams, local evidence and the remaining demonstration steps.
