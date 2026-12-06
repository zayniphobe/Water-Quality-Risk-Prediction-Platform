# Water Quality Risk Prediction Platform

We use public water chemistry measurements to estimate the risk that a sample
belongs to the class labelled unsuitable for drinking. The output is for a
course demonstration. Water safety decisions require accredited testing.

## Team responsibilities

**Member 1, Zayan Mehmood (23L-2628):** Dataset, validation, preprocessing, Feast,
DVC and DagsHub, model training, tuning, evaluation, MLflow, the training
workflow in Airflow and Kubeflow, the local Flask API in `src/api.py`, and the
source for the serving and deployment files listed below. Owns the tests for
these components. The current status of every part is in
[What has been run](#what-has-been-run).

**Member 2, Anas Waheed (23L-2610):** Assigned BentoML, Docker Compose, the
remote Actions run, AWS, Kubernetes inference, and Prometheus, Grafana and
CloudWatch. He has no commits. The files for those parts are in this checkout.
Which of them have been run is listed in [What has been run](#what-has-been-run).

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

## Model registry, approval and promotion

Use one shared MLflow registry so laptops and GitHub Actions see the same
versions. Point every machine at the DagsHub-hosted MLflow server before
training (credentials stay in your shell, never in Git):

```sh
export MLFLOW_TRACKING_URI=https://dagshub.com/zayniphobe/Water-Quality-Risk-Prediction-Platform.mlflow
export MLFLOW_TRACKING_USERNAME=<dagshub user>
export MLFLOW_TRACKING_PASSWORD=<dagshub token>
MPLBACKEND=Agg python -m src.workflow   # registers a new version as pending_review
```

`src/registry.py` drives the rest of the lifecycle. The `champion` alias marks
the version that is currently deployed.

```sh
python -m src.registry status                       # versions, gate, approval, aliases
python -m src.registry approve 3 --reviewer "Name"  # refused if the quality gate failed
python -m src.registry decide 3                     # exit 0 only for promote
python -m src.registry export 3 --output model      # model.joblib + model_info.json
python -m src.registry mark-deployed 3 --image-tag <tag>
python -m src.registry rollback                     # champion back to the previous version
```

`decide` rejects a version whose held-out metrics miss the limits in
`configs/training.json`, holds one that has no reviewer approval, and rejects
an approved one whose test ROC AUC is below the current champion.

The API image bakes the exported model in from `model/`, so the same image runs
in Compose, Kubernetes and ECS without a volume:

```sh
python -m src.registry export 3 --output model
docker build -f docker/Dockerfile.api -t water-api:local .
```

`.github/workflows/deploy.yml` is started by hand with a `model_version`. It
reruns CI, runs `decide` and `export`, waits for a reviewer on the `production`
environment, pushes the image to ECR tagged `<commit>-v<version>`, updates the
Fargate service, and then moves `champion` to that version.

GitHub settings the deploy needs (names only):

| Kind | Name |
| --- | --- |
| Variable | `MLFLOW_TRACKING_URI`, `AWS_REGION`, `ALLOWED_CIDR`, `BUDGET_EMAIL` |
| Secret | `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`, `AWS_ROLE_ARN` |
| Environment | `production`, with required reviewers |

## Docker Compose, monitoring and Kubernetes

```sh
echo "GRAFANA_ADMIN_PASSWORD=<choose one>" > .env    # git-ignored
docker compose up -d --build                         # API :8000, Prometheus :9090, Grafana :3000
python -m scripts.traffic --minutes 5 --error-share 0.5   # drives the error-rate alert
```

[monitoring/README.md](monitoring/README.md) covers the metrics, the
dashboard, the alerts and how to investigate one.
[k8s/README.md](k8s/README.md) covers the minikube deployment, the probes, the
failure and scaling demonstration, load balancing, and the limitations.

## What has been run

| Part | Status | Evidence |
| --- | --- | --- |
| Training, Feast, MLflow registration | Run locally and in the training container | `docs/evidence/`, report figures |
| Registry approve, decide, export | Run on version 1 (local MLflow) | `docs/evidence/registry/lifecycle.txt` |
| CI: lint, tests, `pip-audit`, image build and smoke test | Runs on every push and pull request | GitHub Actions |
| API image and Docker Compose (API, Prometheus, Grafana) | Run locally | `docs/evidence/monitoring/` |
| Prometheus scrape, Grafana dashboard, alert firing and resolving | Run locally | `docs/evidence/monitoring/` |
| Kubernetes: 2 replicas, probes, restart, replacement, scaling | Run on minikube | `docs/evidence/kubernetes/demo.txt` |
| Airflow → Kubeflow on a cluster | Not yet run end to end | |
| BentoML packaging | Not yet run | |
| AWS (ECR, Fargate, CloudWatch, budget) and `deploy.yml` | Not yet run; needs the AWS account set up | |
| Drift-triggered retraining, feedback labels, rollback demo | Not yet run | |

| Path | What it is |
| --- | --- |
| `docker/Dockerfile.api` | API image. The model is copied in from `model/`. |
| `docker-compose.yml` | API, Prometheus, and Grafana, on localhost only. |
| `serving/service.py`, `bentofile.yaml` | BentoML wrapper around the same scorer. |
| `k8s/` | Namespace, two-replica Deployment with startup, readiness and liveness probes, Service on port 80. |
| `monitoring/` | Prometheus scrape and alerts, Grafana datasource, dashboard and alert rule. |
| `scripts/traffic.py` | Healthy or degraded prediction traffic for the monitoring demonstration. |
| `src/drift.py` | Missingness and mean-shift check. Used by the Airflow task when `WATER_DRIFT_BATCH` is set. |
| `src/registry.py`, `src/promotion.py` | Approval, promotion decision, export, champion alias and rollback. |
| `scripts/rollback.sh` | `kubectl rollout undo`, and an ECS task-definition rollback when those variables are set. |
| `infra/aws/stack.yml` | ECR, CloudWatch log group, Fargate task at 256 CPU and 512 MiB, budget alarm. |
| `.github/workflows/ci.yml` | Lint, pytest, `pip-audit` on `requirements_serving.txt`. The API image is built only after both pass, then started and smoke-tested with a throwaway model. |
| `.github/workflows/deploy.yml` | Manual deploy of one registry version. `src.registry decide` runs before any push to ECR. |

See [dataset notes](docs/dataset.md) for the source and feature definitions,
and [the training handoff](docs/training.md) for DagsHub, version recovery,
Airflow and Kubeflow, and the serving contract.

The [technical report](docs/Water%20Quality%20Risk%20Prediction%20Report.docx)
contains diagrams, local evidence and the remaining demonstration steps.
