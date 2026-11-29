# Water Quality Risk Prediction Platform

We use public water chemistry measurements to estimate the risk that a sample
belongs to the class labelled unsuitable for drinking. The output is for a
course demonstration. Water safety decisions require accredited testing.

## Team responsibilities

**Member 1, Zayan Mehmood (23L-2628):** Dataset, validation, preprocessing, Feast,
DVC and DagsHub, model training, tuning, evaluation, MLflow, and the training
workflow in Airflow and Kubeflow. Owns tests for these components.

**Member 2, Anas Waheed (23L-2610):** Flask and BentoML, Docker and Compose for serving, GitHub Actions
and security scans, AWS deployment, inference scaling in Kubernetes, and
Prometheus, Grafana and CloudWatch. Owns API and deployment tests, feedback,
drift alerts, and the retraining and rollback demonstration using the shared
training workflow.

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

See [dataset notes](docs/dataset.md) for the source and feature definitions,
and [the training handoff](docs/training.md) for DagsHub, version recovery,
Airflow and Kubeflow, and the serving contract.

The [technical report](docs/Water%20Quality%20Risk%20Prediction%20Report.docx)
contains diagrams, local evidence and the remaining demonstration steps.
