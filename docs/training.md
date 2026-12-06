# Training and team handoff

## Dataset and DagsHub

Connect the GitHub project in DagsHub. Use the DVC endpoint and authentication
commands from the repository Remote dialog. The Git repository already has
a default HTTP remote named `dagshub`. Configure user and token locally.
Enter credentials outside a recorded terminal and keep them out of Git.

```sh
dvc remote modify --local dagshub auth basic
dvc remote modify --local dagshub user "$DAGSHUB_USERNAME"
dvc remote modify --local dagshub password "$DAGSHUB_TOKEN"
dvc push -r dagshub
```

To populate a new checkout from the public dataset if DagsHub is unavailable,
download the original release from Kaggle and extract the CSV, or use the
archived copy below. Confirm the data matches the committed pointer.

```sh
curl -fL 'https://raw.githubusercontent.com/l1ly-yan/water-potability-repo/d32f98f3adc63bfca74597a4c082b87c59fd503b/water_potability.csv' -o data/raw/water_potability.csv
dvc status
```

The expected SHA256 begins with `904004bde729`. To check both data revisions,
use a fresh clone. Check out commit `e761f38`, run
`dvc pull -r dagshub data/raw/water_potability.csv.dvc` and validate with
`python -m src.data data/raw/water_potability.csv`. Repeat on `e9e6bf6`.
The first commit holds a stratified pilot sample and the second holds the full
release. To upload the pilot to a new DagsHub repository, run
`dvc push -r dagshub --all-commits` on the member branch from the machine that
built the snapshots.

The hosted remote was verified from separate clean checkouts for both raw
revisions and the processed feature file. Each downloaded file matched its
local SHA256 fingerprint. On macOS, if Python reports a certificate chain
error and the system certificate bundle trusts the connection, run the
command with `SSL_CERT_FILE=/etc/ssl/cert.pem`.

To resolve a conflicting pointer, agree which actual dataset belongs on the
branch, pull that revision from DVC and use its pointer, or generate a new
combined dataset and run `dvc add` again. Keep data hashes intact. Recheck
`dvc status`, rerun `dvc repro` and commit the resolved pointer and lock.
Review the pull request with the other team member before merging.

With a connected DagsHub repository you can export `MLFLOW_TRACKING_URI`
with the repository MLflow URL, plus `MLFLOW_TRACKING_USERNAME` and
`MLFLOW_TRACKING_PASSWORD`, before the local run. The default backend is
the local SQLite registry.

## Airflow and Kubeflow

The Airflow DAG fetches and validates the configured source, verifies its
DVC hash, submits the Kubeflow job and checks the final run state. Each
Kubeflow pod uses the same tagged image. The first pod checks the Airflow
fingerprint and uses Feast to create the split data. The next pods tune the
models and write the held out evaluation. Only the pass branch can package
and register a candidate. The fail branch marks the run failed.

Use a standalone Kubeflow Pipelines installation on kind or Minikube.
Follow the [official installation guide](https://www.kubeflow.org/docs/components/pipelines/operator-guides/installation/)
on a Linux AMD64 host or an existing course cluster. Check that the stock
images support the node architecture before installing. Ensure pods can reach the dataset over HTTPS, the MLflow server
over its internal service URL, and the configured artifact store. Run MLflow
with a persistent SQLite file and served artifacts for the local demonstration.
For a shared environment, use a durable database, an artifact bucket and
private access. Keep credentials in the cluster or an identity provider.

For the training image build alone, plan for 10 GiB free on the volume that
holds Docker data. For a fresh local cluster with standalone Kubeflow
Pipelines and MLflow, plan for 20 to 25 GiB free. These are estimates for
pulled images, build layers and artifacts. On Docker Desktop, check host
free space and the disk usage limit under Settings, Resources, Advanced.

Build and import the training image in the Kubernetes cluster that runs
Kubeflow. This example uses a kind cluster called `kubeflow`.

```sh
export WATER_CODE_VERSION="$(git rev-parse HEAD)"
export WATER_TRAINING_IMAGE="water-training:${WATER_CODE_VERSION}"
docker build -f docker/Dockerfile.ml --build-arg WATER_IMAGE_VERSION="$WATER_CODE_VERSION" -t "$WATER_TRAINING_IMAGE" .
kind load docker-image "$WATER_TRAINING_IMAGE" --name kubeflow
kubectl run mlflow -n kubeflow --image="$WATER_TRAINING_IMAGE" --image-pull-policy=IfNotPresent --port=5000 --command -- mlflow server --backend-store-uri sqlite:////tmp/mlflow.db --artifacts-destination /tmp/mlartifacts --host 0.0.0.0
kubectl expose pod mlflow -n kubeflow --port=5000 --target-port=5000
```

The example MLflow pod keeps files for the life of the pod. Use persistent
storage for any runs the team needs to retain. Keep both services private and
use port forwarding for the local demonstration.

Use Airflow 2.11 in a separate Python 3.11 environment.

```sh
python3.11 -m venv .venv_orchestration
source .venv_orchestration/bin/activate
python -m pip install 'apache-airflow==2.11.0' --constraint 'https://raw.githubusercontent.com/apache/airflow/constraints-2.11.0/constraints-3.11.txt'
python -m pip install -r requirements_orchestration.txt
python -m pipelines.kubeflow.pipeline
python -m pytest -q tests/orchestration
```

Set `AIRFLOW_HOME` to a private writable location. From this repository
export these settings for the Airflow scheduler and worker.

```sh
export PYTHONPATH="$PWD"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/pipelines/airflow/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export KFP_HOST=http://127.0.0.1:8080
export WATER_SOURCE_URL=https://raw.githubusercontent.com/l1ly-yan/water-potability-repo/d32f98f3adc63bfca74597a4c082b87c59fd503b/water_potability.csv
export WATER_CODE_VERSION="$(git rev-parse HEAD)"
export WATER_CLUSTER_MLFLOW_URI=http://mlflow.kubeflow.svc.cluster.local:5000
airflow db migrate
airflow dags list-import-errors
airflow dags test water_quality_training
```

Use `kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8080:80` for the
example KFP address. Start the Airflow scheduler for scheduled runs or set
`WATER_SCHEDULE` for a different cadence. The default is daily at 06:00 UTC.
Use `airflow dags unpause water_quality_training` before scheduled or manual
runs. Record the Airflow task graph, Kubeflow run graph, evaluation and
registry version after the run. A dataset revision needs an updated DVC
pointer and reachable immutable source.

## Serving contract

Use `model.joblib` and `model_info.json` only from a trusted artifact store.
The model expects a pandas DataFrame ordered by the `features` list.
`predict_proba(frame)[:, 1]` gives the estimated risk of the unsuitable
class. Compare the score to `risk_threshold` for the flag. Each artifact
includes the learned imputer and the fitted classifier.

A reviewer must compare the candidate with the currently deployed version
on the same evaluation set, check the gate and record approval in the
registry with `python -m src.registry approve <version> --reviewer <name>`.
`python -m src.registry decide <version>` then repeats the gate, checks the
approval, and compares the held-out ROC AUC with the `champion` alias, which
marks the deployed version. A new version stays `pending_review` until
approved. The local Flask API in
`src/api.py` loads that candidate, validates the nine fields, and records the
model version and request latency at `GET /metrics` without writing the
measurements to the log.

`serving/service.py` wraps that same scorer for BentoML. `docker/Dockerfile.api`
copies the exported model from `model/` into the image, and
`docker-compose.yml` runs that image beside Prometheus and Grafana.
`k8s/api-deployment.yaml` asks for two replicas and HTTP probes on `/health`.
`infra/aws/stack.yml` is the CloudFormation stack for ECR, a 14-day CloudWatch
log group, one small Fargate task, and a monthly budget alarm. None of those
were started here: no image build, no `kubectl apply`, and no AWS account.

`.github/workflows/ci.yml` lints, tests and runs `pip-audit` on
`requirements_serving.txt`. Only when both pass does it build the API image
with a throwaway model and smoke-test the running container.
`.github/workflows/deploy.yml` is manual and takes a registry version. It runs
`python -m src.registry decide`, which exits 1 for a failing, unapproved or
weaker version, exports the model, waits for a reviewer on the `production`
environment, and only then assumes `secrets.AWS_ROLE_ARN`, pushes to ECR and
updates Fargate. The last job moves `champion` to the deployed version.

`src/drift.py` compares missingness and means with a reference batch.
The Airflow task `gate_on_drift` prints a line and continues when
`WATER_DRIFT_BATCH` is unset. When the variable is set and the batch has
drifted, the task fails before Kubeflow is submitted. `scripts/rollback.sh`
is the rollback command for the Deployment and, when the ECS variables are
set, for the previous task definition. New lab outcomes can supply labels
for performance monitoring.

## Project risks

A false safe prediction could delay lab testing. Keep the output framed
as a risk estimate and send high risk samples for lab follow up. The public
dataset lacks site, time and demographic context. Validate with independent
local data before using the model outside class. Missing measurements can
shift between laboratories. Watch missingness and feature drift and stop
promotion if checks fail. Only load model files from approved sources.
Use locally stored or short lived credentials, keep cloud access narrow
and avoid retaining raw request payloads.
