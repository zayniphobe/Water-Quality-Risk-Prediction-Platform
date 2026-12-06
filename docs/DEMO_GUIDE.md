# Evaluation demo guide

A walkthrough for the evaluation, in rubric order. Each section lists what to
open, what to run (PowerShell, from the repository root), and what to say.
Status: **Done** = implemented and run, **Partial** = implemented but not
fully demonstrated, **Not done** = say so honestly and explain the design.

## 0. Before the evaluator arrives

```powershell
cd C:\Users\hp\Downloads\Water-Quality-Risk-Prediction-Platform
.venv\Scripts\Activate.ps1
docker compose ps                                   # api, prometheus, grafana: Up
docker compose -f pipelines/airflow/docker-compose.yml ps   # airflow: Up
kubectl get pods -n water                           # 2 API replicas
kubectl get pods -n kubeflow                        # Kubeflow Pipelines + mlflow
```

Open these tabs:

| Tool | Address | Login |
| --- | --- | --- |
| Flask API | http://127.0.0.1:8000/health | none |
| Grafana | http://127.0.0.1:3000/d/water-api | `admin`, password in `.env` (`GRAFANA_ADMIN_PASSWORD`) |
| Prometheus | http://127.0.0.1:9090/alerts and /targets | none |
| Airflow | http://127.0.0.1:8081 | `admin`, password: `docker compose -f pipelines/airflow/docker-compose.yml exec airflow cat /opt/airflow/standalone_admin_password.txt` |
| Kubeflow Pipelines UI | http://127.0.0.1:8080 | run `kubectl -n kubeflow port-forward svc/ml-pipeline-ui 8080:80` first |
| MLflow (cluster, Kubeflow runs) | http://127.0.0.1:5000 | run `kubectl -n kubeflow port-forward svc/mlflow 5000:5000` first |
| MLflow (local registry, v1 approved) | http://127.0.0.1:5001 | run `mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001` |
| GitHub | https://github.com/zayniphobe/Water-Quality-Risk-Prediction-Platform (Actions tab, PR #3) | |
| DagsHub | https://dagshub.com/zayniphobe/Water-Quality-Risk-Prediction-Platform | |

## Architecture in one minute

```
GitHub (code) ─┬─ DVC pointers ──► DagsHub storage (dataset versions)
               └─ Actions CI: ruff → pytest → pip-audit → image build + smoke test
Airflow DAG (daily 06:00 or manual)
  ingest_and_validate → gate_on_drift → submit_pipeline → wait_for_pipeline
                                              │ KFP API
Kubeflow Pipelines on minikube:  prepare (Feast + split) → train (tune 2 models)
  → evaluate (threshold gate) ─ pass → package (register in MLflow, pending_review)
                              └ fail → reject (run fails, nothing registered)
MLflow registry → reviewer `approve` → `decide` (gate + approval + beats champion)
  → `export` → API image (model baked in) → Compose / Kubernetes / ECS (deploy.yml)
Prometheus scrapes /metrics → Grafana dashboard + alert → investigate → retrain via Airflow
```

Automated: CI on every push/PR, the scheduled Airflow DAG, every Kubeflow
step, the quality gate, Prometheus/Grafana alerting.
Manual triggers: `deploy.yml` (workflow_dispatch), a manual DAG trigger.
Approval gates: `python -m src.registry approve` (human reviewer), the
`production` GitHub environment reviewer, and the champion comparison.

## Rubric walkthrough

### 1. Problem, data and modular ML (6), Done
- Problem: flag water samples at risk of being unsafe (Kaggle water potability, CC0, 3,276 rows, 9 chemistry features). Recall on the risk class matters because a false "safe" delays lab testing.
- Show modules: `src/data.py` (ingestion and validation), `src/features.py` (Feast), `src/model.py` (split, tune, evaluate, package), `src/api.py`, `src/registry.py`, `src/drift.py`.
- Config: `configs/training.json` (thresholds, grids). Dependencies: the `requirements*.txt` files.
- Run: `python -m src.data data/raw/water_potability.csv` (prints the validation report and SHA256).

### 2. Git, DVC and DagsHub (9), Done
- `git log --oneline --graph --all`, branches `member1` and `fix/ci-and-model-promotion`, PRs #2 and #3.
- `cat data/raw/water_potability.csv.dvc`, `cat .dvc/config` (DagsHub remote), `dvc status`, `dvc dag`.
- Recovery: commit `e761f38` is the 2,620-row pilot and `e9e6bf6` is the full 3,276-row release. Evidence is in report figures 4, 7 and 8. Live: `git checkout e761f38 -- data/raw/water_potability.csv.dvc; dvc pull` (needs DagsHub credentials: `dvc remote modify --local dagshub user/password`).
- Link to experiments: every MLflow run is tagged with `code_version` (git SHA), `dvc_version` (md5), `dataset_sha256` and `feature_repo_version`.
- Merge conflicts in `.dvc` files: `docs/training.md`, section "To resolve a conflicting pointer".

### 3. Feast (6), Done
- `feature_store/feature_repo/definitions.py` (entity `sample_id`, `water_readings` view, 1-day TTL) and `feature_store.yaml` (file offline store, SQLite online store).
- Run: `python -m src.features data/raw/water_potability.csv artifacts/offline.parquet --demo` shows offline retrieval, materialization and an online query.
- Tests: `pytest tests/test_features.py -q` covers parity, freshness and stale rejection.

### 4. Airflow (6), Done
- Open Airflow → `water_quality_training` → Graph: `ingest_and_validate → gate_on_drift → submit_pipeline → wait_for_pipeline`.
- Schedule `0 6 * * *` (env `WATER_SCHEDULE`), retries 1 with a 2-minute delay, `max_active_runs=1`.
- Validation: the download must match the DVC md5 and pass the schema and range checks before Kubeflow is called.
- Conditional: `gate_on_drift` closes the run when drift is detected. The Kubeflow run itself branches on the evaluation gate.
- Trigger live: the ▶ button, or `docker compose -f pipelines/airflow/docker-compose.yml exec airflow airflow dags trigger water_quality_training`. Show the task logs (they print the KFP run id).

### 5. Kubeflow Pipelines (6), Done
- Code: `pipelines/kubeflow/pipeline.py` (container components with typed inputs and outputs) and `steps.py`. Compiled: `compiled_pipeline.yaml`.
- KFP UI → Runs → the run Airflow started: prepare → train → evaluate → condition → package/reject.
- Every pod runs the same image, `water-training:<git sha>`. `prepare` refuses to run if the image commit differs from the requested commit.
- Outputs: `splits` (Dataset), `versions` (Artifact), `candidates` (Model), `results`, `eligible` (bool), which drives the If/Else branch.

### 6. MLflow and model selection (9), Done
- MLflow UI → experiment `water_quality`: runs for logistic regression and random forest with params, CV ROC AUC, validation and test metrics, `training_seconds`, confusion-matrix plots, model artifacts, and git/DVC/dataset tags.
- Selection: validation ROC AUC picks the model (RF 0.659 vs LR 0.499). The test gate requires ROC AUC ≥ 0.65 **and** risk recall ≥ 0.65. Result: 0.677 / 0.890, passed.
- Registry: `python -m src.registry status` (version, gate, approval, aliases). Evidence: `docs/evidence/registry/lifecycle.txt` (hold → approve → promote → export).

### 7. Testing and CI/CD (12), Partial
- `pytest -q --ignore=tests/orchestration`. Unit tests: `test_model`, `test_features`. Data: `test_data`. Model: `test_model`. API: `test_api`. Integration: `test_registry` export→API, `test_workflow`. Regression and gates: `test_promotion`, `test_model::test_evaluation_thresholds`.
- GitHub Actions `ci.yml`: push/PR → ruff → pytest → pip-audit; the image is built only after `[test, scan]`, then smoke-tested.
- Failed gate evidence: https://github.com/zayniphobe/Water-Quality-Risk-Prediction-Platform/actions/runs/47628420088 (pip-audit found 9 CVEs, so the run failed). Passing runs: PR #3 checks.
- Model gate failure: report figure 14 (a ROC AUC 1.00 requirement → exit 1, nothing registered), and `python -m src.registry decide 1` printing `hold` before approval.
- Secure auth: `deploy.yml` uses GitHub OIDC (`id-token: write`, `AWS_ROLE_ARN`). No keys are stored in the repo.
- **Not done:** `deploy.yml` has never run, because AWS isn't set up. No image has been pushed to a registry yet.

### 8. Docker, Flask, BentoML (10), Partial
- `docker/Dockerfile.api`: slim, non-root `nobody`, gunicorn, HEALTHCHECK, model baked from an approved export.
- `docker compose ps`. API demo:
  ```powershell
  curl.exe http://127.0.0.1:8000/health
  curl.exe http://127.0.0.1:8000/model-info
  curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{\"ph\":7.0,\"Hardness\":200,\"Solids\":20000,\"Chloramines\":7,\"Sulfate\":null,\"Conductivity\":400,\"Organic_carbon\":14,\"Trihalomethanes\":66,\"Turbidity\":4}'
  curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{\"ph\":7.0}'   # 400
  ```
- Logs record the endpoint, status and model version, never the measurements (`test_logs_keep_the_measurements_out`).
- BentoML: `serving/service.py` and `bentofile.yaml` reuse the same validated scorer. **Not packaged or run yet.** Explain the plan: `bentoml build`, then `bentoml containerize`, then promote the image through the same CI.
- Hugging Face: not used, because the data is tabular and a transformer adds no value here.

### 9. AWS (12), Not done
- Written and reviewed but **not deployed**: `infra/aws/stack.yml` (ECR with scan-on-push, a Fargate task at 0.25 vCPU / 512 MiB, a CloudWatch log group with 14-day retention, a security group restricted to `AllowedCidr`, a $10 budget alarm) and `deploy.yml` (OIDC, gate → ECR push → Fargate → champion).
- Say so honestly: the cloud account and OIDC role were not ready. The deployment path, cost controls and cleanup (scale to 0, then `aws cloudformation delete-stack --stack-name water-quality-api`) are documented.

### 10. Kubernetes (6), Done
- `kubectl -n water get deploy,pods,svc,endpoints` shows 2 replicas behind a ClusterIP Service.
- Probes: `kubectl -n water describe pod <pod>` (startup, readiness and liveness on `/health`).
- Live failure: `kubectl -n water delete pod <pod>` → a replacement appears. `kubectl -n water exec <pod> -- sh -c "kill 1"` → RESTARTS goes to 1.
- Scale: `kubectl -n water scale deploy/water-api --replicas=3`.
- Evidence and explanation: `docs/evidence/kubernetes/demo.txt` and `k8s/README.md` (load balancing is per connection through kube-proxy; limitations listed there).

### 11. Monitoring and retraining (6), Partial
- Grafana dashboard: up, model version, error ratio, request rate, p50/p95 latency, data-quality rejections, outcomes, memory and CPU.
- Live alert: `python -m scripts.traffic --minutes 4 --error-share 0.5` → Prometheus `/alerts` shows `WaterApiErrorRate` pending, then firing after about 2 minutes. The Grafana alert rule fires too. Evidence: `docs/evidence/monitoring/*firing.json` and `*resolved.json`.
- Investigation runbook: `monitoring/README.md`.
- Drift: `src/drift.py` (missingness and mean-shift check; `pytest tests/test_drift.py`). Airflow `gate_on_drift` uses it when `WATER_DRIFT_BATCH` is set.
- Retraining: the scheduled DAG retrains daily. A new candidate is gated, held for approval, and compared with the champion (`src/registry.py decide`). Rollback: `python -m src.registry rollback` plus `scripts/rollback.sh`.
- **Not done:** Evidently, a drift event that *starts* retraining (today drift stops the run), a feedback/label endpoint, and CloudWatch, which depends on AWS.

### 12. Security, privacy and ethics (2), Done
- Secrets: `.env` and DVC credentials are git-ignored, CI uses OIDC, Grafana requires a password, and every port is bound to localhost.
- Input validation and safe logging in `src/api.py`. Metric labels come from a fixed set.
- Scanning: pip-audit in CI and ECR scan-on-push. The container runs as non-root.
- Risks and mitigations (report "Project Risks", `docs/training.md`):
  1. A false "safe" prediction: the output is framed as a risk estimate, and high-risk samples go to lab testing.
  2. No site, time or demographic data, so fairness can't be checked: validate on independent local samples.
  3. Missingness shifts between labs: drift checks stop promotion.
- Dataset licence: CC0.

### 13. Documentation and defense (10)
- README (setup, env var names, API, registry, Compose, "What has been run"), `docs/training.md`, `monitoring/README.md`, `k8s/README.md`, this guide, and the report (.docx).
- Each member should be able to explain one end-to-end path: data → Airflow → Kubeflow → MLflow → approval → image → Kubernetes → Grafana alert → retrain.

## Tools: used, why, and not used

| Tool | Used for | Why |
| --- | --- | --- |
| DVC + DagsHub | Dataset versions and remote | Git-like data history without putting the CSV in Git |
| Feast | Offline features for training, online lookup | One feature definition for training and serving, with freshness checks |
| Airflow | Schedule, validation, Kubeflow trigger | Time-based orchestration and retries outside the cluster |
| Kubeflow Pipelines | Containerized ML graph | Typed component I/O, a per-step pod, conditional gate |
| MLflow | Tracking and registry | Params, metrics, artifacts, versions, approval tags, champion alias |
| pytest, ruff, pip-audit, GitHub Actions | Quality gates | Block bad code, vulnerable dependencies and unbuildable images |
| Flask + gunicorn | REST API | Required by the spec, with a production WSGI server |
| Docker / Compose | Packaging and local stack | Same image everywhere; API plus monitoring together |
| Kubernetes (minikube) | Replicas, probes, self-healing | Course allows local; avoids EKS cost |
| Prometheus + Grafana | Metrics, dashboard, alerts | Mandatory; pull-based metrics and alerting |
| CloudFormation | AWS infrastructure as code | One reproducible stack, easy to delete |

Not used, and why: **Hugging Face** (tabular problem), **EKS** (cost; minikube
is allowed), **S3** (DagsHub already stores the data), **Evidently** (a lightweight
custom drift check was used instead), **Terraform** (CloudFormation instead).

## Shut down after the evaluation

```powershell
docker compose down
docker compose -f pipelines/airflow/docker-compose.yml down
minikube stop
```
