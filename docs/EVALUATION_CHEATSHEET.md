# Evaluation cheat sheet

## Opening (1 minute)

"We predict whether a water sample is at risk of being unsafe to drink, from
9 chemistry readings. The data is versioned with DVC on DagsHub. Airflow checks
the data and starts Kubeflow, which trains and evaluates the model. MLflow
keeps every model version. A model is only deployed after it passes the quality
gate and a person approves it. Then it runs in Docker and Kubernetes, and
Prometheus and Grafana monitor it."

## Demo order

**1. GitHub**
- **Actions** tab: one red run (the security scan blocked vulnerable packages), then green runs after the fix.
- **Pull requests**: #2 and #3.

**2. Airflow**: http://127.0.0.1:8081
- Open `water_quality_training` → Graph.
- Say: "Four steps. Download the data, check it against the DVC hash and the schema, run a drift check, then start Kubeflow automatically. It runs daily at 6 AM, with retries."

**3. Kubeflow**: http://127.0.0.1:8080
- First run: `kubectl -n kubeflow port-forward svc/ml-pipeline-ui 8080:80`
- Open Runs → click the run.
- Say: "Prepare builds features with Feast and splits the data. Train tunes two models. Evaluate checks the thresholds. Only if they pass does Package register the model in MLflow. Otherwise it's rejected."

**4. API**

```
curl.exe http://127.0.0.1:8000/model-info
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{\"ph\":7.0}'
```

- Say: "Model info shows the version, approval status, git commit and data version. A bad request gets a 400 error."

**5. Grafana**: http://127.0.0.1:3000/d/water-api (user `admin`, password in `.env`)
- Start the alert, keep talking, then show http://127.0.0.1:9090/alerts turning red after about 3 minutes:

```
.venv\Scripts\python.exe -m scripts.traffic --minutes 4 --error-share 0.5
```

**6. Kubernetes**

```
kubectl -n water get pods
kubectl -n water delete pod <pod name>
kubectl -n water get pods
```

- Say: "Two copies of the API. I deleted one and Kubernetes replaced it automatically."

## Short answers

**Why this model?**
Random forest had the best validation score (0.659 vs 0.499). On the test set it reached ROC AUC 0.677 and recall 0.89, which passes our minimum of 0.65 for both. Recall matters most, because calling unsafe water "safe" is the worst mistake.

**Why Airflow and Kubeflow both?**
Airflow handles the timing and the data checks. Kubeflow runs the training steps in containers on Kubernetes. Each does what it's best at.

**What stops a bad model?**
Three gates. The quality thresholds, a person approving it in MLflow, and it must beat the model that's already deployed. If any one fails, it isn't deployed.

**How do you roll back?**
`python -m src.registry rollback` points the registry back to the previous version, and `kubectl rollout undo` brings back the previous pods.

**Automatic vs manual?**
- Automatic: CI on every push, the daily Airflow run, all the Kubeflow steps, the quality gate, and the alerts.
- Manual: approving a model and starting the deployment.

**Why no Hugging Face?**
Our data is a table of numbers, not text, so a transformer model doesn't help.

**Did you deploy to AWS?**
"Not yet. The setup is written: ECR for the image, Fargate to run it, CloudWatch for logs, a budget alarm, and secure login from GitHub without stored keys. It's in `infra/aws/stack.yml` and `deploy.yml`. Our AWS account wasn't ready in time."

**BentoML?**
"The service code is written in `serving/service.py`. It uses the same validation as the Flask API, but we haven't packaged it yet."

**Drift?**
`src/drift.py` compares the missing values and averages of new data with the training data. Airflow runs that check before training.

**Security?**
No passwords in the code. Input is validated. Logs never store the measurements. Containers don't run as root. Dependencies are scanned for vulnerabilities in CI.

**Data and versions?**
Kaggle water potability, CC0 licence, 3,276 rows. Each MLflow run records the git commit, DVC hash and dataset fingerprint.

**Feast?**
Features are defined once (`feature_store/feature_repo/definitions.py`). Training reads the offline store and the online store serves lookups. Tests check that both give the same values and reject stale data.

## If something breaks

Show the saved evidence and say "Here is the recorded run":
- `docs/evidence/kubernetes/demo.txt`
- `docs/evidence/monitoring/` (alert firing and resolved)
- `docs/evidence/registry/lifecycle.txt`
