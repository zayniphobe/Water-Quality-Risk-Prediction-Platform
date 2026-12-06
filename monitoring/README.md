# Monitoring

Prometheus scrapes the API's `GET /metrics` every 15 seconds. Grafana shows
the **Water quality API** dashboard (folder *Water quality*) and evaluates one
alert rule of its own. Both are provisioned from this folder, so a fresh
`docker compose up` needs no clicking.

## Run it

```sh
python -m src.registry export <version> --output model   # or copy artifacts/candidate/* to model/
echo "GRAFANA_ADMIN_PASSWORD=<choose one>" > .env           # git-ignored; never commit it
docker compose up -d --build
```

| Service | Address (bound to localhost only) |
| --- | --- |
| API | http://127.0.0.1:8000 |
| Prometheus | http://127.0.0.1:9090 (Status → Targets, Alerts) |
| Grafana | http://127.0.0.1:3000, user `admin`, password from `.env` |

## Metrics the API exposes

| Metric | What it answers |
| --- | --- |
| `water_api_requests_total{endpoint,status}` | Request count and error rate |
| `water_prediction_latency_seconds` | Prediction latency (histogram, p50/p95 on the dashboard) |
| `water_invalid_requests_total{reason}` | Data-quality failures: `missing`, `invalid`, `unexpected`, `body` |
| `water_predictions_total{risk_flag,model_version}` | Output mix, and the model version used for each prediction |
| `water_model_info{model_name,model_version,approval_status}` | Which registry version this process loaded |
| `process_resident_memory_bytes`, `process_cpu_seconds_total` | Resource use of the API process |
| `up{job="water-api"}` | Scrape health (added by Prometheus) |

Rejection reasons are a fixed set. Field names come from the client and are not
used as label values, so a malicious body cannot create unbounded series.
Measurements are never logged or exported as metrics.

## Alerts

| Alert | Where | Condition |
| --- | --- | --- |
| `WaterApiErrorRate` | Prometheus `alerts.yml` | more than 20% of `/predict` requests fail, for 2 minutes |
| Water API prediction error rate above 20% | Grafana `provisioning/alerting/rules.yml` | same threshold, evaluated by Grafana |
| `WaterPredictionLatency` | Prometheus | p95 prediction latency above 1 s for 5 minutes |
| `WaterApiDown` | Prometheus | scrape fails for 1 minute |

The error ratio counts only `/predict`, so health checks and scrapes cannot
dilute it.

### Demonstrating the alert

```sh
python -m scripts.traffic --minutes 2                    # healthy baseline
python -m scripts.traffic --minutes 5 --error-share 0.5  # half the bodies drop a required field
python -m scripts.traffic --minutes 6                    # recovery; the alert resolves
```

The alert goes pending about a minute into the degraded phase and fires two
minutes later. Evidence from a run on 6 December 2026 is in
[docs/evidence/monitoring](../docs/evidence/monitoring).

## Investigating an alert

1. Open the dashboard. If **Data-quality rejections by reason** rose with the
   error ratio, clients are sending incomplete or out-of-range readings. That is
   an upstream data change, not a service fault.
2. Check **Loaded model** to confirm which registry version is serving, and the
   API log (`docker compose logs api`) for 5xx responses.
3. For a data change, run the drift check on the latest batch against the
   training reference (`src/drift.py`). If it reports drift, start the Airflow
   `water_quality_training` DAG to retrain. The new version is registered as
   `pending_review` and goes through `python -m src.registry approve` and
   `decide` before it can replace the champion.
4. If the newly deployed model is at fault, roll back: `python -m src.registry rollback`
   moves the `champion` alias back, and `scripts/rollback.sh` restores the
   previous Kubernetes ReplicaSet or ECS task definition.

CloudWatch covers the same signals once the API runs on ECS. The task's
container log goes to the `/water/api` log group (see `infra/aws/stack.yml`).
