import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read(relative):
    return (ROOT / relative).read_text()


def test_kubernetes_manifest_has_two_replicas_and_health_probes():
    text = read("k8s/api-deployment.yaml")
    assert "replicas: 2" in text
    assert "livenessProbe" in text
    assert "readinessProbe" in text
    assert "path: /health" in text
    service = read("k8s/api-service.yaml")
    assert "port: 80" in service
    assert "targetPort: http" in service


def test_compose_and_monitoring_files_name_the_api():
    compose = read("docker-compose.yml")
    assert "docker/Dockerfile.api" in compose
    assert "prom/prometheus:" in compose
    assert "grafana/grafana:" in compose
    assert 'targets: ["api:8000"]' in read("monitoring/prometheus.yml")
    assert "WaterApiErrorRate" in read("monitoring/alerts.yml")
    assert "water_api_requests_total" in read("monitoring/grafana/dashboards/water.json")


def test_aws_template_limits_the_task_and_sets_a_budget():
    stack = read("infra/aws/stack.yml")
    assert "AWS::ECR::Repository" in stack
    assert "ScanOnPush: true" in stack
    assert "AWS::Logs::LogGroup" in stack
    assert "AWS::Budgets::Budget" in stack
    assert "Cpu: \"256\"" in stack
    assert "Memory: \"512\"" in stack
    assert "DesiredCount" in stack
    assert "Policies:" not in stack


def test_deploy_workflow_waits_for_approval():
    deploy = read(".github/workflows/deploy.yml")
    assert "workflow_dispatch" in deploy
    assert "python -m src.promotion" in deploy
    assert "secrets.AWS_ROLE_ARN" in deploy
    assert "needs: gate" in deploy
    ci = read(".github/workflows/ci.yml")
    assert "workflow_call" in ci
    assert "pip_audit -r requirements_serving.txt" in ci
    assert "push: false" in ci


def test_bento_service_parses_and_reuses_the_api_scorer():
    source = read("serving/service.py")
    ast.parse(source)
    assert "score_request" in source
    assert "bentoml.service" in source
    assert "requirements_serving.txt" in read("bentofile.yaml")


def test_drift_task_continues_when_no_batch_is_configured():
    source = read("pipelines/airflow/dags/water_training.py")
    assert "WATER_DRIFT_BATCH" in source
    assert "continuing scheduled retrain" in source
    assert "gate_on_drift(ingest_and_validate())" in source
