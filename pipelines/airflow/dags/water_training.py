import hashlib
import os
import tempfile
from datetime import timedelta
from pathlib import Path

import pendulum
import yaml
from airflow.decorators import dag, task

ROOT = Path(__file__).resolve().parents[3]


@dag(
    dag_id="water_quality_training",
    start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
    schedule=os.environ.get("WATER_SCHEDULE", "0 6 * * *"),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=2)},
)
def water_quality_training():
    @task
    def ingest_and_validate():
        from src.data import source_data

        source = os.environ["WATER_SOURCE_URL"]
        pointer = ROOT / "data/raw/water_potability.csv.dvc"
        data_version = yaml.safe_load(pointer.read_text())["outs"][0]["md5"]
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "water.csv"
            sha256 = source_data(source, destination)
            if hashlib.md5(destination.read_bytes()).hexdigest() != data_version:
                raise ValueError("source bytes do not match the committed dvc pointer")
        print(f"validated dataset {sha256}")
        return {"source": source, "sha256": sha256, "dvc_version": data_version}

    @task
    def gate_on_drift(data):
        batch = os.environ.get("WATER_DRIFT_BATCH")
        reference = os.environ.get("WATER_DRIFT_REFERENCE")
        if not batch or not reference:
            print("drift batch not configured; continuing scheduled retrain")
            return data
        import pandas as pd
        from src.drift import assess

        report = assess(pd.read_csv(reference), pd.read_csv(batch))
        print(report["alerts"])
        if report["drifted"]:
            raise RuntimeError("drift gate closed: " + "; ".join(report["alerts"]))
        return data

    @task(retries=0)
    def submit_pipeline(data):
        import kfp

        client = kfp.Client(host=os.environ["KFP_HOST"])
        result = client.create_run_from_pipeline_package(
            str(ROOT / "pipelines/kubeflow/compiled_pipeline.yaml"),
            arguments={
                **data, "code_version": os.environ["WATER_CODE_VERSION"],
                "mlflow_uri": os.environ["WATER_CLUSTER_MLFLOW_URI"],
            },
            experiment_name="water_quality",
        )
        print(f"submitted kubeflow run {result.run_id}")
        return result.run_id

    @task
    def wait_for_pipeline(kfp_run_id):
        # The argument is not called run_id: Airflow reserves that name for
        # its own context and refuses to start the task.
        import kfp

        client = kfp.Client(host=os.environ["KFP_HOST"])
        result = client.wait_for_run_completion(kfp_run_id, timeout=3600)
        if str(result.state).upper() != "SUCCEEDED":
            raise RuntimeError(f"kubeflow run {kfp_run_id} finished in state {result.state}")
        print(f"kubeflow run {kfp_run_id} succeeded")

    wait_for_pipeline(submit_pipeline(gate_on_drift(ingest_and_validate())))


dag = water_quality_training()
