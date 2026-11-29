import os

from kfp import compiler, dsl

IMAGE = os.environ.get("WATER_TRAINING_IMAGE", "water-training:local")
COMMAND = ["python", "-m", "pipelines.kubeflow.steps"]


@dsl.container_component
def prepare(
    source: str, sha256: str, code_version: str, dvc_version: str,
    splits: dsl.Output[dsl.Dataset], versions: dsl.Output[dsl.Artifact],
):
    return dsl.ContainerSpec(
        image=IMAGE, command=COMMAND,
        args=["prepare", source, sha256, code_version, dvc_version, splits.path, versions.path],
    )


@dsl.container_component
def train(
    mlflow_uri: str, splits: dsl.Input[dsl.Dataset], versions: dsl.Input[dsl.Artifact],
    candidates: dsl.Output[dsl.Model],
):
    return dsl.ContainerSpec(
        image=IMAGE, command=COMMAND,
        args=["train", mlflow_uri, splits.path, versions.path, candidates.path],
    )


@dsl.container_component
def evaluate(
    mlflow_uri: str, splits: dsl.Input[dsl.Dataset], versions: dsl.Input[dsl.Artifact],
    candidates: dsl.Input[dsl.Model], results: dsl.Output[dsl.Artifact],
    eligible: dsl.OutputPath(bool),
):
    return dsl.ContainerSpec(
        image=IMAGE, command=COMMAND,
        args=["evaluate", mlflow_uri, splits.path, versions.path, candidates.path, results.path, eligible],
    )


@dsl.container_component
def package(
    mlflow_uri: str, candidates: dsl.Input[dsl.Model], results: dsl.Input[dsl.Artifact],
    candidate: dsl.Output[dsl.Model],
):
    return dsl.ContainerSpec(
        image=IMAGE, command=COMMAND,
        args=["package", mlflow_uri, candidates.path, results.path, candidate.path],
    )


@dsl.container_component
def reject():
    return dsl.ContainerSpec(
        image=IMAGE, command=["python", "-c"],
        args=["raise SystemExit('candidate failed the evaluation gate')"],
    )


@dsl.pipeline(name="water-quality-training")
def training(
    source: str, sha256: str, code_version: str, dvc_version: str,
    mlflow_uri: str,
):
    data = prepare(
        source=source, sha256=sha256,
        code_version=code_version, dvc_version=dvc_version,
    )
    fitted = train(mlflow_uri=mlflow_uri, splits=data.outputs["splits"], versions=data.outputs["versions"])
    scored = evaluate(
        mlflow_uri=mlflow_uri, splits=data.outputs["splits"], versions=data.outputs["versions"],
        candidates=fitted.outputs["candidates"],
    )
    for task in (data, fitted, scored):
        task.set_caching_options(False).set_retry(num_retries=1)
    with dsl.If(scored.outputs["eligible"] == True):  # noqa: E712
        candidate = package(
            mlflow_uri=mlflow_uri, candidates=fitted.outputs["candidates"], results=scored.outputs["results"]
        )
        candidate.set_caching_options(False)
    with dsl.Else():
        reject().set_caching_options(False)


if __name__ == "__main__":
    compiler.Compiler().compile(training, "pipelines/kubeflow/compiled_pipeline.yaml")
