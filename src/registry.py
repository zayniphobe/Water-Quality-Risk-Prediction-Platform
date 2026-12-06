"""Model registry commands for review, promotion, export and rollback.

The registry is whatever MLFLOW_TRACKING_URI points at. For the team and for
GitHub Actions that is the DagsHub-hosted MLflow server, so every machine sees
the same versions, approvals and aliases.

Lifecycle of one registered version:

    package()        registers it with tag approval_status=pending_review
    approve          a reviewer marks it approved (only if its quality gate passed)
    decide           gate + approval + comparison with the current champion
    export           writes model.joblib and model_info.json for the image build
    mark-deployed    moves the `champion` alias to it, remembering the previous one
    rollback         moves `champion` back to the previous version
"""
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from src.promotion import decide

MODEL_NAME = "water_quality_risk"
CHAMPION = "champion"
CONFIG = Path("configs/training.json")


def client():
    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    return mlflow.MlflowClient()


def gates(config_path=CONFIG):
    config = json.loads(Path(config_path).read_text())
    return {
        "minimum_roc_auc": float(config["minimum_roc_auc"]),
        "minimum_risk_recall": float(config["minimum_risk_recall"]),
    }


def held_out_metrics(registry, version):
    run = registry.get_run(version.run_id)
    metrics = run.data.metrics
    if "test_roc_auc" not in metrics or "test_risk_recall" not in metrics:
        raise SystemExit(f"version {version.version} has no held-out test metrics")
    return {"roc_auc": metrics["test_roc_auc"], "risk_recall": metrics["test_risk_recall"]}


def champion(registry, name=MODEL_NAME):
    from mlflow.exceptions import MlflowException

    try:
        return registry.get_model_version_by_alias(name, CHAMPION)
    except MlflowException:
        return None


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def approve(registry, version, reviewer, name=MODEL_NAME):
    model_version = registry.get_model_version(name, str(version))
    gate = registry.get_run(model_version.run_id).data.tags.get("quality_gate")
    if gate != "passed":
        raise SystemExit(f"refusing to approve version {version}: quality gate is {gate or 'missing'}")
    for key, value in (("approval_status", "approved"), ("approved_by", reviewer), ("approved_at", now())):
        registry.set_model_version_tag(name, str(version), key, value)
    return f"approved {name} version {version} for {reviewer}"


def decision(registry, version, config_path=CONFIG, name=MODEL_NAME):
    candidate = registry.get_model_version(name, str(version))
    current = champion(registry, name)
    deployed = None
    if current is not None and str(current.version) != str(candidate.version):
        deployed = held_out_metrics(registry, current)
    result = decide(
        held_out_metrics(registry, candidate), deployed,
        candidate.tags.get("approval_status", ""), **gates(config_path),
    )
    result["candidate"] = str(candidate.version)
    result["champion"] = None if current is None else str(current.version)
    return result


def export(registry, version, output, name=MODEL_NAME):
    import joblib
    import mlflow.sklearn

    from src.data import FEATURES

    model_version = registry.get_model_version(name, str(version))
    run = registry.get_run(model_version.run_id)
    params, tags = run.data.params, run.data.tags
    model = mlflow.sklearn.load_model(f"models:/{name}/{version}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output / "model.joblib")
    info = {
        "model_name": name,
        "model_version": str(model_version.version),
        "approval_status": model_version.tags.get("approval_status", "pending_review"),
        "approved_by": model_version.tags.get("approved_by"),
        "run_id": model_version.run_id,
        "selected": params.get("algorithm"),
        "risk_threshold": float(params.get("risk_threshold", 0.5)),
        "features": list(FEATURES),
        "code_version": tags.get("code_version"),
        "dvc_version": tags.get("dvc_version"),
        "dataset_sha256": tags.get("dataset_sha256"),
        "feature_repo_version": tags.get("feature_repo_version"),
        "test": held_out_metrics(registry, model_version),
        **gates(),
    }
    (output / "model_info.json").write_text(json.dumps(info, indent=2))
    return f"exported {name} version {version} to {output}"


def mark_deployed(registry, version, image_tag, name=MODEL_NAME):
    previous = champion(registry, name)
    version = str(version)
    registry.set_model_version_tag(name, version, "image_tag", image_tag)
    registry.set_model_version_tag(name, version, "deployed_at", now())
    if previous is not None and str(previous.version) != version:
        registry.set_model_version_tag(name, version, "previous_champion", str(previous.version))
    registry.set_registered_model_alias(name, CHAMPION, version)
    return f"{name} version {version} is now {CHAMPION} (image {image_tag})"


def rollback(registry, name=MODEL_NAME):
    current = champion(registry, name)
    if current is None:
        raise SystemExit("nothing is deployed, so there is nothing to roll back")
    previous = current.tags.get("previous_champion")
    if not previous:
        raise SystemExit(f"version {current.version} has no previous champion recorded")
    registry.set_model_version_tag(name, str(current.version), "rolled_back_at", now())
    registry.set_registered_model_alias(name, CHAMPION, previous)
    image_tag = registry.get_model_version(name, previous).tags.get("image_tag", "")
    return {"version": previous, "image_tag": image_tag, "replaced": str(current.version)}


def status(registry, name=MODEL_NAME):
    lines = []
    for model_version in sorted(
        registry.search_model_versions(f"name='{name}'"), key=lambda item: int(item.version)
    ):
        gate = registry.get_run(model_version.run_id).data.tags.get("quality_gate", "?")
        aliases = ",".join(model_version.aliases) or "-"
        lines.append(
            f"v{model_version.version}  gate={gate}  "
            f"approval={model_version.tags.get('approval_status', '?')}  "
            f"image={model_version.tags.get('image_tag', '-')}  aliases={aliases}"
        )
    return "\n".join(lines) or f"no versions of {name}"


def write_github_output(values):
    target = os.environ.get("GITHUB_OUTPUT")
    if target:
        with open(target, "a") as handle:
            for key, value in values.items():
                handle.write(f"{key}={value}\n")


def main():
    parser = argparse.ArgumentParser(prog="python -m src.registry")
    commands = parser.add_subparsers(dest="command", required=True)
    step = commands.add_parser("approve", help="record reviewer approval for a version")
    step.add_argument("version")
    step.add_argument("--reviewer", required=True)
    step = commands.add_parser("decide", help="exit 0 only if the version may be deployed")
    step.add_argument("version")
    step = commands.add_parser("export", help="write model.joblib and model_info.json")
    step.add_argument("version")
    step.add_argument("--output", type=Path, default=Path("model"))
    step = commands.add_parser("mark-deployed", help="move the champion alias to a version")
    step.add_argument("version")
    step.add_argument("--image-tag", required=True)
    commands.add_parser("rollback", help="move the champion alias back one version")
    commands.add_parser("status", help="list versions, approvals and aliases")
    args = parser.parse_args()
    registry = client()
    if args.command == "approve":
        print(approve(registry, args.version, args.reviewer))
    elif args.command == "decide":
        result = decision(registry, args.version)
        print(f"{result['action']}: {result['reason']} "
              f"(candidate v{result['candidate']}, champion v{result['champion'] or 'none'})")
        if result["action"] != "promote":
            raise SystemExit(1)
    elif args.command == "export":
        print(export(registry, args.version, args.output))
    elif args.command == "mark-deployed":
        print(mark_deployed(registry, args.version, args.image_tag))
    elif args.command == "rollback":
        result = rollback(registry)
        print(f"champion moved back from v{result['replaced']} to v{result['version']} "
              f"(image {result['image_tag'] or 'unknown'})")
        write_github_output(result)
    else:
        print(status(registry))


if __name__ == "__main__":
    main()
