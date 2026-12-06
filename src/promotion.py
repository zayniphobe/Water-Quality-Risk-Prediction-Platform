import argparse
import json
from pathlib import Path


def passes_gate(metrics, minimum_roc_auc, minimum_risk_recall):
    return (
        metrics["roc_auc"] >= minimum_roc_auc
        and metrics["risk_recall"] >= minimum_risk_recall
    )


def decide(candidate, deployed, approval_status, minimum_roc_auc, minimum_risk_recall):
    if not passes_gate(candidate, minimum_roc_auc, minimum_risk_recall):
        return {"action": "reject", "reason": "candidate failed the quality gate"}
    if approval_status != "approved":
        return {"action": "hold", "reason": "reviewer has not approved this version"}
    if deployed is not None and candidate["roc_auc"] < deployed["roc_auc"]:
        return {"action": "reject", "reason": "candidate ROC AUC is below the deployed model"}
    return {"action": "promote", "reason": "gates passed and the reviewer approved the version"}


def needs_rollback(deployed, minimum_roc_auc, minimum_risk_recall):
    return not passes_gate(deployed, minimum_roc_auc, minimum_risk_recall)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("info", nargs="?", default="artifacts/candidate/model_info.json")
    args = parser.parse_args()
    info = json.loads(Path(args.info).read_text())
    decision = decide(
        info["test"], None, info.get("approval_status", ""),
        info["minimum_roc_auc"], info["minimum_risk_recall"],
    )
    print(f"{decision['action']}: {decision['reason']}")
    if decision["action"] != "promote":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
