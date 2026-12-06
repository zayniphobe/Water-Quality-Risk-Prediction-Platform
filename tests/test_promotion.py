from src.promotion import decide, needs_rollback

GATES = {"minimum_roc_auc": 0.65, "minimum_risk_recall": 0.65}
CANDIDATE = {"roc_auc": 0.70, "risk_recall": 0.90}
WEAK = {"roc_auc": 0.50, "risk_recall": 0.40}
DEPLOYED = {"roc_auc": 0.72, "risk_recall": 0.88}


def test_pending_review_holds_a_passing_candidate():
    decision = decide(CANDIDATE, DEPLOYED, "pending_review", **GATES)
    assert decision["action"] == "hold"


def test_failed_gate_rejects_before_approval():
    decision = decide(WEAK, None, "approved", **GATES)
    assert decision["action"] == "reject"


def test_approved_weaker_model_is_rejected():
    decision = decide(CANDIDATE, DEPLOYED, "approved", **GATES)
    assert decision["action"] == "reject"


def test_approved_stronger_model_promotes():
    decision = decide({"roc_auc": 0.80, "risk_recall": 0.90}, DEPLOYED, "approved", **GATES)
    assert decision["action"] == "promote"


def test_rollback_when_the_deployed_model_misses_the_gate():
    assert needs_rollback(WEAK, **GATES) is True
    assert needs_rollback(DEPLOYED, **GATES) is False
