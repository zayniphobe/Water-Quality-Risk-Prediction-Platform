import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.model import classifier_pipeline, package, passes_gate


def test_preprocessing_and_model_round_trip(tmp_path):
    inputs = pd.DataFrame({"ph": [6.0, 7.0, None, 8.0], "turbidity": [1.0, 2.0, 4.0, 5.0]})
    model = classifier_pipeline(LogisticRegression()).fit(inputs, [0, 0, 1, 1])
    assert model.named_steps["imputer"].statistics_.tolist() == [7.0, 3.0]
    artifact = tmp_path / "model.joblib"
    joblib.dump(model, artifact)
    probabilities = joblib.load(artifact).predict_proba(inputs)
    assert probabilities.shape == (4, 2)
    assert np.all((0 <= probabilities) & (probabilities <= 1))
    np.testing.assert_allclose(probabilities, model.predict_proba(inputs))


@pytest.mark.parametrize(
    ("auc", "recall", "eligible"), [(0.64, 0.9, False), (0.8, 0.64, False), (0.65, 0.65, True)]
)
def test_evaluation_thresholds(auc, recall, eligible):
    config = {"minimum_roc_auc": 0.65, "minimum_risk_recall": 0.65}
    assert passes_gate({"roc_auc": np.float64(auc), "risk_recall": np.float64(recall)}, config) is eligible


def test_failed_candidate_cannot_be_packaged(tmp_path):
    (tmp_path / "evaluation.json").write_text(json.dumps({"eligible": False}))
    output = tmp_path / "package"
    with pytest.raises(ValueError, match="gate closed"):
        package(tmp_path, tmp_path, output)
    assert not (output / "model.joblib").exists()
