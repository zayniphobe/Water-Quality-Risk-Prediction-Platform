"""Write a tiny throwaway model so CI can build and smoke-test the API image.

The bundle follows the same contract as a real export (model.joblib plus
model_info.json) but is marked not_for_release, so it can never pass the
promotion gate.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data import FEATURES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path, nargs="?", default=Path("model"))
    args = parser.parse_args()
    generator = np.random.default_rng(0)
    frame = pd.DataFrame(generator.uniform(0.5, 10.0, size=(40, len(FEATURES))), columns=list(FEATURES))
    labels = (frame["ph"] > frame["ph"].median()).astype(int)
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("classifier", LogisticRegression(max_iter=200)),
    ]).fit(frame, labels)
    args.output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output / "model.joblib")
    info = {
        "model_name": "water_quality_risk",
        "model_version": "ci-smoke",
        "approval_status": "not_for_release",
        "selected": "logistic_regression",
        "risk_threshold": 0.5,
        "features": list(FEATURES),
        "code_version": "ci-smoke",
        "dvc_version": "ci-smoke",
        "dataset_sha256": "ci-smoke",
    }
    (args.output / "model_info.json").write_text(json.dumps(info, indent=2))
    print(f"wrote smoke model to {args.output}")


if __name__ == "__main__":
    main()
