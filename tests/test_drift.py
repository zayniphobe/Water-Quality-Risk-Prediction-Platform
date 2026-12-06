import pandas as pd

from src.data import FEATURES
from src.drift import assess


def frame(sulfate, missing_ph=False):
    data = pd.DataFrame({name: [1.0, 2.0, 3.0, 4.0] for name in FEATURES})
    data["Sulfate"] = sulfate
    if missing_ph:
        data.loc[0, "ph"] = None
    return data


def test_stable_batch_is_not_drift():
    reference = frame([10.0, 11.0, 12.0, 13.0])
    assert assess(reference, frame([10.5, 11.5, 12.5, 13.5]))["drifted"] is False


def test_mean_shift_and_missingness_are_flagged():
    reference = frame([10.0, 11.0, 12.0, 13.0])
    shifted = assess(reference, frame([80.0, 81.0, 82.0, 83.0]))
    assert shifted["drifted"] is True
    assert any(alert.startswith("Sulfate mean") for alert in shifted["alerts"])
    missing = assess(reference, frame([10.0, 11.0, 12.0, 13.0], missing_ph=True))
    assert any(alert.startswith("ph missingness") for alert in missing["alerts"])
