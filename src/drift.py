import pandas as pd

from src.data import FEATURES


def column_profile(frame, features):
    profile = {}
    for name in features:
        values = pd.to_numeric(frame[name], errors="coerce")
        std = float(values.std(skipna=True))
        profile[name] = {
            "missing_rate": float(values.isna().mean()),
            "mean": float(values.mean(skipna=True)) if values.notna().any() else 0.0,
            "std": 0.0 if pd.isna(std) else std,
        }
    return profile


def assess(reference, current, features=FEATURES, mean_z=3.0, missing_increase=0.15):
    if len(reference) == 0 or len(current) == 0:
        raise ValueError("drift comparison needs both a reference and a new batch")
    before = column_profile(reference, features)
    after = column_profile(current, features)
    alerts = []
    for name in features:
        missing_delta = after[name]["missing_rate"] - before[name]["missing_rate"]
        if missing_delta >= missing_increase:
            alerts.append(f"{name} missingness increased by {missing_delta:.2f}")
        scale = before[name]["std"]
        if scale <= 0:
            continue
        shift = abs(after[name]["mean"] - before[name]["mean"]) / scale
        if shift >= mean_z:
            alerts.append(f"{name} mean shifted by {shift:.1f} reference standard deviations")
    return {"drifted": bool(alerts), "alerts": alerts, "reference": before, "current": after}
