import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

import numpy as np
import pandas as pd

FEATURES = (
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate", "Conductivity",
    "Organic_carbon", "Trihalomethanes", "Turbidity",
)
LABEL = "Potability"
RAW = Path("data/raw/water_potability.csv")
OPTIONAL = {"ph", "Sulfate", "Trihalomethanes"}


def load_samples(path):
    samples = pd.read_csv(path)
    if set(samples.columns) != {*FEATURES, LABEL}:
        raise ValueError("unexpected dataset columns")
    samples = samples[[*FEATURES, LABEL]].apply(pd.to_numeric, errors="raise")
    values = samples[list(FEATURES)]
    if np.isinf(values).any().any() or (values < 0).any().any() or (values["ph"] > 14).any():
        raise ValueError("measurements must be finite, nonnegative and within the ph range")
    for name in FEATURES:
        limit = 0.30 if name in OPTIONAL else 0
        if values[name].isna().mean() > limit:
            raise ValueError(f"too many missing readings for {name}")
    if not samples[LABEL].isin([0, 1]).all() or samples[LABEL].nunique() != 2:
        raise ValueError("expected both binary potability labels")
    if samples.duplicated(subset=list(FEATURES)).any():
        raise ValueError("duplicate measurements can leak across dataset splits")
    return samples


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summary(samples):
    return {
        "rows": len(samples),
        "missing": samples.isna().sum().to_dict(),
        "label_counts": samples[LABEL].value_counts().sort_index().to_dict(),
    }


def ingest(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        incoming = Path(directory) / "water.csv"
        shutil.copyfile(source, incoming)
        details = summary(load_samples(incoming))
        details["sha256"] = fingerprint(incoming)
        incoming.replace(destination)
    return details


def source_data(location, destination):
    scheme = urlsplit(location).scheme
    if scheme == "https":
        with urlopen(location, timeout=30) as response, destination.open("wb") as stream:
            shutil.copyfileobj(response, stream)
    elif not scheme:
        shutil.copyfile(location, destination)
    else:
        raise ValueError("source must be a mounted path or an https url")
    load_samples(destination)
    return fingerprint(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    details = (
        ingest(args.source, args.destination)
        if args.destination
        else {**summary(load_samples(args.source)), "sha256": fingerprint(args.source)}
    )
    print(json.dumps(details, indent=2))


if __name__ == "__main__":
    main()
