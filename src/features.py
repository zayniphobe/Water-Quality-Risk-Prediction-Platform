import argparse
import hashlib
import shutil
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from feast import FeatureStore

from feature_store.feature_repo.definitions import TTL, feature_view, sample
from src.data import FEATURES, LABEL, load_samples

SNAPSHOT = pd.Timestamp("2021-01-01T00:00:00Z")
FEATURE_REPO = Path(__file__).resolve().parents[1] / "feature_store/feature_repo"
REFERENCES = [f"water_readings:{name}" for name in (*FEATURES, "observed_at")]


def write_source(raw, output):
    samples = load_samples(raw)
    samples["sample_id"] = [
        hashlib.sha256(repr(row).encode()).hexdigest()[:24]
        for row in samples[list(FEATURES)].itertuples(index=False, name=None)
    ]
    samples["event_timestamp"] = SNAPSHOT
    samples["observed_at"] = SNAPSHOT
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    samples.to_parquet(output, index=False)


def open_store(source, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FEATURE_REPO / "feature_store.yaml", directory / "feature_store.yaml")
    store = FeatureStore(repo_path=str(directory))
    store.apply([sample, feature_view(Path(source).resolve())])
    return store


def historical_features(store, source):
    entities = pd.read_parquet(source, columns=["sample_id", LABEL, "event_timestamp"])
    entities["event_timestamp"] += timedelta(seconds=1)
    history = store.get_historical_features(entity_df=entities, features=REFERENCES).to_df()
    if len(history) != len(entities) or not history["sample_id"].is_unique:
        raise ValueError("unexpected entity count after feature retrieval")
    if history["observed_at"].isna().any():
        raise ValueError("missing or stale historical feature rows")
    return history.sort_values("sample_id").reset_index(drop=True)


def online_sample(store, sample_id, as_of):
    values = store.get_online_features(
        features=REFERENCES, entity_rows=[{"sample_id": sample_id}]
    ).to_dict()
    readings = {key: value[0] for key, value in values.items()}
    timestamp = readings["observed_at"]
    if pd.isna(timestamp) or not timedelta(0) <= as_of - pd.Timestamp(timestamp) <= TTL:
        raise ValueError("missing or stale online features")
    return {name: readings[name] for name in FEATURES}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    write_source(args.raw, args.source)
    print(f"wrote feature source to {args.source}")
    if args.demo:
        with TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            store = open_store(args.source, directory)
            history = historical_features(store, args.source)
            print(f"offline retrieval: {len(history)} samples")
            as_of = SNAPSHOT + timedelta(seconds=1)
            store.materialize(SNAPSHOT - timedelta(seconds=1), as_of)
            row = history.dropna(subset=list(FEATURES)).iloc[0]
            readings = online_sample(store, row["sample_id"], as_of)
            print(f"online retrieval: sample {row['sample_id']}")
            print(f"pH: {readings['ph']:.3f}, turbidity: {readings['Turbidity']:.3f}")
            if not all(readings[name] == row[name] for name in FEATURES):
                raise ValueError("offline and online feature values differ")
            print("offline and online values agree for all nine measurements")


if __name__ == "__main__":
    main()
