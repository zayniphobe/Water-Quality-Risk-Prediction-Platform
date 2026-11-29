import pandas as pd
import pytest

from src.data import LABEL, ingest, load_samples


@pytest.mark.parametrize(
    ("column", "value"),
    [("ph", 15.0), ("Hardness", float("inf")), ("Solids", -1.0), ("Turbidity", None),
     ("Conductivity", "oops"), (LABEL, 2)],
)
def test_rejects_invalid_records(samples, tmp_path, column, value):
    source = tmp_path / "invalid.csv"
    samples[column] = samples[column].astype(object)
    samples.loc[0, column] = value
    samples.to_csv(source, index=False)
    with pytest.raises(ValueError):
        load_samples(source)


def test_accepted_nulls_and_failed_ingestion_preserves_snapshot(samples, tmp_path):
    source, destination = tmp_path / "source.csv", tmp_path / "snapshot.csv"
    samples.to_csv(source, index=False)
    assert ingest(source, destination)["missing"]["Sulfate"] == 1
    previous = destination.read_bytes()
    samples.drop(columns=["ph"]).to_csv(source, index=False)
    with pytest.raises(ValueError, match="columns"):
        ingest(source, destination)
    assert destination.read_bytes() == previous


def test_duplicate_features_are_rejected(samples, tmp_path):
    source = tmp_path / "duplicate.csv"
    pd.concat([samples, samples.iloc[-1:]]).to_csv(source, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        load_samples(source)
