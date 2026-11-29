from datetime import timedelta

import pandas as pd
import pytest

from src.data import FEATURES, LABEL
from src.features import SNAPSHOT, historical_features, online_sample, open_store, write_source


def test_offline_online_parity_and_freshness(tmp_path):
    frame = pd.DataFrame({key: [1.25, 2.50, 3.75, 4.0] for key in FEATURES})
    frame[LABEL] = [0, 1, 0, 1]
    frame.loc[0, "Sulfate"] = None
    raw, source = tmp_path / "raw.csv", tmp_path / "source.parquet"
    frame.to_csv(raw, index=False)
    write_source(raw, source)
    data = pd.read_parquet(source)
    assert data["sample_id"].is_unique
    assert (data["event_timestamp"] == SNAPSHOT).all()
    store = open_store(source, tmp_path / "store")
    history = historical_features(store, source)
    assert len(history) == 4
    assert history["Sulfate"].isna().sum() == 1
    store.materialize(SNAPSHOT - timedelta(seconds=1), SNAPSHOT + timedelta(seconds=1))
    for row in history.to_dict("records"):
        online = online_sample(store, row["sample_id"], SNAPSHOT + timedelta(seconds=1))
        for key in FEATURES:
            if pd.isna(row[key]):
                assert pd.isna(online[key])
            else:
                assert online[key] == pytest.approx(row[key])
    with pytest.raises(ValueError, match="stale"):
        online_sample(store, history["sample_id"].iloc[0], SNAPSHOT + timedelta(days=2))
    with pytest.raises(ValueError, match="missing"):
        online_sample(store, "unknown", SNAPSHOT)
