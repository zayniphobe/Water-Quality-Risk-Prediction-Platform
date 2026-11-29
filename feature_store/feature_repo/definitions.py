from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float64, UnixTimestamp

from src.data import FEATURES

sample = Entity(name="sample", join_keys=["sample_id"], value_type=ValueType.STRING)
TTL = timedelta(days=1)


def feature_view(source_path):
    return FeatureView(
        name="water_readings",
        entities=[sample],
        ttl=TTL,
        schema=[
            *(Field(name=name, dtype=Float64) for name in FEATURES),
            Field(name="observed_at", dtype=UnixTimestamp),
        ],
        source=FileSource(path=str(source_path), timestamp_field="event_timestamp"),
        online=True,
        tags={"owner": "data and ml engineering"},
    )
