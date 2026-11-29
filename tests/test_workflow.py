import hashlib

import pytest

from src.data import source_data


def test_source_rejects_unsupported_transport(tmp_path):
    with pytest.raises(ValueError, match="source"):
        source_data("http://example.test/water.csv", tmp_path / "water.csv")


def test_hash_matches_downloaded_bytes(samples, tmp_path):
    local, copied = tmp_path / "source.csv", tmp_path / "copy.csv"
    samples.to_csv(local, index=False)
    assert source_data(str(local), copied) == hashlib.sha256(local.read_bytes()).hexdigest()
