import argparse
import hashlib
import shutil
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

from src.data import fingerprint, load_samples
from src.features import write_source
from src.model import configuration, evaluate, git_version, package, split_dataset, tune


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


def provenance(source, commit, dataset_version):
    feature_repo = Path(__file__).resolve().parents[1] / "feature_store/feature_repo"
    digest = hashlib.sha256()
    for name in ("definitions.py", "feature_store.yaml"):
        digest.update((feature_repo / name).read_bytes())
    return {
        "code_version": commit,
        "feature_repo_version": digest.hexdigest(),
        "dataset_sha256": fingerprint(source),
        "dvc_version": dataset_version,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/raw/water_potability.csv")
    parser.add_argument("--config", default="configs/training.json")
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    config = configuration(args.config)
    raw, output = Path(args.source), args.output
    pointer = raw.with_suffix(raw.suffix + ".dvc")
    if not pointer.is_file():
        raise SystemExit("expected the dataset's dvc pointer alongside the source")
    import yaml

    data_version = yaml.safe_load(pointer.read_text())["outs"][0]["md5"]
    if hashlib.md5(raw.read_bytes()).hexdigest() != data_version:
        raise SystemExit("dataset does not match its dvc pointer")
    versions = provenance(raw, git_version(), data_version)
    source = output / "offline.parquet"
    write_source(raw, source)
    splits = output / "splits"
    candidates = output / "candidates"
    results = output / "results"
    candidate = output / "candidate"
    if candidate.exists():
        shutil.rmtree(candidate)
    split_dataset(source, splits, config)
    tune(splits, candidates, config, versions)
    if not evaluate(splits, candidates, results, config, versions):
        raise SystemExit(1)
    package(candidates, results, candidate)


if __name__ == "__main__":
    main()
