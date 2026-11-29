import argparse
import json
import os
import tempfile
from pathlib import Path

from src.data import source_data
from src.features import write_source
from src.model import configuration, evaluate, package, split_dataset, tune
from src.workflow import provenance

CONFIG = Path("configs/training.json")


def prepare(args):
    if os.environ["WATER_IMAGE_VERSION"] != args.code_version:
        raise ValueError("training image and requested code version differ")
    with tempfile.TemporaryDirectory() as directory:
        raw = Path(directory) / "water.csv"
        if source_data(args.location, raw) != args.sha256:
            raise ValueError("download does not match the dataset airflow validated")
        versions = provenance(raw, args.code_version, args.dvc_version)
        args.versions.parent.mkdir(parents=True, exist_ok=True)
        args.versions.write_text(json.dumps(versions))
        offline = Path(directory) / "offline.parquet"
        write_source(raw, offline)
        split_dataset(offline, args.splits, configuration(CONFIG))


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="step", required=True)
    for name, strings, paths in (
        ("prepare", ("location", "sha256", "code_version", "dvc_version"), ("splits", "versions")),
        ("train", ("mlflow_uri",), ("splits", "versions", "candidates")),
        ("evaluate", ("mlflow_uri",), ("splits", "versions", "candidates", "results", "eligible")),
        ("package", ("mlflow_uri",), ("candidates", "results", "candidate")),
    ):
        step = commands.add_parser(name)
        for key in strings:
            step.add_argument(key)
        for key in paths:
            step.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.step != "prepare":
        os.environ["MLFLOW_TRACKING_URI"] = args.mlflow_uri
    if args.step == "prepare":
        prepare(args)
    elif args.step == "train":
        tune(
            args.splits, args.candidates, configuration(CONFIG),
            json.loads(args.versions.read_text()),
        )
    elif args.step == "evaluate":
        eligible = evaluate(
            args.splits, args.candidates, args.results, configuration(CONFIG),
            json.loads(args.versions.read_text()),
        )
        args.eligible.parent.mkdir(parents=True, exist_ok=True)
        args.eligible.write_text(json.dumps(eligible))
    else:
        package(args.candidates, args.results, args.candidate)


if __name__ == "__main__":
    main()
