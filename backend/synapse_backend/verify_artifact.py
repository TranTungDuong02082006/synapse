"""Verify a Synapse dataset and measurements against their SHA256 manifest."""

import argparse
import hashlib
import json
from pathlib import Path

from .contracts import Dataset, Knockout


def verify_artifact(directory: Path) -> Dataset:
    files = {"dataset-v1.json", "measurements.json"}
    lines = (directory / "SHA256SUMS").read_text().splitlines()
    checksums = dict((name, digest) for digest, name in (line.split() for line in lines))
    if len(lines) != len(files) or checksums.keys() != files:
        raise ValueError("Expected exactly the dataset and measurements in SHA256SUMS")
    contents = {name: (directory / name).read_bytes() for name in files}
    for name, data in contents.items():
        if hashlib.sha256(data).hexdigest() != checksums[name]:
            raise ValueError(f"Checksum mismatch for {name}")
    dataset = Dataset.model_validate_json(contents["dataset-v1.json"])
    measurements = json.loads(contents["measurements.json"])
    if measurements["model_revision"] != dataset.model.revision or measurements["seed"] != dataset.seed:
        raise ValueError("Measurements and dataset disagree on model revision or seed")

    expected = [item for case in dataset.cases for item in case.evidence]
    measured = [Knockout.model_validate(item) for item in measurements["knockouts"]]
    if measured != expected:
        raise ValueError("Knockouts in measurements and dataset disagree")
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    dataset = verify_artifact(args.directory)
    print(f"{dataset.dataset_id}: {len(dataset.cases)} case(s), schema and checksums verified")
    for case in dataset.cases:
        print(f"{case.case_id}: {'correct' if case.correct else 'stale'}, "
              f"{len(case.nodes)} nodes, {len(case.edges)} edges, {len(case.evidence)} knockout(s)")


if __name__ == "__main__":
    main()
