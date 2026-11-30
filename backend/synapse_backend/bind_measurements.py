"""Bind original measured trials and knockouts to immutable dataset bytes."""

import argparse
import hashlib
import json
from math import isclose
from pathlib import Path

from .contracts import Dataset
from .verify_artifact import verify_artifact


def bind_context(dataset: Dataset, measurements: dict, dataset_sha256: str) -> None:
    contexts = []
    for case in dataset.cases:
        trials = [
            trial for trial in measurements["trials"]
            if trial.get("case_id") == case.case_id or f"update-{trial.get('candidate')}" == case.case_id
        ]
        if len(trials) != 1:
            raise ValueError(f"{case.case_id}: expected exactly one original baseline trial")
        trial = trials[0]
        target = next(node for node in case.nodes if node.node_id == case.logit_node_id)
        position = len(case.input_token_ids) - 1
        if (
            trial["prompt_tokens"] != len(case.input_token_ids)
            or trial["predicted_id"] != target.token_id
            or trial["decoded"].strip() != case.actual_answer
            or target.position != position
        ):
            raise ValueError(f"{case.case_id}: original trial does not match its exported prediction")
        context = {
            "dataset_sha256": dataset_sha256,
            "input_token_ids": case.input_token_ids,
            "prediction_position": position,
            "old_token_id": case.old_fact.answer_token_id,
            "new_token_id": case.new_fact.answer_token_id,
        }
        trial.update(context)
        for evidence in case.evidence:
            if not (
                isclose(trial["logit_old"], evidence.before.old, abs_tol=1e-9)
                and isclose(trial["logit_new"], evidence.before.new, abs_tol=1e-9)
            ):
                raise ValueError(f"{evidence.evidence_id}: knockout baseline disagrees with the original trial")
            contexts.append({
                **context,
                "case_id": case.case_id,
                "evidence_id": evidence.evidence_id,
                "turn_id": evidence.turn_id,
            })
    measurements["knockout_contexts"] = contexts


def write_checksums(output: Path) -> None:
    (output / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256((output / name).read_bytes()).hexdigest()}  {name}\n"
        for name in ("dataset-v1.json", "measurements.json")
    ), encoding="ascii")


def rebind(source: Path, output: Path) -> None:
    dataset = verify_artifact(source)
    dataset_bytes = (source / "dataset-v1.json").read_bytes()
    measurements = json.loads((source / "measurements.json").read_bytes())
    bind_context(dataset, measurements, hashlib.sha256(dataset_bytes).hexdigest())
    output.mkdir(parents=True, exist_ok=False)
    (output / "dataset-v1.json").write_bytes(dataset_bytes)
    (output / "measurements.json").write_text(json.dumps(measurements, indent=2, allow_nan=False) + "\n")
    write_checksums(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rebind(args.source, args.output)


if __name__ == "__main__":
    main()
