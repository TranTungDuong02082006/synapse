"""Pack completed shipment pilot runs for readers of the published v2 contract."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .inference_contracts import FEATURE_STRATEGIES, InferenceStudy
from .shipping_cases import ShipmentManifest
from .shipping_pilot import read_cohort_report, read_lock
from .shipping_policy import read_artifact
from .verify_inference_bundle import verify_inference_bundle


def published_top_candidate(cases, measurements, candidates):
    """Replay the published v2 rank to check that the reader shows the locked feature first."""
    baselines = {row.case_id: row for row in measurements if row.strategy_id == "baseline"}
    fixes = {candidate.candidate_id: set() for candidate in candidates}
    protections = {candidate.candidate_id: set() for candidate in candidates}
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    for case in cases:
        row = baselines[case.case_id]
        if case.trace is None or case.split != "discovery" or row.status != "valid":
            continue
        if row.service == case.expected_service and case.approval != "rejected":
            continue
        votes = protections if row.service == case.expected_service else fixes
        trace = case.trace
        approval = next(source.end - 1 for source in trace.sources if source.source_role == "approval")
        nodes = {node.node_id: node for node in trace.nodes}
        for path in trace.paths:
            if path.source_role != "confirmed" or path.target_service != row.service or path.signed_score <= 0:
                continue
            for node_id in path.node_ids:
                node = nodes[node_id]
                candidate = by_id.get(node.candidate_id)
                if candidate is None:
                    continue
                position = approval if candidate.site == "approval_end" else trace.prediction_index
                if node.position == position:
                    votes[candidate.candidate_id].add(case.case_id)
    return min(by_id, key=lambda key: (-len(fixes[key]), len(protections[key]), key))


def build_bundle(args):
    lock, lock_sha = read_lock(args.manifest, args.baseline, args.traces, args.lock)
    if lock["stage"] != "shipment_pilot_lock":
        raise ValueError("The published v2 bundle requires its original shipment study lock")
    manifest = ShipmentManifest.model_validate_json(args.manifest.read_bytes())
    exports, _ = read_artifact(args.traces)
    baseline, _ = read_artifact(args.baseline)
    traces = {row["case_id"]: row["trace"] for row in exports["traces"]}
    strategy_seeds = {"baseline": None, "graph-targeted": None, "single-case": None, "prompt-repair": None}
    strategy_seeds.update((f"matched-random-{seed}", seed) for seed in lock["random_seeds"])
    strategies = [
        {"strategy_id": strategy, "kind": "matched_random" if seed is not None else strategy.replace("-", "_"),
         "seed": seed}
        for strategy, seed in strategy_seeds.items()
    ]
    rows, logs = [], []
    evidence = {}
    discovery_sha = None
    for split, report_path in (("discovery", args.discovery), ("holdout", args.holdout)):
        report, report_sha = read_cohort_report(report_path, split, lock, lock_sha)
        expected = {case.case_id for case in manifest.cases if case.split == split}
        if {row["case_id"] for row in report["measurements"]} != expected:
            raise ValueError(f"{split} report must contain its own locked cases")
        if split == "discovery":
            discovery_sha = report_sha
            baseline_rows = [row for row in report["measurements"] if row["strategy_id"] == "baseline"]
            baseline_logs = [log for log in report["logs"] if log["strategy_id"] == "baseline"]
            if baseline_rows != baseline["measurements"] or baseline_logs != baseline["logs"]:
                raise ValueError("Discovery baseline differs from the data used for selection")
        elif report.get("discovery_report_sha256") != discovery_sha:
            raise ValueError("Holdout was run with a different discovery comparison")
        evidence[split] = {"report_sha256": report_sha, "hook_smoke": report["smoke"],
                           "summary": report["summary"], "graph_vs_single": report["graph_vs_single"]}
        rows.extend(report["measurements"])
        logs.extend(report["logs"])
    study = InferenceStudy.model_validate({
        "schema_version": 2, "study_id": args.study_id, "provenance": "measured",
        "model": lock["model"], "tokenizer": lock["tokenizer"], "transcoder": lock["transcoder"],
        "run_config": {**lock["baseline_run_config"], "shipment_pilot": {
            "lock": lock, "lock_sha256": lock_sha, "reports": evidence,
        }},
        "selection": {"candidate_id": lock["graph_targeted"]["candidate_id"],
                      "rule_sha256": lock["rule_sha256"], "scale": 1 - lock["factor"]},
        "candidates": exports["candidates"], "strategies": strategies,
        "cases": [dict(case.model_dump(), trace=traces.get(case.case_id)) for case in manifest.cases],
        "measurements": rows,
    })
    if published_top_candidate(study.cases, study.measurements, study.candidates) != study.selection.candidate_id:
        raise ValueError("Published v2 ranking differs from the locked pilot. Keep the offline evidence for contract review.")
    by_strategy = {strategy.strategy_id: strategy.kind for strategy in study.strategies}
    for log in logs:
        if by_strategy[log["strategy_id"]] in FEATURE_STRATEGIES and log["resolved_site"] is not None:
            if log["factor"] != lock["factor"] or log["observed_site"]["delta_norm"] <= 0:
                raise ValueError("Applied feature log is missing its locked factor or measured delta")
    return study, logs


def pack_bundle(args):
    if args.output.exists():
        raise FileExistsError(f"Bundle already exists: {args.output}")
    study, logs = build_bundle(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as folder:
        staging = Path(folder) / "bundle"
        staging.mkdir()
        data = {"study.json": study.model_dump_json(exclude_unset=True, indent=2) + "\n",
                "logs.jsonl": "".join(json.dumps(log, allow_nan=False) + "\n" for log in logs)}
        manifest = []
        for name, content in data.items():
            encoded = content.encode("utf-8")
            (staging / name).write_bytes(encoded)
            manifest.append(f"{hashlib.sha256(encoded).hexdigest()}  {name}\n")
        (staging / "SHA256SUMS").write_bytes("".join(manifest).encode("ascii"))
        verified = verify_inference_bundle(staging, require_measured=True)
        if args.output.exists():
            raise FileExistsError(f"Bundle already exists: {args.output}")
        staging.rename(args.output)
    print(f"{study.study_id}: {verified.bundle_digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-id", required=True)
    for argument in ("manifest", "baseline", "traces", "lock", "discovery", "holdout", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    try:
        pack_bundle(parser.parse_args())
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
