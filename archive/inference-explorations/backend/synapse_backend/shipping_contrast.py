"""Diagnose a signed counterevidence edit on one locked recap pair."""

import argparse
import json
import math
import os
import tempfile
from pathlib import Path

from .inference_contracts import Candidate
from .shipping_baseline import load_runtime, save_json
from .shipping_cases import ShipmentManifest, render_shipment_prompt
from .shipping_hook import GemmaFeatureHook
from .shipping_pilot import feature_run, smoke_feature
from .shipping_policy import artifact_digest, read_artifact, summarize_holdout
from .shipping_recap import recap_rescues
from .shipping_trace import read_trace_inputs


DEFAULT_FACTOR = 2.0
RANK = """
MATCH (f:ContrastFeature)-[w:CONTRIBUTES_TO]->(g:ContrastLogit {service:'Ground'}),
      (f)-[r:CONTRIBUTES_TO]->(e:ContrastLogit {service:'Express'})
WITH f, w.weight AS ground, r.weight AS express
WHERE ground < express
RETURN f.id, ground, express
ORDER BY (ground - express) ASC, f.id ASC
"""


def direct_contributions(retained, decision, observed_ids, chosen_service):
    if chosen_service != "Ground":
        raise ValueError("This diagnostic is locked to the observed Ground decision")
    by_target = {target["node_id"]: target["service"] for target in retained["targets"]}
    by_node = {node["node_id"]: node["candidate_id"] for node in retained["nodes"]
               if node["kind"] == "feature" and node["position"] == decision
               and node["candidate_id"] in observed_ids}
    values = {candidate: {} for candidate in sorted(by_node.values())}
    for edge in retained["edges"]:
        if edge["source_id"] in by_node and edge["target_id"] in by_target:
            values[by_node[edge["source_id"]]][by_target[edge["target_id"]]] = edge["weight"]
    return {candidate: scores for candidate, scores in values.items() if set(scores) == {"Ground", "Express"}}


def load_evidence(args):
    wide, wide_digest = read_artifact(args.wide)
    decision, decision_digest = read_artifact(args.decision)
    pair_index = decision.get("diagnostic_pair_index")
    if (wide.get("stage") != "recap_diagnostic_traces" or decision.get("stage") != "recap_diagnostic_traces"
            or decision.get("diagnostic_anchor") != "decision_prefix"
            or type(pair_index) is not int or wide.get("diagnostic_pair_index") != pair_index):
        raise ValueError("Expected two trace exports from the same measured diagnostic pair")
    baseline, manifest_hash, baseline_hash, pairs = read_trace_inputs(
        args.manifest, args.baseline, 0, recap_pair_index=pair_index,
    )
    hashes = {"manifest_sha256": manifest_hash, "baseline_sha256": baseline_hash}
    for artifact in (wide, decision):
        if (any(artifact.get(key) != value for key, value in hashes.items())
                or artifact["model"] != baseline["model"]
                or [entry["case_id"] for entry in artifact["traces"]] != [case.case_id for case, *_ in pairs]):
            raise ValueError("Trace files do not match the baseline pair")
        for entry, (_, log, probe, sources) in zip(artifact["traces"], pairs, strict=True):
            trace = entry["trace"]
            if (entry["baseline_log_id"] != log.log_id or trace["prefix_token_ids"] != probe["prefix_token_ids"]
                    or trace["prediction_index"] != probe["prediction_index"] or trace["sources"] != sources):
                raise ValueError("Attribution trace has a different probe or source spans")
    if wide["transcoder"] != decision["transcoder"]:
        raise ValueError("Contrast must compare the same model and transcoder")
    rows = {row["case_id"]: row for row in baseline["measurements"]}
    rejected = pairs[1][0]
    if rejected.expected_service != "Express":
        raise ValueError("This diagnostic requires an Express booking blocked by an incorrect Ground proposal")
    observed = decision["traces"][1]["site_activations"]
    if any(not math.isfinite(value) for value in observed.values()):
        raise ValueError("Feature activations must be finite")
    trace = wide["traces"][1]["trace"]
    edges = direct_contributions(trace, trace["prediction_index"], set(observed), rows[rejected.case_id]["service"])
    if not edges:
        raise ValueError("The two probes did not retain a shared candidate pool")
    candidates = {candidate["candidate_id"]: Candidate.model_validate(candidate).model_dump()
                  for candidate in decision["candidates"] if candidate["candidate_id"] in edges}
    return baseline, pairs, rows, edges, observed, candidates, decision["transcoder"], {
        **hashes, "wide_sha256": wide_digest, "decision_sha256": decision_digest,
    }


def rank(args):
    from graph.ingest import append_batches
    from graph.relate import query, run

    _, _, _, edges, activations, candidates, _, hashes = load_evidence(args)
    if not 1 < args.factor <= 3:
        raise ValueError("Use a diagnostic amplification factor in (1, 3]")
    if args.store.suffix != ".rl":
        raise ValueError("Use a .rl path for the contrastive Relate store")
    if args.store.exists() or args.output.exists():
        raise FileExistsError("Use fresh diagnostic output paths")
    args.store.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.store.parent) as folder:
        store = Path(folder) / "contrast.rl"
        statements = ["CREATE (:ContrastLogit {service:'Ground'}), (:ContrastLogit {service:'Express'})"]
        records = [{"id": key, "ground": weights["Ground"], "express": weights["Express"]}
                   for key, weights in edges.items()]
        append_batches(statements, records, """
        MATCH (g:ContrastLogit {service:'Ground'}), (e:ContrastLogit {service:'Express'})
        CREATE (f:ContrastFeature {id:row.id})-[:CONTRIBUTES_TO {weight:row.ground}]->(g),
               (f)-[:CONTRIBUTES_TO {weight:row.express}]->(e)
        """)
        run(store, ";\n".join(statements) + ";\n", read_only=False)
        ranking = query(store, RANK)
        expected = sorted([(key, val["Ground"], val["Express"]) for key, val in edges.items()
                           if val["Ground"] < val["Express"]], key=lambda row: (row[1] - row[2], row[0]))
        if [tuple(row) for row in ranking] != expected or not expected:
            raise ValueError("Relate and the contrastive oracle disagree or there were no counterevidence features")
        os.link(store, args.store)
    graph_id = ranking[0][0]
    flat_id = min(edges, key=lambda key: (-abs(activations[key]), key))
    report = {
        "stage": "contrast_pair_diagnostic_lock", "factor": args.factor, **hashes, "eligible_features": len(edges),
        "graph": candidates[graph_id], "flat": candidates[flat_id], "ranking": ranking,
        "selection_sha256": artifact_digest({"edges": edges, "factor": args.factor}),
    }
    save_json(args.output, report)
    print(json.dumps(report))


def transfer_cases(manifest, calibration_ids):
    return [case for case in manifest.cases if case.split == "discovery" and case.case_id not in calibration_ids]


def measure_transfer(args, baseline, pairs, rows, lock, tokenizer, generate, score, hook):
    manifest = ShipmentManifest.model_validate_json(args.manifest.read_bytes())
    calibration = {case.case_id for case, *_ in pairs}
    cases = transfer_cases(manifest, calibration)
    originals = {case.case_id: rows[case.case_id] for case in cases}
    indexed_logs = {log["case_id"]: log for log in baseline["logs"]}
    result = {"calibration_case_ids": sorted(calibration), "cases": [], "summary": {}}
    controls = (("graph", lock["graph"]), ("flat", lock["flat"]))
    modified = {strategy: {} for strategy, _ in controls}
    for case in cases:
        base_log = indexed_logs[case.case_id]
        prompt = render_shipment_prompt(tokenizer, case)
        entry = {"case_id": case.case_id, "baseline": originals[case.case_id], "baseline_log": base_log}
        for strategy, candidate in controls:
            if base_log.get("probe") is None:
                row = dict(originals[case.case_id], strategy_id=strategy, applied=False,
                           reason="baseline_probe_unavailable", log_id=f"{case.case_id}--{strategy}")
                log = dict(base_log, strategy_id=strategy, log_id=row["log_id"], reused_baseline_log_id=base_log["log_id"])
            else:
                row, log = feature_run(case, tokenizer, generate, score, hook, prompt, candidate, lock["factor"],
                                       baseline_log=base_log, strategy_id=strategy)
            entry[strategy] = {"measurement": row, "log": log}
            modified[strategy][case.case_id] = row
        result["cases"].append(entry)
    for strategy, measurements in modified.items():
        result["summary"][strategy] = summarize_holdout(cases, originals, measurements)
        result["summary"][strategy]["rescued_recency_pair_ids"] = sorted(recap_rescues(cases, originals, measurements))
    return result


def measure(args):
    if args.output.exists():
        raise FileExistsError("Use a fresh diagnostic result path")
    import torch
    from circuit_tracer.transcoder import TranscoderSet
    from circuit_tracer.utils.hf_utils import load_transcoder_from_hub

    baseline, pairs, rows, edges, activations, candidates, tc, hashes = load_evidence(args)
    lock, lock_hash = read_artifact(args.lock)
    factor = lock["factor"]
    if (lock.get("stage") != "contrast_pair_diagnostic_lock" or not 1 < factor <= 3
            or any(lock.get(key) != value for key, value in hashes.items())
            or lock["selection_sha256"] != artifact_digest({"edges": edges, "factor": factor})):
        raise ValueError("Use the matching diagnostic lock")
    graph_id = min(edges, key=lambda key: (edges[key]["Ground"] - edges[key]["Express"], key))
    flat_id = min(edges, key=lambda key: (-abs(activations[key]), key))
    if lock["graph"] != candidates[graph_id] or lock["flat"] != candidates[flat_id]:
        raise ValueError("Selection differs from the replayed candidates")
    config = baseline["run_config"]
    ref = baseline["model"]
    model, tokenizer, revision, generate, score, runtime = load_runtime(
        ref["name"], ref["revision"], args.checkpoint, "cuda", config["dtype"], config["seed"],
        config["decoding"]["max_new_tokens"],
    )
    if revision != ref["revision"] or runtime != config:
        raise ValueError("Diagnostic must replay the baseline runtime")
    transcoders, tc_config = load_transcoder_from_hub(
        f"{tc['name']}@{tc['revision']}", device=torch.device("cuda"), dtype=getattr(torch, config["dtype"]),
    )
    if not isinstance(transcoders, TranscoderSet) or tc_config.get("model_name") != ref["name"]:
        raise ValueError("Diagnostic requires the model's pinned transcoder")
    hook = GemmaFeatureHook(model, transcoders)
    metadata = {"lock_sha256": lock_hash, **hashes, "factor": factor}
    outcomes = []
    with torch.inference_mode():
        if args.transfer:
            transfer = measure_transfer(args, baseline, pairs, rows, lock, tokenizer, generate, score, hook)
            save_json(args.output, {"stage": "contrast_discovery_transfer_result", **metadata, **transfer})
            print(json.dumps({key: {"counts": summary["counts"], "pairs": summary["rescued_recency_pair_ids"]}
                              for key, summary in transfer["summary"].items()}))
            return
        for case, log, _, _ in pairs:
            reference = rows[case.case_id]
            base_log = log.model_dump()
            prompt = render_shipment_prompt(tokenizer, case)
            settings = {"graph_targeted": lock["graph"], "factor": factor, "logit_tolerance": 0}
            graph = smoke_feature(case, reference, base_log, tokenizer, generate, score, hook, settings)
            flat_row, flat_log = feature_run(case, tokenizer, generate, score, hook, prompt, lock["flat"], factor,
                                            baseline_log=base_log, strategy_id="flat-amplification")
            outcomes.append({
                "case_id": case.case_id, "approval": case.approval, "expected_service": case.expected_service,
                "baseline": reference, "baseline_log": base_log, "graph": graph,
                "flat": {"measurement": flat_row, "log": flat_log},
            })
    report = {"stage": "contrast_pair_diagnostic_result", **metadata, "cases": outcomes}
    save_json(args.output, report)
    for item in outcomes:
        print(item["approval"], item["expected_service"], item["baseline"]["service"],
              item["graph"]["patched"]["measurement"]["service"], item["flat"]["measurement"]["service"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    selecting = commands.add_parser("rank")
    selecting.add_argument("--store", type=Path, required=True)
    selecting.add_argument("--factor", type=float, default=DEFAULT_FACTOR)
    measuring = commands.add_parser("measure")
    measuring.add_argument("--lock", type=Path, required=True)
    measuring.add_argument("--checkpoint", type=Path, required=True)
    measuring.add_argument("--transfer", action="store_true", help="Replay fixed edits on the rest of discovery")
    for command in (selecting, measuring):
        for field in ("manifest", "baseline", "wide", "decision", "output"):
            command.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    try:
        (rank if args.command == "rank" else measure)(args)
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
