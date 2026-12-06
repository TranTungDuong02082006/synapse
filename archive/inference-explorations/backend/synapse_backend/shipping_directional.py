"""Select and evaluate matched two-direction interventions on shipment recaps."""

import argparse
import json
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from time import monotonic

from graph import shipment_context, shipment_directional as graph

from .inference_contracts import Candidate, InferenceRevision, InferenceTrace
from .shipping_baseline import load_runtime, run_split, save_json
from .shipping_cases import SERVICES, ShipmentManifest, render_shipment_prompt
from .shipping_context import replay as replay_context
from .shipping_directional_policy import METHODS, PROTOCOL, RULE, SITE, choose_candidates, direction, ineligible_reason, screen
from .shipping_hook import GemmaFeatureHook
from .shipping_pilot import feature_run
from .shipping_policy import artifact_digest, baseline_rows, read_artifact, summarize_holdout
from .shipping_trace import read_trace_inputs
from .verify_inference_bundle import unique_index, validate_trace


def load_baseline(manifest_path, baseline_path):
    document, manifest_sha = read_artifact(manifest_path)
    manifest = ShipmentManifest.model_validate(document)
    baseline, baseline_sha = read_artifact(baseline_path)
    if baseline.get("stage") != "discovery_baseline" or baseline.get("manifest_sha256") != manifest_sha:
        raise ValueError("Directional study requires the matching discovery baseline")
    cases = [case for case in manifest.cases if case.split == "discovery"]
    return manifest, baseline, baseline_rows(cases, baseline), {
        "manifest_sha256": manifest_sha, "baseline_sha256": baseline_sha,
    }


def append_trace(evidence, trace, candidates, case_id, activations):
    prefix = f"{case_id}/"
    features = {node.node_id: candidates[node.candidate_id] for node in trace.nodes
                if node.kind == "feature" and node.position == trace.prediction_index}
    if any(candidate.site != SITE or candidate.candidate_id not in activations for candidate in features.values()):
        raise ValueError("Directional feature is missing its locked decision site or activation")
    visible = {key: candidate for key, candidate in features.items() if activations[candidate.candidate_id] != 0}
    evidence["features"].extend({"key": prefix + key, "case_id": case_id, "candidate": candidate.candidate_id}
                                for key, candidate in visible.items())
    targets = {target.node_id: target.service for target in trace.targets}
    evidence["targets"].extend({"key": prefix + key, "case_id": case_id, "service": service}
                               for key, service in targets.items())
    strengths = defaultdict(float)
    for edge in trace.edges:
        strengths[edge.target_id] += abs(edge.weight)
    reached = set()
    for edge in trace.edges:
        source = visible.get(edge.source_id)
        target = visible.get(edge.target_id)
        # Keep a DAG at the generated decision token. Normalize using every retained incoming edge.
        if source and edge.weight and (edge.target_id in targets or (target and source.layer < target.layer)):
            evidence["flows"].append({"source": prefix + edge.source_id, "target": prefix + edge.target_id,
                                      "weight": edge.weight / strengths[edge.target_id]})
            if edge.target_id in targets:
                reached.add(targets[edge.target_id])
    return reached


def trace_evidence(manifest_path, baseline_path, traces_path):
    baseline, manifest_sha, baseline_sha, selected = read_trace_inputs(manifest_path, baseline_path, 0, directional=True)
    traces, trace_sha = read_artifact(traces_path)
    hashes = {"manifest_sha256": manifest_sha, "baseline_sha256": baseline_sha, "trace_sha256": trace_sha}
    entries = traces["traces"]
    if (traces["stage"] != "directional_discovery_traces" or traces.get("diagnostic_anchor")
            or traces.get("target_pruning") != "independent_per_service"
            or [item["case_id"] for item in entries] != [case.case_id for case, *_ in selected]
            or traces["manifest_sha256"] != manifest_sha or traces["baseline_sha256"] != baseline_sha
            or any(traces[key] != baseline[key] for key in ("model", "tokenizer"))):
        raise ValueError("Expected the complete directional discovery trace tied to this baseline")
    for key in ("device", "dtype", "seed", "chat_template_sha256"):
        if traces["run_config"][key] != baseline["run_config"][key]:
            raise ValueError(f"Trace runtime differs from discovery for {key}")
    for key in ("torch", "transformers"):
        if traces["run_config"]["runtime"][key] != baseline["run_config"]["runtime"][key]:
            raise ValueError(f"Trace runtime version differs from discovery for {key}")
    candidates = unique_index([Candidate.model_validate(row) for row in traces["candidates"]], "candidate_id")
    rows = {row["case_id"]: row for row in baseline["measurements"]}
    evidence = {key: [] for key in ("cases", "features", "targets", "flows")}
    for entry, (case, log, probe, sources) in zip(entries, selected, strict=True):
        trace = InferenceTrace.model_validate(entry["trace"])
        validate_trace(trace, candidates)
        if (entry["baseline_log_id"] != log.log_id or trace.prefix_token_ids != probe["prefix_token_ids"]
                or trace.prediction_index != probe["prediction_index"] or entry["sites"] != {**log.sites, SITE: trace.prediction_index}
                or {target.service: target.token_id for target in trace.targets} != probe["target_token_ids"]
                or [source.model_dump() for source in trace.sources] != sources):
            raise ValueError(f"Trace prefix, sources or site differ for {case.case_id}")
        activations = entry["site_activations"]
        if not all(map(isfinite, activations.values())):
            raise ValueError(f"Trace has a nonfinite activation for {case.case_id}")
        chosen, target = direction(rows[case.case_id]["service"])
        cohort = "protected" if chosen == case.expected_service else "failure"
        reached = append_trace(evidence, trace, candidates, case.case_id, activations)
        evidence["cases"].append({"case_id": case.case_id, "family": case.family_id, "chosen": chosen,
                                  "target": target, "cohort": cohort, "decision_site_targets": sorted(reached)})
    return traces, hashes, evidence, {key: value.model_dump() for key, value in candidates.items()}


def selection(manifest, baseline, traces, store, *, create=False):
    trace, hashes, evidence, candidates = trace_evidence(manifest, baseline, traces)
    digest = artifact_digest(evidence)
    if create and not store.exists():
        graph.build_store(store, digest, evidence)
    cases = {case["case_id"]: case for case in evidence["cases"]}
    scores = [[case_id, candidate, *(float(format(value, ".12g")) for value in values)]
              for case_id, candidate, *values in graph.score_cases(store, digest, cases)]
    choices = choose_candidates(cases, scores, candidates)
    return {"protocol": PROTOCOL, **hashes, "rule": RULE, "model": trace["model"], "transcoder": trace["transcoder"],
            "target_pruning": trace["target_pruning"],
            "trace_run_config": trace["run_config"], "trace_seconds": sum(row["seconds"] for row in trace["traces"]),
            "evidence_sha256": digest, "choices": choices, "ready": set(choices) == set(SERVICES),
            "decision_site_targets": {row["case_id"]: row["decision_site_targets"] for row in evidence["cases"]},
            "case_scores": scores}


def unchanged(row, method, reason):
    return {**row, "strategy_id": method, "applied": False, "reason": reason}


def observed_norm(row, log, candidate, position):
    site = log["observed_site"] or {}
    expected = {"layer": candidate["layer"], "position": position, "feature_index": candidate["feature_index"]}
    norm = site.get("delta_norm", 0.0)
    if (not row["applied"] or log["decoding_guard"] or log["resolved_site"] != expected
            or not isfinite(norm)):
        return 0.0
    return norm


def measure_pair(case, original, log, choices, tokenizer, generate, score, hook, *, smoke=False):
    reason = ineligible_reason(case, original)
    controls, attempts, planned = {}, {}, None
    if reason is None:
        choice = choices[original["service"]]
        candidates = choice["candidates"]
        probe = log["probe"]
        if probe is None:
            raise ValueError("An eligible decision is missing its locked token probe")
        planned = hook.match_amplifications(choice["layer"], probe["prediction_index"], probe["prefix_token_ids"],
                                            score, probe["target_token_ids"],
                                            sorted({item["feature_index"] for item in candidates.values()}),
                                            max_factor=RULE["max_amplification"], tolerance=RULE["relative_norm_tolerance"])
        reason = "unmatched_probe_norms" if planned is None else None
    if reason is None:
        prompt = render_shipment_prompt(tokenizer, case)
        if smoke:
            candidate = candidates[METHODS[0]]
            neutral, neutral_log = feature_run(case, tokenizer, generate, score, hook, prompt, candidate, 1.0,
                                              baseline_log=log, strategy_id="zero_dose_control")
            site = neutral_log["observed_site"] or {}
            if (neutral["applied"] or site.get("delta_norm") != 0 or site.get("probe_delta_norm") != 0
                    or neutral_log["output_token_ids"] != log["output_token_ids"]
                    or neutral["logits"] != original["logits"] or neutral_log["decoding_guard"]):
                raise ValueError("Zero-dose hook did not reproduce the locked baseline")
            controls["zero_dose_verified"] = True
        for method in METHODS:
            candidate = candidates[method]
            started = monotonic()
            row, edited_log = feature_run(case, tokenizer, generate, score, hook, prompt, candidate,
                                          planned[candidate["feature_index"]]["factor"], baseline_log=log, strategy_id=method)
            attempts[method] = {"measurement": row, "log": edited_log, "seconds": monotonic() - started}
        norms = [observed_norm(entry["measurement"], entry["log"], candidates[method], probe["prediction_index"])
                 for method, entry in attempts.items()]
        if min(norms) <= 0 or max(norms) - min(norms) > RULE["relative_norm_tolerance"] * max(norms):
            reason = "unmatched_generation_norms"
        if smoke:
            restored = generate(prompt.input_token_ids)
            if restored[1] != log["output_token_ids"]:
                raise ValueError("Removing both hooks did not restore the locked baseline")
            controls["hooks_removed_verified"] = True
    effective = {method: unchanged(original, method, reason) if reason else attempts[method]["measurement"]
                 for method in METHODS}
    return {"case_id": case.case_id, "exclusion": reason, "attempts": attempts, "effective": effective,
            "planned": {str(feature): values for feature, values in planned.items()} if planned is not None else None,
            "controls": controls}


def is_correct(case, row):
    return row["status"] == "valid" and row["service"] == case.expected_service


def compare(cases, baseline, rows):
    summaries, split_directions = {}, {}
    for method in (*METHODS, "relate_retrieved_context", "relate_active_service"):
        revised = {case.case_id: rows[case.case_id]["effective"][method] for case in cases}
        summary = summarize_holdout(cases, baseline, revised)
        summary["correct"] = sum(is_correct(case, revised[case.case_id]) for case in cases)
        agreement = [case for case in cases if case.confirmed_service == case.proposed_service]
        summary["source_agreement"] = {"total": len(agreement),
                                       "correct": sum(is_correct(case, revised[case.case_id]) for case in agreement)}
        summaries[method] = summary
        directions = {}
        for original in SERVICES:
            ids = {case.case_id for case in cases if baseline[case.case_id]["service"] == original}
            directions[original] = {label: len(ids.intersection(summary["case_ids"][label]))
                                    for label in ("baseline_correct", "baseline_wrong", "rescued", "regressed", "applied")}
        split_directions[method] = directions
    return summaries, split_directions


def discovery_gate(summaries, directions):
    primary = METHODS[0]
    current = summaries[primary]
    bounds = current["baseline_correct_failure_bounds"]
    return all(directions[primary][service]["rescued"] > 0 for service in SERVICES) and bounds["if_all_unavailable_failed"] == 0


def paired_comparison(cases, rows):
    """Compute a one-sided paired sign-flip test of the net correct calls per family."""
    primary, control = METHODS
    gains = Counter()
    for case in cases:
        pair = rows[case.case_id]["effective"]
        gains[case.family_id] += is_correct(case, pair[primary]) - is_correct(case, pair[control])
    observed = sum(gains.values())
    distribution = Counter({0: 1})
    for gain in (value for value in gains.values() if value):
        combined = Counter()
        for total, count in distribution.items():
            combined[total + gain] += count
            combined[total - gain] += count
        distribution = combined
    return {"net_correct_calls": observed, "by_family": dict(sorted(gains.items())),
            "one_sided_p": sum(count for total, count in distribution.items() if total >= observed)
            / sum(distribution.values())}


def validate_discovery(path, locked, lock_sha, manifest, discovery_rows):
    report, digest = read_artifact(path)
    cases = [case for case in manifest.cases if case.split == "discovery"]
    rows = {entry["case_id"]: entry for entry in report["cases"]}
    if (report["protocol"] != PROTOCOL or report["split"] != "discovery" or report["selection_sha256"] != lock_sha
            or report["manifest_sha256"] != locked["manifest_sha256"]
            or report["baseline_sha256"] != locked["baseline_sha256"] or set(rows) != set(discovery_rows)
            or len(rows) != len(report["cases"])):
        raise ValueError("Holdout requires the complete report from this locked discovery replay")
    summaries, directions = compare(cases, discovery_rows, rows)
    verified = {discovery_rows[case_id]["service"] for case_id, row in rows.items()
                if row["controls"] == {"zero_dose_verified": True, "hooks_removed_verified": True}
                and set(row["attempts"]) == set(METHODS)}
    if (summaries != report["summaries"] or directions != report["directions"] or report["gate_ready"] is not True
            or verified != set(SERVICES) or not discovery_gate(summaries, directions)):
        raise ValueError("Discovery did not pass the locked gate in both directions. Holdout remains closed.")
    return digest


def measure_study(args):
    started = monotonic()
    if args.output.exists():
        raise FileExistsError("Use a fresh directional report directory")
    lock, lock_sha = read_artifact(args.lock)
    if lock != selection(args.manifest, args.baseline, args.traces, args.store):
        raise ValueError("Selection differs from the locked Relate discovery scores")
    if lock["ready"] is not True:
        raise ValueError("There is no independently supported same-layer pool in both directions")
    manifest, baseline, discovery_rows, hashes = load_baseline(args.manifest, args.baseline)
    validation_sha = None
    if args.split == "holdout":
        if args.discovery_results is None:
            raise ValueError("Holdout requires the completed discovery report")
        validation_sha = validate_discovery(args.discovery_results, lock, lock_sha, manifest, discovery_rows)

    import torch
    from circuit_tracer.transcoder import TranscoderSet
    from circuit_tracer.utils.hf_utils import load_transcoder_from_hub

    if not torch.cuda.is_available():
        raise RuntimeError("Directional measurement requires CUDA")
    if args.max_gpu_mib is not None:
        free, total = torch.cuda.mem_get_info()
        cap = args.max_gpu_mib * 1024**2
        if cap <= 0 or cap + 8192 * 1024**2 > free:
            raise ValueError("Requested CUDA cap must leave at least 8192 MiB available")
        torch.cuda.set_per_process_memory_fraction(cap / total)
    config, reference = baseline["run_config"], baseline["model"]
    model, tokenizer, revision, generate, score, runtime = load_runtime(
        reference["name"], reference["revision"], args.checkpoint, "cuda", config["dtype"], config["seed"],
        config["decoding"]["max_new_tokens"],
    )
    if revision != reference["revision"] or runtime != config:
        raise ValueError("Directional replay must share the original checkpoint and decoding runtime")
    tc = InferenceRevision.model_validate(lock["transcoder"])
    transcoders, tc_config = load_transcoder_from_hub(f"{tc.name}@{tc.revision}", device=torch.device("cuda"),
                                                    dtype=getattr(torch, config["dtype"]))
    if not isinstance(transcoders, TranscoderSet) or tc_config.get("model_name") != reference["name"]:
        raise ValueError("Directional replay requires the locked per-layer Gemma transcoder")
    hook = GemmaFeatureHook(model, transcoders)
    args.output.mkdir(parents=True)
    cases = [case for case in manifest.cases if case.split == args.split]
    smoke_done, rows = set(), {}
    with torch.inference_mode():
        baseline_path = args.baseline
        if args.split == "holdout":
            baseline = {**run_split(manifest, tokenizer, generate, score, split="holdout"),
                        "manifest_sha256": hashes["manifest_sha256"], "model": reference, "run_config": runtime}
            baseline_path = args.output / "baseline.json"
            save_json(baseline_path, baseline)
        originals = baseline_rows(cases, baseline)
        logs = {log["case_id"]: log for log in baseline["logs"]}
        for case in cases:
            original = originals[case.case_id]
            item = measure_pair(case, original, logs[case.case_id], lock["choices"], tokenizer, generate, score, hook,
                                smoke=original["service"] not in smoke_done)
            rows[case.case_id] = item
            if item["controls"]:
                smoke_done.add(original["service"])
        context_started = monotonic()
        app_source, app_orders, app_turns = shipment_context.project(args.manifest, baseline_path, split=args.split)
        context_store = args.output / "application.rl"
        shipment_context.ingest(context_store, app_source, app_orders, app_turns)
        context = {entry["case_id"]: entry for entry in shipment_context.read_context(context_store)["cases"]}
        context_seconds = monotonic() - context_started
        retrieval_started = monotonic()
        application = replay_context(cases, originals, context, tokenizer, generate, profiles=("retrieved-context",))
        retrieval_seconds = monotonic() - retrieval_started
        for entry in application["measurements"]:
            case_id = entry["case_id"]
            rows[case_id]["effective"]["relate_retrieved_context"] = entry
            rows[case_id]["effective"]["relate_active_service"] = {
                "case_id": case_id, "status": "valid", "service": context[case_id]["active_service"], "applied": None,
            }
    summaries, directions = compare(cases, originals, rows)
    primary, control = (summaries[method] for method in METHODS)
    paired = paired_comparison(cases, rows)
    result = {"protocol": PROTOCOL, "split": args.split, "selection_sha256": lock_sha,
              **app_source, "discovery_results_sha256": validation_sha,
              "cases": list(rows.values()), "summaries": summaries, "directions": directions,
              "baseline_correct": sum(is_correct(case, originals[case.case_id]) for case in cases),
              "paired_graph_vs_direct": paired,
              "coverage": dict(Counter(row["exclusion"] or "matched" for row in rows.values())),
              "seconds": {"trace_discovery": lock["trace_seconds"], "replay_total": monotonic() - started,
                          "attempts_by_method": {method: sum(row["attempts"].get(method, {}).get("seconds", 0.0)
                                                             for row in rows.values()) for method in METHODS},
                          "relate_application_query": context_seconds, "relate_retrieved_context": retrieval_seconds},
              "gate_ready": smoke_done == set(SERVICES) and discovery_gate(summaries, directions)}
    if args.split == "holdout":
        result["paths_ahead_of_direct"] = (result["gate_ready"]
            and paired["net_correct_calls"] > 0 and paired["one_sided_p"] <= RULE["holdout_one_sided_alpha"]
            and primary["counts"]["rescued"] > control["counts"]["rescued"]
            and primary["baseline_correct_failure_bounds"]["if_all_unavailable_failed"]
                <= control["baseline_correct_failure_bounds"]["if_all_unavailable_failed"])
    save_json(args.output / "results.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("screen", "lock", "measure"):
        command = commands.add_parser(name)
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--baseline", type=Path, required=True)
        if name != "screen":
            command.add_argument("--traces", type=Path, required=True)
            command.add_argument("--store", type=Path, required=True)
            command.add_argument("--output", type=Path, required=True)
    command.add_argument("--split", choices=("discovery", "holdout"), required=True)
    command.add_argument("--lock", type=Path, required=True)
    command.add_argument("--checkpoint", type=Path, required=True)
    command.add_argument("--discovery-results", type=Path)
    command.add_argument("--max-gpu-mib", type=int)
    args = parser.parse_args()
    try:
        if args.command == "screen":
            manifest, _, rows, hashes = load_baseline(args.manifest, args.baseline)
            content = {**hashes, **screen([case for case in manifest.cases if case.split == "discovery"], rows)}
        elif args.command == "lock":
            if args.output.exists():
                raise FileExistsError("Use a fresh selection file")
            result = selection(args.manifest, args.baseline, args.traces, args.store, create=True)
            save_json(args.output, result)
            content = {"ready": result["ready"], "directions_with_candidates": sorted(result["choices"]),
                       "cases_with_both_logit_edges": sum(
                           len(targets) == len(SERVICES) for targets in result["decision_site_targets"].values()
                       )}
        else:
            result = measure_study(args)
            content = {"gate_ready": result["gate_ready"], "directions": result["directions"],
                       "correct": {method: row["correct"] for method, row in result["summaries"].items()},
                       "paths_ahead_of_direct": result.get("paths_ahead_of_direct")}
        print(json.dumps(content, indent=2))
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
