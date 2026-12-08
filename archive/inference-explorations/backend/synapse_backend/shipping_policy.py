"""Select and evaluate one approval-site feature for the shipment pilot."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from .inference_contracts import Candidate, InferenceLog, InferenceTrace, Measurement
from .shipping_baseline import pair_outcome, summarize_pairs
from .shipping_cases import REPAIR_INSTRUCTION, ShipmentManifest, conflict_pairs, parse_shipment_call, token_digest
from .verify_inference_bundle import unique_index, validate_trace


PILOT_VERSION = 1
RULE = {
    "version": PILOT_VERSION,
    "site": "approval_end",
    "target": "approved_side_of_sticky_old_pair",
    "graph_order": ["fix_votes_minus_protection_votes_desc", "fix_votes_desc", "candidate_id_asc"],
    "single_case_order": ["wrong_margin_desc", "case_id_asc", "strongest_positive_confirmed_path_desc",
                          "candidate_id_asc"],
    "random_norm_tolerance": 0.25,
    "hook_tensor": "post_feedforward_layernorm_output",
    "prompt_repair": REPAIR_INSTRUCTION,
}


def artifact_digest(payload):
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def read_artifact(path):
    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def baseline_rows(cases, baseline):
    rows = [Measurement.model_validate(row) for row in baseline["measurements"]]
    indexed = unique_index(rows, "case_id")
    if set(indexed) != {case.case_id for case in cases} or any(row.strategy_id != "baseline" for row in rows):
        raise ValueError("Baseline must contain exactly one row per case in its split")
    for row in rows:
        if (row.status == "valid") != (row.service is not None) or row.applied is not None:
            raise ValueError("Baseline status and parsed service disagree")
    return {case_id: row.model_dump() for case_id, row in indexed.items()}


def support(trace, candidates, service, source_roles):
    positions = [source.end - 1 for source in trace.sources if source.source_role == "approval"]
    if not positions:
        return {}
    nodes = {node.node_id: node for node in trace.nodes}
    strengths = {}
    for path in trace.paths:
        if path.target_service != service or path.source_role not in source_roles or path.signed_score <= 0:
            continue
        for node_id in path.node_ids:
            node = nodes[node_id]
            candidate = candidates.get(node.candidate_id)
            if candidate is not None and candidate.site == RULE["site"] and node.position == positions[0]:
                strengths[candidate.candidate_id] = max(strengths.get(candidate.candidate_id, 0), path.signed_score)
    return strengths


def build_pilot_lock(manifest_path, baseline_path, trace_path, *, factor, random_seeds, logit_tolerance=0.0):
    if not 0 <= factor < 1 or not 0 <= logit_tolerance < float("inf"):
        raise ValueError("Use an attenuation factor in [0, 1) and a finite nonnegative logit tolerance")
    if not random_seeds or any(seed < 0 for seed in random_seeds) or len(set(random_seeds)) != len(random_seeds):
        raise ValueError("Provide distinct nonnegative seeds for the matched-random runs")
    manifest, manifest_sha = read_artifact(manifest_path)
    baseline, baseline_sha = read_artifact(baseline_path)
    exports, trace_sha = read_artifact(trace_path)
    cases = [case for case in ShipmentManifest.model_validate(manifest).cases if case.split == "discovery"]
    if baseline.get("stage") != "discovery_baseline" or baseline.get("manifest_sha256") != manifest_sha:
        raise ValueError("Discovery baseline does not match the manifest")
    if (exports.get("stage") not in {"discovery_trace_pair", "discovery_traces"}
            or exports.get("manifest_sha256") != manifest_sha or exports.get("baseline_sha256") != baseline_sha):
        raise ValueError("Discovery traces do not match the baseline")
    if any(exports[key] != baseline[key] for key in ("model", "tokenizer")):
        raise ValueError("Trace and baseline revisions differ")
    rows = baseline_rows(cases, baseline)
    candidates = unique_index([Candidate.model_validate(item) for item in exports["candidates"]], "candidate_id")
    logs = unique_index([InferenceLog.model_validate(row) for row in baseline["logs"]], "log_id")
    if set(logs) != {row["log_id"] for row in rows.values()}:
        raise ValueError("Discovery baseline must contain exactly one referenced log per case")
    for case_id, row in rows.items():
        log = logs[row["log_id"]]
        if (log.case_id, log.strategy_id) != (case_id, "baseline"):
            raise ValueError("Discovery log is assigned to the wrong measurement")
        if row["status"] == "valid" and (log.raw_output is None or parse_shipment_call(log.raw_output) != row["service"]):
            raise ValueError("Discovery service does not match its recorded call")
        if log.input_token_ids is None or token_digest(log.input_token_ids) != log.input_token_sha256:
            raise ValueError("Discovery log token IDs disagree with the input hash")
    traces = {}
    attempted = set()
    for item in exports["traces"]:
        case_id = item["case_id"]
        if case_id not in rows or case_id in attempted or item["baseline_log_id"] != rows[case_id]["log_id"]:
            raise ValueError("Expected unique discovery trace records bound to their baseline logs")
        attempted.add(case_id)
        if item["trace"] is None:
            continue
        trace = InferenceTrace.model_validate(item["trace"])
        validate_trace(trace, candidates)
        log = logs[item["baseline_log_id"]]
        probe = log.probe
        if (trace.prefix_token_ids != probe["prefix_token_ids"] or trace.prediction_index != probe["prediction_index"]
                or {target.service: target.token_id for target in trace.targets} != probe["target_token_ids"]
                or trace.prefix_token_ids[:len(log.input_token_ids)] != log.input_token_ids
                or [source.model_dump() for source in trace.sources] != log.sources):
            raise ValueError("Trace prefix, targets or sources differ from the locked baseline probe")
        traces[case_id] = trace
    failures = {approved.case_id for _, approved, rejected in conflict_pairs(cases)
                if pair_outcome(approved, rejected, rows) == "sticky_old"}
    correct = {case.case_id for case in cases if rows[case.case_id]["status"] == "valid"
               and rows[case.case_id]["service"] == case.expected_service}
    failure_support = {
        case_id: support(traces[case_id], candidates, rows[case_id]["service"], {"confirmed"})
        for case_id in sorted(failures & traces.keys())
    }
    correct_support = {
        case_id: support(traces[case_id], candidates, rows[case_id]["service"], {"confirmed", "proposed", "approval"})
        for case_id in sorted(correct & traces.keys())
    }
    ranking = []
    for candidate_id in sorted({key for strengths in failure_support.values() for key in strengths}):
        fixes = [case_id for case_id, strengths in failure_support.items() if candidate_id in strengths]
        protections = [case_id for case_id, strengths in correct_support.items() if candidate_id in strengths]
        ranking.append({"candidate_id": candidate_id, "failure_case_ids": fixes, "protected_case_ids": protections,
                        "fix_votes": len(fixes), "protection_votes": len(protections),
                        "score": len(fixes) - len(protections)})
    ranking.sort(key=lambda row: (-row["score"], -row["fix_votes"], row["candidate_id"]))

    # Choose the source case before inspecting its graph to keep the comparator single-case.
    expected = {case.case_id: case.expected_service for case in cases}
    scored_failures = [case_id for case_id in failures if rows[case_id]["logits"] is not None]

    def wrong_margin(case_id):
        row = rows[case_id]
        return row["logits"][row["service"]] - row["logits"][expected[case_id]]

    single_source = min(scored_failures, key=lambda case_id: (-wrong_margin(case_id), case_id), default=None)
    single_support = failure_support.get(single_source, {})
    single = min(single_support, key=lambda item: (-single_support[item], item), default=None)
    graph = ranking[0]["candidate_id"] if ranking else None
    graph_families = {case.family_id for case in cases if ranking and case.case_id in ranking[0]["failure_case_ids"]}
    missing = [label for label, value in (
        ("cross_case_support", len(graph_families) >= 2),
        ("traced_correct_discovery", correct_support),
        ("single_case_candidate", single),
    ) if not value]
    if graph is not None and graph == single:
        missing.append("distinct_graph_and_single_case_candidates")
    return {
        "stage": "shipment_pilot_lock", "pilot_version": PILOT_VERSION,
        "rule_sha256": artifact_digest(RULE), "manifest_sha256": manifest_sha, "baseline_sha256": baseline_sha,
        "trace_sha256": trace_sha, "model": baseline["model"], "tokenizer": baseline["tokenizer"],
        "transcoder": exports["transcoder"], "baseline_run_config": baseline["run_config"],
        "factor": factor, "random_seeds": list(random_seeds), "logit_tolerance": logit_tolerance,
        "graph_targeted": candidates[graph].model_dump() if graph else None,
        "single_case": {"source_case_id": single_source, "candidate": candidates[single].model_dump() if single else None},
        "ranking": ranking, "discovery_coverage": {
            "target_wrong_case_ids": sorted(failures), "correct_case_ids": sorted(correct),
            "traced_target_wrong_case_ids": sorted(failure_support), "traced_correct_case_ids": sorted(correct_support),
        },
        "holdout_ready": not missing, "holdout_blockers": missing,
    }


def summarize_holdout(cases, baseline, comparison):
    """Keep missing runs in the cohort and report family-level outcomes."""
    expected_ids = {case.case_id for case in cases}
    if set(baseline) != expected_ids or set(comparison) != expected_ids:
        raise ValueError("Holdout results must cover the same locked cases")
    outcome_ids = {key: [] for key in ("baseline_correct", "baseline_wrong", "rescued", "regressed",
                                      "invalid_output", "unavailable", "applied", "not_applied",
                                      "correct_invalid_output", "correct_unavailable")}
    families = {}
    for case in cases:
        case_id = case.case_id
        original, revised = baseline[case_id], comparison[case_id]
        family = families.setdefault(case.family_id, Counter())
        family["total"] += 1
        if revised["status"] != "valid":
            outcome_ids[revised["status"]].append(case_id)
            family[revised["status"]] += 1
        if revised["applied"] is not None:
            key = "applied" if revised["applied"] else "not_applied"
            outcome_ids[key].append(case_id)
        if original["status"] != "valid":
            continue
        correct = original["service"] == case.expected_service
        outcome_ids["baseline_correct" if correct else "baseline_wrong"].append(case_id)
        if revised["status"] != "valid":
            if correct:
                outcome_ids[f"correct_{revised['status']}"].append(case_id)
            continue
        now_correct = revised["service"] == case.expected_service
        if correct != now_correct:
            key = "rescued" if now_correct else "regressed"
            outcome_ids[key].append(case_id)
            family[key] += 1
    return {
        "total_cases": len(cases), "case_ids": outcome_ids, "counts": {key: len(ids) for key, ids in outcome_ids.items()},
        "by_family": {family: dict(counts) for family, counts in sorted(families.items())},
        "pairs": summarize_pairs(cases, comparison, baseline=baseline),
        "baseline_correct_failure_bounds": {
            "denominator": len(outcome_ids["baseline_correct"]),
            "observed": len(outcome_ids["regressed"]) + len(outcome_ids["correct_invalid_output"]),
            "if_all_unavailable_failed": sum(
                len(outcome_ids[key]) for key in ("regressed", "correct_invalid_output", "correct_unavailable")
            ),
        },
    }


def compare_rescues(cases, baseline, graph, single):
    """Descriptive matched-case counts on wrong baseline calls, grouped by family."""
    groups = {}
    outcome_ids = {label: [] for label in ("both_rescue", "graph_only", "single_only", "neither", "missing")}
    for case in cases:
        case_id = case.case_id
        before, a, b = baseline[case_id], graph[case_id], single[case_id]
        if before["status"] != "valid" or before["service"] == case.expected_service:
            continue
        if a["status"] == "unavailable" or b["status"] == "unavailable":
            outcome = "missing"
        else:
            a_correct = a["status"] == "valid" and a["service"] == case.expected_service
            b_correct = b["status"] == "valid" and b["service"] == case.expected_service
            outcome = {(True, True): "both_rescue", (True, False): "graph_only",
                       (False, True): "single_only", (False, False): "neither"}[a_correct, b_correct]
        outcome_ids[outcome].append(case_id)
        groups.setdefault(case.family_id, Counter())[outcome] += 1
    return {
        "case_ids": outcome_ids, "counts": {key: len(ids) for key, ids in outcome_ids.items()},
        "by_family": {family: dict(counts) for family, counts in sorted(groups.items())},
    }
