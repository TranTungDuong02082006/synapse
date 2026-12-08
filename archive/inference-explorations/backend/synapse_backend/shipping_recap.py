"""Select and audit approval-sensitive recap interventions."""

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .inference_contracts import Candidate, InferenceTrace
from .shipping_baseline import pair_outcome, save_json
from .shipping_cases import REPAIR_INSTRUCTION, conflict_pairs
from .shipping_policy import artifact_digest, read_artifact
from .shipping_trace import read_trace_inputs
from .verify_inference_bundle import unique_index, validate_trace


RULE = {
    "version": 1, "target": "rejected_case_in_recency_pair", "roles": ["proposed", "recap"],
    "rank": "distinct_failure_families_minus_correct_families",
    "flat": "top_quartile_of_absolute_activation_per_case",
    "single_case": "highest_wrong_margin_then_strongest_positive_path",
    "factor": 0.5, "random_seeds": [19, 27], "logit_tolerance": 0.0, "prompt_repair": REPAIR_INSTRUCTION,
    "demo_min_net_rescues": 2, "demo_min_graph_only_families": 2,
}
SITES = ("prefill_end", "status_token")
DIAGNOSTIC_SITES = ("recap_service", "decision_prefix")


def materialize_evidence(manifest_path, baseline_path, trace_path):
    artifact, trace_hash = read_artifact(trace_path)
    stage = artifact["stage"]
    if stage not in {"recap_diagnostic_traces", "recap_discovery_traces"}:
        raise ValueError("Expected recap-specific trace evidence")
    entries = artifact["traces"]
    diagnostic = stage == "recap_diagnostic_traces"
    extra_anchor = artifact.get("diagnostic_anchor")
    if extra_anchor is not None and (not diagnostic or extra_anchor not in DIAGNOSTIC_SITES):
        raise ValueError("Additional recap sites are reserved for pair diagnostics")
    pair_index = artifact.get("diagnostic_pair_index")
    if diagnostic and (type(pair_index) is not int or pair_index < 0):
        raise ValueError("Diagnostic trace must identify its single recap pair")
    baseline, manifest_hash, baseline_hash, selected = read_trace_inputs(
        manifest_path, baseline_path, 0, recap_pair_index=pair_index, all_recap=not diagnostic,
    )
    identity = {"manifest_sha256": manifest_hash, "baseline_sha256": baseline_hash}
    if (any(artifact.get(key) != value for key, value in identity.items())
            or any(artifact.get(key) != baseline[key] for key in ("model", "tokenizer"))
            or [entry["case_id"] for entry in entries] != [case.case_id for case, *_ in selected]):
        raise ValueError("Recap trace lineage does not reproduce from the discovery baseline")
    identity["trace_sha256"] = trace_hash
    candidates = unique_index([Candidate.model_validate(item) for item in artifact["candidates"]], "candidate_id")
    all_rows = {row["case_id"]: row for row in baseline["measurements"]}
    evidence = {part: [] for part in ("cases", "sources", "targets", "features", "instances", "paths", "passages")}
    sites = (*SITES, extra_anchor) if extra_anchor else SITES
    evidence["features"] = [item.model_dump() for item in candidates.values() if item.site in sites]
    activations = {}
    margins = {}
    for entry, (case, log, probe, source_rows) in zip(entries, selected, strict=True):
        trace = InferenceTrace.model_validate(entry["trace"])
        validate_trace(trace, candidates)
        recorded_sites = dict(entry["sites"])
        if extra_anchor == "recap_service":
            recap_source = next(source for source in trace.sources if source.source_role == "recap")
            if not recap_source.start <= recorded_sites.pop(extra_anchor, -1) < recap_source.end:
                raise ValueError("Diagnostic proposal token must lie in the original recap span")
        elif extra_anchor == "decision_prefix":
            if recorded_sites.pop(extra_anchor, -1) != trace.prediction_index:
                raise ValueError("Diagnostic decision token must be the end of the recorded probe")
        if (entry["baseline_log_id"] != log.log_id or trace.prefix_token_ids != probe["prefix_token_ids"]
                or {target.service: target.token_id for target in trace.targets} != probe["target_token_ids"]
                or [source.model_dump() for source in trace.sources] != source_rows or recorded_sites != log.sites):
            raise ValueError("Recap trace does not match its source spans, probe or hook positions")
        row = all_rows[case.case_id]
        cohort = "correct" if row["service"] == case.expected_service else "failure"
        evidence["cases"].append({"case_id": case.case_id, "family_id": case.family_id,
                                  "cohort": cohort, "chosen": row["service"]})
        margins[case.case_id] = row["logits"][row["service"]] - row["logits"][case.expected_service]
        key = case.case_id + "/"
        evidence["sources"].extend({"key": key + source.source_role, "role": source.source_role, "case_id": case.case_id}
                                   for source in trace.sources)
        evidence["targets"].extend({"key": key + target.service, "service": target.service} for target in trace.targets)
        instances = {}
        for node in trace.nodes:
            candidate = candidates.get(node.candidate_id)
            if candidate is not None and entry["sites"].get(candidate.site) == node.position:
                instances[node.node_id] = candidate.candidate_id
                evidence["instances"].append({"key": key + node.node_id, "candidate_id": candidate.candidate_id,
                                               "case_id": case.case_id, "position": node.position})
        logged = entry["site_activations"]
        if set(logged) != set(instances.values()) or not all(math.isfinite(value) for value in logged.values()):
            raise ValueError("Activation comparator must use the same retained feature instances")
        activations[case.case_id] = logged
        # Retain the strongest witness for each sign, source, target and feature instance.
        witnesses = {}
        for path in trace.paths:
            for node_id in path.node_ids:
                if node_id in instances:
                    witness = path.source_role, path.target_service, path.signed_score > 0, node_id
                    previous = witnesses.get(witness)
                    if previous is None or abs(path.signed_score) > abs(previous.signed_score):
                        witnesses[witness] = path
        path_keys = set()
        for (_, _, _, node_id), path in witnesses.items():
            path_key = key + path.path_id
            if path_key not in path_keys:
                path_keys.add(path_key)
                evidence["paths"].append({"key": path_key, "source": key + path.source_role, "score": path.signed_score,
                                          "target": key + path.target_service, "case_id": case.case_id})
            evidence["passages"].append({"path": path_key, "instance": key + node_id})
    return artifact, baseline, candidates, identity, evidence, activations, margins


def summarize_votes(records, cases):
    votes = defaultdict(set)
    for candidate, case_id in records:
        votes[candidate].add(case_id)
    results = []
    for candidate, case_ids in votes.items():
        failures = sorted(case_id for case_id in case_ids if cases[case_id]["cohort"] == "failure")
        if not failures:
            continue
        protected = sorted(case_id for case_id in case_ids if cases[case_id]["cohort"] == "correct")
        results.append({
            "candidate_id": candidate,
            "fix_families": len({cases[case_id]["family_id"] for case_id in failures}),
            "protection_families": len({cases[case_id]["family_id"] for case_id in protected}),
            "failure_case_ids": failures, "protected_case_ids": protected,
        })
    return sorted(results, key=lambda row: (row["protection_families"] - row["fix_families"],
                                            -row["fix_families"], row["candidate_id"]))


def rank_controls(evidence, activations, margins, candidates, site):
    cases = {row["case_id"]: row for row in evidence["cases"]}
    sources = {row["key"]: row["role"] for row in evidence["sources"]}
    targets = {row["key"]: row["service"] for row in evidence["targets"]}
    paths = {row["key"]: row for row in evidence["paths"]}
    instances = {row["key"]: row["candidate_id"] for row in evidence["instances"]}
    graph_votes = []
    strengths = defaultdict(dict)
    for passage in evidence["passages"]:
        candidate, path = instances[passage["instance"]], paths[passage["path"]]
        case_id = path["case_id"]
        if candidates[candidate].site != site or path["score"] <= 0 or targets[path["target"]] != cases[case_id]["chosen"]:
            continue
        if cases[case_id]["cohort"] == "failure" and sources[path["source"]] not in RULE["roles"]:
            continue
        graph_votes.append((candidate, case_id))
        strengths[case_id][candidate] = max(strengths[case_id].get(candidate, 0.0), path["score"])
    flat_votes = []
    for case_id, values in activations.items():
        ranked = sorted((key for key in values if candidates[key].site == site and values[key] != 0),
                        key=lambda key: (-abs(values[key]), key))
        flat_votes.extend((candidate, case_id) for candidate in ranked[:math.ceil(len(ranked) / 4)])
    single_case_id = min((case_id for case_id, row in cases.items() if row["cohort"] == "failure"),
                         key=lambda case_id: (-margins[case_id], case_id), default=None)
    single_scores = strengths.get(single_case_id, {})
    single_id = min(single_scores, key=lambda key: (-single_scores[key], key), default=None)
    return summarize_votes(graph_votes, cases), summarize_votes(flat_votes, cases), single_case_id, single_id


def recap_lock(manifest, baseline_path, traces, site, *, store=None):
    if site not in (*SITES, *DIAGNOSTIC_SITES):
        raise ValueError("Use a declared recap intervention site")
    trace, baseline, candidates, identity, evidence, activations, margins = materialize_evidence(
        manifest, baseline_path, traces,
    )
    if site in DIAGNOSTIC_SITES and trace.get("diagnostic_anchor") != site:
        raise ValueError("This anchor requires its separate diagnostic trace")
    reference, flat, single_case_id, single_id = rank_controls(evidence, activations, margins, candidates, site)
    evidence_digest = artifact_digest(evidence)
    ranked = reference
    if store is not None:
        from graph.recap import build_store, ranking

        if not store.exists():
            build_store(store, evidence, evidence_digest)
        ranked = ranking(store, site, evidence_digest)
        if ranked != reference:
            raise RuntimeError("Relate ranking differs from the independent evidence oracle")
    graph_id = ranked[0]["candidate_id"] if ranked else None
    flat_id = flat[0]["candidate_id"] if flat else None
    blocked = []
    if trace["stage"] != "recap_discovery_traces":
        blocked.append("diagnostic_pair_only")
    if not ranked or ranked[0]["fix_families"] < 2:
        blocked.append("insufficient_cross_family_support")
    if not flat_id or flat_id == graph_id:
        blocked.append("no_distinct_flat_comparator")
    if not single_id:
        blocked.append("no_single_case_comparator")
    def spec(candidate_id):
        return candidates[candidate_id].model_dump() if candidate_id else None

    return {
        "stage": "recap_pilot_lock", "pilot_version": RULE["version"], "rule_sha256": artifact_digest(RULE),
        **identity, "evidence_sha256": evidence_digest, "site": site,
        "baseline_run_config": baseline["run_config"], "model": baseline["model"], "tokenizer": baseline["tokenizer"],
        "transcoder": trace["transcoder"], "ranking": ranked, "flat_ranking": flat,
        "graph_targeted": spec(graph_id), "flat_targeted": spec(flat_id),
        "single_case": {"source_case_id": single_case_id, "candidate": spec(single_id)},
        **{key: RULE[key] for key in ("factor", "random_seeds", "logit_tolerance")},
        "holdout_ready": not blocked, "holdout_blockers": blocked,
    }


def recap_rescues(cases, baseline, rows):
    return {
        pair_id: approved.family_id
        for pair_id, approved, rejected in conflict_pairs(cases)
        if pair_outcome(approved, rejected, baseline) == "recency"
        and pair_outcome(approved, rejected, rows) == "both_correct"
    }


def graph_impact(cases, baseline, strategies):
    rescued = {name: recap_rescues(cases, baseline, rows) for name, rows in strategies.items()}
    graph, flat = rescued["graph-targeted"], rescued["flat-targeted"]
    graph_only = sorted(graph.keys() - flat.keys())
    losses = {}
    for name, rows in strategies.items():
        losses[name] = sum(baseline[case.case_id]["status"] == "valid"
                           and baseline[case.case_id]["service"] == case.expected_service
                           and (rows[case.case_id]["status"] != "valid"
                                or rows[case.case_id]["service"] != case.expected_service) for case in cases)
    gain = len(graph) - len(flat)
    families = sorted({graph[pair_id] for pair_id in graph_only})
    return {
        "rescued_pair_ids": {name: sorted(items) for name, items in rescued.items()},
        "baseline_correct_losses_including_unavailable": losses,
        "graph_minus_flat_rescues": gain, "graph_only_families": families,
        "meets_pilot_demo_bar": gain >= RULE["demo_min_net_rescues"]
        and len(families) >= RULE["demo_min_graph_only_families"] and losses["graph-targeted"] <= losses["flat-targeted"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("manifest", "baseline", "traces", "store", "output"):
        parser.add_argument(f"--{item}", required=True, type=Path)
    parser.add_argument("--site", choices=(*SITES, *DIAGNOSTIC_SITES), default="prefill_end")
    args = parser.parse_args()
    try:
        lock = recap_lock(args.manifest, args.baseline, args.traces, args.site, store=args.store)
        save_json(args.output, {**lock, "locked_at": datetime.now(timezone.utc).isoformat()})
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({key: lock[key] for key in ("graph_targeted", "flat_targeted", "holdout_ready", "holdout_blockers")}))


if __name__ == "__main__":
    main()
