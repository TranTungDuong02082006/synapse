"""Select and verify a partial inference rollback locally with a CPU fixture."""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from graph import rollback
from graph.relate import query

from . import rollback_fixture as fixture
from .shipping_baseline import save_json
from .shipping_policy import artifact_digest, read_artifact


def record(case, enabled):
    output, activations = fixture.forward(case, enabled)
    return {**output, "input_sha256": artifact_digest({"context": case.context, "inputs": case.inputs})}, activations


def is_correct(case, output):
    return output["service"] == case.expected


def baseline_and_patch(cases):
    return {case.case_id: (record(case, ())[0], record(case, fixture.EDIT_IDS)[0]) for case in cases}


def cohort(case, baseline, full):
    before, after = is_correct(case, baseline), is_correct(case, full)
    if before == after:
        return "unchanged"
    return "repair" if after else "regression"


def discovery_evidence():
    cases = [case for case in fixture.CASES if case.split == "discovery"]
    observed = baseline_and_patch(cases)
    evidence = {"edits": list(fixture.EDITS), "cases": [], "sites": [], "relays": [], "flows": []}
    relays = sorted({target for _, target, _ in fixture.FLOWS if target != "decision"})
    for case in cases:
        baseline, full = observed[case.case_id]
        label = cohort(case, baseline, full)
        _, activation = record(case, ())
        evidence["cases"].append({
            "case_id": case.case_id, "family": case.family, "cohort": label,
            "expected": case.expected, "correct_sign": 1 if case.expected == "Express" else -1,
            "context": case.context, "before": baseline["service"], "after": full["service"],
            "before_call": baseline["proposed_call"], "after_call": full["proposed_call"],
            "decision": f"{case.case_id}/decision", "baseline_margin": baseline["margin"],
            "input_sha256": baseline["input_sha256"],
        })
        for edit in fixture.EDITS:
            edit_id = edit["edit_id"]
            evidence["sites"].append({"case_id": case.case_id, "edit_id": edit_id, "key": f"{case.case_id}/{edit_id}",
                                      "delta_activation": activation[edit_id] * (edit["factor"] - 1)})
        evidence["relays"].extend({"node_id": relay, "key": f"{case.case_id}/{relay}"} for relay in relays)
        evidence["flows"].extend({"source": f"{case.case_id}/{source}", "target": f"{case.case_id}/{target}",
                                  "weight": weight} for source, target, weight in fixture.FLOWS)
    return evidence


def rank_flat(evidence):
    cases = {case["case_id"]: case for case in evidence["cases"]}
    direct = {(edge["source"], edge["target"]): edge["weight"] for edge in evidence["flows"]}
    collected = {name: defaultdict(list) for name in ("activation_margin", "direct_attribution")}
    for site in evidence["sites"]:
        case = cases[site["case_id"]]
        label = case["cohort"]
        if label == "unchanged":
            continue
        key = site["edit_id"], label, case["family"]
        delta = site["delta_activation"]
        weight = direct.get((site["key"], case["decision"]), 0.0)
        collected["activation_margin"][key].append(abs(delta) / max(abs(case["baseline_margin"]), 1e-6))
        collected["direct_attribution"][key].append(delta * weight * case["correct_sign"])
    results = {}
    for name, groups in collected.items():
        totals = defaultdict(list)
        for (edit_id, label, _), scores in groups.items():
            totals[edit_id, label].append(mean(scores))
        ranks = []
        for edit in evidence["edits"]:
            edit_id = edit["edit_id"]
            restore = mean(totals[edit_id, "regression"])
            retain = mean(totals[edit_id, "repair"])
            if name == "direct_attribution":
                restore *= -1
            ranks.append({"edit_id": edit_id, "rollback_score": restore - retain})
        results[name] = sorted(ranks, key=lambda row: (-row["rollback_score"], row["edit_id"]))
    return results


def make_selection(store, evidence):
    trace = query(store, rollback.APPLICATION_TRACE)
    if len(trace) != len(evidence["cases"]):
        raise ValueError("Missing application trace for a discovery case")
    candidates = sorted(edit["edit_id"] for edit in evidence["edits"])
    graph_ranking = rollback.rank(store)
    if sorted(row["edit_id"] for row in graph_ranking) != candidates:
        raise ValueError("Relate did not rank every patch intervention")
    rankings = {"relate_paths": graph_ranking, **rank_flat(evidence),
                "application_trace": [{"edit_id": edit_id, "rollback_score": 0.0} for edit_id in candidates]}
    best = {method: ranking[0]["edit_id"] for method, ranking in rankings.items()}
    fields = ("case_id", "family", "context", "expected", "before", "after", "before_call", "after_call")
    return {"version": 1, "source": "synthetic_cpu_network", "selection_split": "discovery", "trial_budget": 1,
            "evidence_sha256": artifact_digest(evidence), "patch": evidence["edits"], "selected": best,
            "rankings": rankings, "witnesses": rollback.explain(store, best["relate_paths"]),
            "application_evidence": [dict(zip(fields, row, strict=True)) for row in trace],
            "application_trace_tie_break": "All edits tie without component evidence. Choose the first edit ID."}


def select(folder):
    store, lock = folder / "discovery.rl", folder / "selection.json"
    if store.exists() or lock.exists():
        raise FileExistsError("Use a fresh output directory for selection")
    evidence = discovery_evidence()
    if not {"repair", "regression"} <= {case["cohort"] for case in evidence["cases"]}:
        raise ValueError("Discovery needs both a repair and a regression from the full patch")
    folder.mkdir(parents=True, exist_ok=True)
    rollback.build_store(store, artifact_digest(evidence), **evidence)
    selection = make_selection(store, evidence)
    save_json(lock, selection)
    return selection


def measure_rollback(cases, observed, edit_id):
    enabled = tuple(item for item in fixture.EDIT_IDS if item != edit_id)
    kept, restored, regressions = [], [], []
    repaired_count = regressed_count = 0
    results = []
    for case in cases:
        baseline, full = observed[case.case_id]
        partial, _ = record(case, enabled)
        if not baseline["input_sha256"] == full["input_sha256"] == partial["input_sha256"]:
            raise RuntimeError(f"Rollback changed the input for {case.case_id}")
        label = cohort(case, baseline, full)
        correct = is_correct(case, partial)
        if label == "repair":
            repaired_count += 1
            if correct:
                kept.append(case.case_id)
        if label == "regression":
            regressed_count += 1
            if correct:
                restored.append(case.case_id)
        if is_correct(case, baseline) and not correct:
            regressions.append(case.case_id)
        results.append({"case_id": case.case_id, "family": case.family, "expected": case.expected, "cohort": label,
                        "context": case.context, "base": baseline, "full_patch": full, "partial_rollback": partial})
    return {"removed_edit": edit_id, "enabled_edits": enabled, "repairs_kept": len(kept),
            "full_patch_repairs": repaired_count, "regressions_restored": len(restored),
            "full_patch_regressions": regressed_count, "remaining_or_new_regressions": len(regressions),
            "restored_case_ids": restored, "retained_case_ids": kept, "regression_case_ids": regressions,
            "cases": results}


def evaluate(folder):
    store, lock, output = (folder / name for name in ("discovery.rl", "selection.json", "evaluation.json"))
    if output.exists():
        raise FileExistsError("Evaluation already exists in this output directory")
    selection, lock_hash = read_artifact(lock)
    evidence = discovery_evidence()
    rollback.verify_store(store, artifact_digest(evidence))
    if selection != make_selection(store, evidence):
        raise ValueError("Selection does not match the current discovery evidence and Relate ranking")

    discovery = [case for case in fixture.CASES if case.split == "discovery"]
    holdout = [case for case in fixture.CASES if case.split == "holdout"]
    if not holdout or {case.family for case in discovery} & {case.family for case in holdout}:
        raise ValueError("Evaluation requires a holdout with disjoint families")
    observed = baseline_and_patch(discovery)
    oracle = {edit_id: measure_rollback(discovery, observed, edit_id) for edit_id in fixture.EDIT_IDS}
    observed = baseline_and_patch(holdout)
    strategies = selection["selected"]
    variants = {edit_id: measure_rollback(holdout, observed, edit_id) for edit_id in sorted(set(strategies.values()))}
    report = {"source": selection["source"], "evaluation_split": "holdout", "trial_budget_per_strategy": 1,
              "selection_sha256": lock_hash, "holdout_manifest_sha256": artifact_digest([asdict(case) for case in holdout]),
              "strategies": strategies, "discovery_oracle": oracle, "holdout_variants": variants}
    save_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("select", "evaluate"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "select":
            summary = {"selected": select(args.output_dir)["selected"]}
        else:
            report = evaluate(args.output_dir)
            fields = ("removed_edit", "repairs_kept", "full_patch_repairs", "regressions_restored",
                      "full_patch_regressions", "remaining_or_new_regressions")
            summary = {method: {key: report["holdout_variants"][edit_id][key] for key in fields}
                       for method, edit_id in report["strategies"].items()}
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
