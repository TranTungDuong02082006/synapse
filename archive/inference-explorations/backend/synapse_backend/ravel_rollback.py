"""Lock Relate and inference selections on RAVEL validation, then replay on test."""

import argparse
import json
from collections import Counter
from math import isfinite
from pathlib import Path

from graph import ravel_rollback as graph

from .ravel_data import ATTRIBUTES, SEED, build_manifest, build_test_manifest, matches_answer
from .ravel_runtime import GemmaRavelRuntime
from .ravel_validation import measure, summarize
from .shipping_baseline import save_json
from .shipping_policy import artifact_digest, read_artifact


PROTOCOL = "ravel_partial_rollback_v1"
METHODS = ("relate_application", "activation_margin", "direct_attribution", "synapse_paths")


def removal(layer):
    return f"drop-layer-{layer}"


def patch_layers(components):
    layers = [row["layer"] for row in components]
    if len(layers) != 3 or any(type(layer) is not int or layer < 0 for layer in layers) or sorted(set(layers)) != layers:
        raise ValueError("A patch needs three distinct layers in model order")
    if any(type(row["feature"]) is not int or row["feature"] < 0 for row in components):
        raise ValueError("Invalid patch feature")
    return layers


def axis(row):
    if not row["baseline_known"]:
        return "unknown"
    runs = row["runs"]
    if row["metric"] == "cause":
        return "repair" if runs["full"]["correct"] and not runs["base"]["correct"] else "other"
    return "preserved" if runs["full"]["correct"] else "regression"


def comparison_tokens(correct, other):
    for index, (wanted, unwanted) in enumerate(zip(correct, other)):
        if wanted != unwanted:
            return correct[:index], wanted, unwanted
    return None


def validation_reports(archive, manifest_path, folder):
    manifest, manifest_hash = read_artifact(manifest_path)
    if manifest != build_manifest(archive, "validation"):
        raise ValueError("Selection requires the fixed RAVEL validation manifest")
    summary, summary_hash = read_artifact(folder / "summary.json")
    locked, patch_hash = read_artifact(folder / "patches.json")
    if summary["manifest_sha256"] != manifest_hash or summary["mode"] != "validation" or locked["mode"] != "validation":
        raise ValueError("Validation output belongs to a different manifest or mode")
    reports = {}
    hashes = {"manifest": manifest_hash, "summary.json": summary_hash, "patches.json": patch_hash}
    for target in ATTRIBUTES:
        filename = f"{target.lower()}.json"
        report, hashes[filename] = read_artifact(folder / filename)
        components, pairs = locked["patches"][target], manifest["examples"]["val"][target]
        layers = patch_layers(components)
        variants = ["base", "full", *map(removal, layers)]
        if report["target"] != target or report["components"] != components or report["self_swap_verified"] is not True:
            raise ValueError(f"Validation report does not match the locked patch for {target}")
        expected_rows = [(pair, query) for pair in pairs for query in pair["queries"]]
        checked = []
        for (pair, query), row in zip(expected_rows, report["cases"], strict=True):
            attribute = query["attribute"]
            metric = "cause" if attribute == target else "isolation"
            keys = ("pair_id", "base_entity", "donor_entity")
            runs = row["runs"]
            if (any(row[key] != pair[key] for key in keys) or row["attribute"] != attribute or row["metric"] != metric
                    or set(runs) != set(variants) or len({run["input_sha256"] for run in runs.values()}) != 1):
                raise ValueError(f"Validation data is incomplete for {pair['pair_id']}/{attribute}")
            expected = query["donor_labels"] if metric == "cause" else query["base_labels"]
            if (any(run["correct"] is not matches_answer(run["output"], expected) for run in runs.values())
                    or row["baseline_known"] is not matches_answer(runs["base"]["output"], query["base_labels"])):
                raise ValueError(f"Validation scoring differs from the source labels for {pair['pair_id']}/{attribute}")
            checked.append((pair, query, row))
        scores = summarize(report["cases"], variants)
        if scores != report["summary"] or scores != summary["summaries"][target]:
            raise ValueError(f"Invalid validation summary for {target}")
        reports[target] = (components, scores, checked)
    return locked["metadata"], hashes, reports


def add_probe(evidence, target, key, cohort, layers, trace):
    changes, direct, relays = trace["changes"], trace["direct"], trace["relays"]
    expected_relays = [(i, j) for i in range(len(layers)) for j in range(i + 1, len(layers))]
    if len(changes) != len(layers) or len(direct) != len(layers) or [tuple(edge[:2]) for edge in relays] != expected_relays:
        raise ValueError(f"Incomplete internal influence graph for {key}")
    if not all(map(isfinite, [trace["margin"], *changes, *direct, *(weight for _, _, weight in relays)])):
        raise ValueError(f"Non-finite internal influence for {key}")
    evidence["probes"].append({"key": key, "patch": target, "cohort": cohort,
                                "margin_scale": max(abs(trace["margin"]), 1.0)})
    site_keys = [f"{key}/layer-{layer}" for layer in layers]
    for layer, site, change, weight in zip(layers, site_keys, changes, direct, strict=True):
        evidence["sites"].append({"key": site, "case": key, "layer": layer, "delta": change})
        evidence["flows"].append({"source": site, "target": key, "weight": weight})
    evidence["flows"].extend({"source": site_keys[i], "target": site_keys[j], "weight": weight}
                             for i, j, weight in relays)


def build_evidence(runtime, metadata, hashes, reports):
    if model_fingerprint(runtime.metadata) != model_fingerprint(metadata):
        raise ValueError("The probe runtime differs from validation")
    evidence = {"protocol": PROTOCOL, "validation_sha256": hashes, "metadata": metadata, "patches": {},
                "behavior": [], "removals": [], "probes": [], "sites": [], "flows": []}
    for target, (components, scores, rows) in reports.items():
        layers = patch_layers(components)
        score = scores["full"]
        eligible = bool(score["full_repairs"] and score["full_regressions"])
        coverage, traced = Counter(), Counter()
        for pair, query, row in rows:
            key = f"{pair['pair_id']}/{query['attribute']}"
            runs = row["runs"]
            cohort = axis(row)
            coverage[cohort] += 1
            evidence["behavior"].append({"key": key, "patch": target, "cohort": cohort, "prompt": query["text"],
                                          "baseline": runs["base"]["output"], "full": runs["full"]["output"]})
            for layer in layers:
                run = runs[removal(layer)]
                evidence["removals"].append({"key": key, "layer": layer, "correct": run["correct"], "output": run["output"]})
            if not eligible or cohort not in {"repair", "regression"}:
                continue
            correct, other = ("full", "base") if cohort == "repair" else ("base", "full")
            contrast = comparison_tokens(runs[correct]["output_tokens"], runs[other]["output_tokens"])
            if contrast is None:
                continue
            trace = runtime.probe_rollback(query, pair["donor"], components, *contrast)
            if trace["input_sha256"] != runs["base"]["input_sha256"]:
                raise ValueError(f"Probe input tokens differ from validation for {key}")
            add_probe(evidence, target, key, cohort, layers, trace)
            prefix, correct_token, other_token = contrast
            evidence["probes"][-1].update(input_sha256=trace["input_sha256"], probe_prefix=prefix,
                                          correct_token=correct_token, other_token=other_token, margin=trace["margin"])
            traced[cohort] += 1
        evidence["patches"][target] = {"components": components, "coverage": dict(coverage), "traced": dict(traced),
                                       "has_usable_validation_rollback": any(item["usable_rollback"] for item in scores.values())}
    return evidence


def model_fingerprint(metadata):
    return {key: value for key, value in metadata.items() if key != "max_pytorch_gpu_mib"}


def make_selection(evidence, store):
    digest = artifact_digest(evidence)
    selected, excluded = {}, {}
    for target, patch in evidence["patches"].items():
        if not all(patch["coverage"].get(kind) for kind in ("repair", "regression")):
            excluded[target] = "no observed pair of repair and regression cohorts on validation"
            continue
        if not all(patch["traced"].get(kind) for kind in ("repair", "regression")):
            excluded[target] = "no two-token contrast in at least one validation cohort"
            continue
        rankings = graph.read_ranking(store, digest, target, patch_layers(patch["components"]))
        choices = {method: rankings[method][0]["layer"] for method in METHODS}
        selected[target] = {**patch, "rankings": rankings, "choices": choices,
                            "witnesses": graph.read_witnesses(store, target, choices["synapse_paths"])}
    return {"protocol": PROTOCOL, "selection_split": "validation", "validation_trials_per_patch": 3,
            "test_trials_per_strategy_per_patch": 1, "evidence_sha256": digest, "metadata": evidence["metadata"],
            "validation_sha256": evidence["validation_sha256"], "selected": selected, "excluded": excluded,
            "patch_coverage": evidence["patches"]}


def evaluate_selection(runtime, manifest, selection):
    if manifest["mode"] != "test" or set(manifest["examples"]) != {"test"}:
        raise ValueError("Locked methods must be evaluated on the original RAVEL test split")
    if model_fingerprint(runtime.metadata) != model_fingerprint(selection["metadata"]):
        raise ValueError("Test model or runtime differs from the locked validation runtime")
    if not selection["selected"]:
        raise ValueError("No patches qualified on validation")
    cohort = manifest["examples"]["test"]
    results = {}
    for target, patch in selection["selected"].items():
        choices = patch["choices"]
        if set(choices) != set(METHODS):
            raise ValueError(f"Missing locked strategy for {target}")
        tested_layers = sorted(set(choices.values()))
        report = measure(runtime, cohort[target], target, patch["components"], removals=tested_layers)
        results[target] = {"choices": choices, "measured_layers": tested_layers, "report": report}
    keys = ("repairs_retained", "full_repairs", "regressions_restored", "full_regressions", "new_collateral_vs_full")
    totals = {method: {key: sum(item["report"]["summary"][removal(item["choices"][method])][key]
                                for item in results.values()) for key in keys} for method in METHODS}
    return {"protocol": PROTOCOL, "source": "measured_ravel", "split": "test", "results": results, "totals": totals,
            "available_patches": len(cohort), "evaluated_patches": len(results), "excluded": selection["excluded"],
            "test_manifest_sha256": artifact_digest(manifest), "selection_sha256": artifact_digest(selection),
            "test_trials_per_strategy_per_patch": 1,
            "unique_removal_runs": sum(len(item["measured_layers"]) for item in results.values()),
            "comparison": compare_totals(totals)}


def compare_totals(totals):
    synapse = totals["synapse_paths"]
    comparisons = {}
    for method in ("relate_application", "direct_attribution", "activation_margin"):
        baseline = totals[method]
        kept = synapse["repairs_retained"] - baseline["repairs_retained"]
        restored = synapse["regressions_restored"] - baseline["regressions_restored"]
        collateral = synapse["new_collateral_vs_full"] - baseline["new_collateral_vs_full"]
        if not synapse["full_repairs"] or not synapse["full_regressions"]:
            outcome = "insufficient_test_cohorts"
        elif restored > 0 and kept >= 0 and collateral <= 0:
            outcome = "synapse_ahead"
        elif restored < 0 and kept <= 0 and collateral >= 0:
            outcome = "control_ahead"
        else:
            outcome = "tie_or_tradeoff"
        comparisons[method] = {"outcome": outcome, "repairs_kept_delta": kept, "regressions_restored_delta": restored,
                               "new_collateral_delta": collateral}
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    lock = commands.add_parser("select", help="Trace and lock methods on the completed validation run")
    lock.add_argument("--manifest", type=Path, required=True)
    lock.add_argument("--validation", type=Path, required=True)
    test = commands.add_parser("evaluate", help="Replay locked methods on the untouched RAVEL test split")
    for command in (lock, test):
        command.add_argument("--archive", type=Path, required=True)
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--max-gpu-mib", type=int)
    args = parser.parse_args()
    folder = args.output_dir
    store = folder / "validation.rl"
    try:
        if args.command == "select":
            metadata, hashes, reports = validation_reports(args.archive, args.manifest, args.validation)
            if not any(score["usable_rollback"] for _, scores, _ in reports.values() for score in scores.values()):
                raise ValueError("No usable rollback was measured on validation. The test split remains sealed.")
            runtime = GemmaRavelRuntime(args.checkpoint, SEED, args.max_gpu_mib)
            folder.mkdir(parents=True)
            evidence = build_evidence(runtime, metadata, hashes, reports)
            save_json(folder / "evidence.json", evidence)
            graph.build_store(store, artifact_digest(evidence), evidence)
            result = make_selection(evidence, store)
            save_json(folder / "selection.json", result)
        else:
            if (folder / "evaluation.json").exists():
                raise FileExistsError("This locked selection already has an evaluation")
            selection, _ = read_artifact(folder / "selection.json")
            evidence, _ = read_artifact(folder / "evidence.json")
            if (not selection["selected"] or selection != make_selection(evidence, store)):
                raise ValueError("Selection is empty or differs from the validation evidence")
            manifest = build_test_manifest(args.archive)
            runtime = GemmaRavelRuntime(args.checkpoint, manifest["seed"], args.max_gpu_mib)
            result = evaluate_selection(runtime, manifest, selection)
            save_json(folder / "evaluation.json", result)
        print(json.dumps({"selected_patches": len(result["selected"]), "excluded": result["excluded"]}
                         if args.command == "select" else result["totals"], ensure_ascii=False))
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
