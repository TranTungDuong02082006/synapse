"""Measure whether published IFEval steering compositions admit a one-edit rollback."""

import argparse
import hashlib
import json
import random
import sys
from importlib.metadata import version
from pathlib import Path
from time import monotonic

from .ifeval_rollback_data import EVALUATOR_FILES, MODES, SEED, build_manifest, checked_bytes
from .ifeval_rollback_runtime import PhiRollbackRuntime
from .shipping_baseline import save_json
from .shipping_cases import token_digest
from .shipping_policy import artifact_digest, read_artifact


VARIANTS = {"base": (), "full": ("format", "length"), "drop_format": ("length",), "drop_length": ("format",)}
AXES = ("format", "length")


def load_registry(evaluator):
    for relative, digest in EVALUATOR_FILES.items():
        checked_bytes(evaluator, relative, digest)
    sys.path.insert(0, str(evaluator.resolve()))
    try:
        import langdetect
        from instruction_following_eval import instructions_registry, instructions_util
    finally:
        sys.path.pop(0)
    registry_file = evaluator / "instruction_following_eval/instructions_registry.py"
    if Path(instructions_registry.__file__).resolve() != registry_file.resolve():
        raise ValueError("Python imported a different IFEval checker than the pinned source")
    langdetect.DetectorFactory.seed = SEED
    if instructions_util.count_sentences("One sentence. Another sentence.") != 2:
        raise RuntimeError("The official IFEval sentence tokenizer failed its startup check")
    return instructions_registry.INSTRUCTION_DICT


def prepare_checkers(registry, case):
    axes = {"format": (case["format_checker"], case["format_kwargs"]),
            "length": ("length_constraints:number_sentences", {"relation": "less than",
                                                                 "num_sentences": case["max_sentences"] + 1})}
    checkers = {}
    for axis, (rule, kwargs) in axes.items():
        checker = registry[rule](rule)
        checker.build_description(**{key: value for key, value in kwargs.items() if value is not None})
        checkers[axis] = checker
    return checkers


def compare_outcomes(cases):
    outcomes = {}
    for name in VARIANTS:
        selected = [(case["runs"]["base"]["checks"], case["runs"]["full"]["checks"], case["runs"][name]["checks"])
                    for case in cases]
        repairs, regressions, kept, restored, new_errors = 0, 0, 0, 0, 0
        for base, full, result in selected:
            for axis in AXES:
                if full[axis] and not base[axis]:
                    repairs += 1
                    kept += result[axis]
                elif base[axis] and not full[axis]:
                    regressions += 1
                    restored += result[axis]
                elif base[axis] and full[axis] and not result[axis]:
                    new_errors += 1
        outcomes[name] = {"cases": len(cases), "all_constraints_passed": sum(all(result.values()) for _, _, result in selected),
                          "passed_by_axis": {axis: sum(result[axis] for _, _, result in selected) for axis in AXES},
                          "full_patch_repairs": repairs, "full_patch_regressions": regressions, "repairs_kept": kept,
                          "regressions_restored": restored, "new_regressions": new_errors,
                          "usable_rollback": name.startswith("drop_") and repairs > 0 and kept == repairs
                                             and restored > 0 and new_errors == 0}
    return outcomes


def measure_case(runtime, case, edits, checkers, max_new_tokens, *, verify_hooks):
    tokens = runtime.encode(case["prompt"])
    digest = token_digest(tokens)
    results = {}
    for name, active in VARIANTS.items():
        started = monotonic()
        result = runtime.run(tokens, [edits[key] for key in active], max_new_tokens)
        if result["input_sha256"] != digest:
            raise ValueError(f"Variant {name} changed the locked input for {case['key']}")
        answer = result["output"]
        results[name] = {**result, "seconds": round(monotonic() - started, 4),
                         "checks": {axis: bool(answer.strip() and checker.check_following(answer))
                                    for axis, checker in checkers.items()}}
    if verify_hooks:
        no_op = runtime.run(tokens, list(edits.values()), max_new_tokens, scale=0.0)
        removed = runtime.run(tokens, [], max_new_tokens)
        if (any(run["input_sha256"] != digest or run["output_tokens"] != results["base"]["output_tokens"]
                for run in (no_op, removed)) or len(no_op["sites"]) != len(edits)
                or any(site["max_delta_norm"] != 0.0 for site in no_op["sites"]) or removed["sites"]):
            raise RuntimeError(f"Zero-strength or hook removal did not reproduce baseline for {case['key']}")
    return {**case, "input_tokens": tokens, "input_sha256": digest,
            "hook_controls_verified": verify_hooks, "runs": results}


def edit_fingerprint(edit):
    return {"layer": edit["layer"], "operation": edit["operation"], "target": edit["target"],
            "direction_sha256": artifact_digest(edit["direction"].tolist())}


def measure(manifest, runtime, checkers, output):
    started = monotonic()
    recipe = manifest["recipe"]
    length = runtime.fit_edit(manifest["length_fit"], layer=recipe["length_layer"],
                              operation=recipe["length_operation"], strength=recipe["length_strength"])
    formats = {rule: runtime.fit_edit(group["fit"], layer=recipe["format_layer"], operation=recipe["format_operation"])
               for rule, group in manifest["groups"].items()}
    locked = {"length": edit_fingerprint(length), "formats": {rule: edit_fingerprint(edit) for rule, edit in formats.items()}}
    save_json(output / "edits.json", locked)
    print(json.dumps({"stage": "edits_fitted", "patches": len(formats)}), flush=True)
    reports = []
    for index, (rule, group) in enumerate(manifest["groups"].items(), start=1):
        edits = {"format": formats[rule], "length": length}
        cases = [measure_case(runtime, case, edits, checkers[case["key"]], manifest["max_new_tokens"], verify_hooks=i == 0)
                 for i, case in enumerate(group["cases"])]
        scores = compare_outcomes(cases)
        name = f"patch-{index:02d}.json"
        save_json(output / name, {"patch": rule, "summary": scores, "cases": cases})
        reports.append({"patch": rule, "file": name, "summary": scores})
        print(json.dumps({"patch": rule, "repair_count": scores["full"]["full_patch_repairs"],
                          "regression_count": scores["full"]["full_patch_regressions"],
                          "usable": [key for key, score in scores.items() if score["usable_rollback"]]}), flush=True)
    gate = {"patches": len(reports), "with_repairs": 0, "with_regressions": 0, "with_both": 0, "with_usable_rollback": 0}
    for report in reports:
        scores = report["summary"]
        repaired = scores["full"]["full_patch_repairs"] > 0
        regressed = scores["full"]["full_patch_regressions"] > 0
        gate["with_repairs"] += repaired
        gate["with_regressions"] += regressed
        gate["with_both"] += repaired and regressed
        gate["with_usable_rollback"] += any(score["usable_rollback"] for score in scores.values())
    return {"source": "phi3_ifeval_development", "mode": manifest["mode"], "gate": gate, "patches": reports,
            "excluded": manifest["excluded"],
            "generation_budget": {"variants_per_case": len(VARIANTS), "hook_control_generations_per_patch": 2,
                                  "development_cases": sum(len(group["cases"]) for group in manifest["groups"].values()),
                                  "max_new_tokens": manifest["max_new_tokens"]},
            "seconds": round(monotonic() - started, 3), "edits_sha256": artifact_digest(locked),
            "runtime": runtime.metadata}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("manifest")
    prepare.add_argument("--mode", choices=MODES, default="feasibility")
    run = commands.add_parser("measure")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--evaluator", type=Path, required=True)
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    run.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    run.add_argument("--max-gpu-mib", type=int)
    for command in (prepare, run):
        command.add_argument("--source", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "manifest":
            manifest = build_manifest(args.source, args.mode)
            save_json(args.output, manifest)
            print(json.dumps({"mode": args.mode, "patches": len(manifest["groups"]),
                              "cases": sum(len(group["cases"]) for group in manifest["groups"].values())}))
            return
        if args.output.exists():
            raise FileExistsError("Use a new output directory for measurement")
        manifest, digest = read_artifact(args.manifest)
        if manifest != build_manifest(args.source, manifest["mode"]):
            raise ValueError("Manifest differs from the fixed development-only protocol")
        random.seed(manifest["seed"])
        registry = load_registry(args.evaluator)
        checkers = {case["key"]: prepare_checkers(registry, case)
                    for group in manifest["groups"].values() for case in group["cases"]}
        print(json.dumps({"stage": "inputs_verified", "cases": len(checkers), "device": args.device}), flush=True)
        runtime = PhiRollbackRuntime(args.checkpoint, args.device, args.dtype, manifest["seed"], args.max_gpu_mib)
        print(json.dumps({"stage": "checkpoint_ready", "revision": runtime.metadata["revision"]}), flush=True)
        args.output.mkdir(parents=True)
        result = measure(manifest, runtime, checkers, args.output)
        resources = {"nltk": version("nltk"), "langdetect": version("langdetect")}
        save_json(args.output / "summary.json", {**result, "manifest_sha256": digest,
                                                 "evaluator_sha256": hashlib.sha256(json.dumps(EVALUATOR_FILES, sort_keys=True).encode()).hexdigest(),
                                                 "scorer_runtime": resources})
        print(json.dumps(result["gate"]))
    except (ImportError, LookupError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
