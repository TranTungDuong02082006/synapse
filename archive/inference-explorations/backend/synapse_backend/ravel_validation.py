"""Build and run the validation-only RAVEL partial-rollback experiment."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

from .ravel_data import ATTRIBUTES, SAMPLE_SIZE, build_manifest, matches_answer
from .ravel_runtime import GemmaRavelRuntime
from .shipping_baseline import save_json


PAIRS_PER_BATCH = 4


def measure(runtime, pairs, target, components, *, removals=None):
    variants = {"full": components}
    layers = {item["layer"] for item in components}
    if removals is not None and not set(removals) <= layers:
        raise ValueError("A locked removal does not belong to the patch")
    for item in components:
        if removals is None or item["layer"] in removals:
            variants[f"drop-layer-{item['layer']}"] = [other for other in components if other != item]

    records = []
    no_op_verified = False
    for start in range(0, len(pairs), PAIRS_PER_BATCH):
        examples, sources = [], []
        for pair in pairs[start:start + PAIRS_PER_BATCH]:
            source = runtime.activations(pair["donor"])
            examples.extend((pair, query) for query in pair["queries"])
            sources.extend([source] * len(pair["queries"]))
        prompts = [query for _, query in examples]
        base_batch = runtime.run_batch(prompts)
        patched_batches = {key: runtime.run_batch(prompts, enabled, sources) for key, enabled in variants.items()}
        if not no_op_verified:
            self_swap = runtime.run_batch(prompts, components, self_swap=True)
            for base, control in zip(base_batch, self_swap, strict=True):
                if ({**control, "sites": []} != base or len(control["sites"]) != len(components)
                        or any(site["delta_norm"] for site in control["sites"])):
                    raise RuntimeError("Self-swap did not reproduce the baseline")
            if runtime.run_batch(prompts) != base_batch:
                raise RuntimeError("Hook removal did not reproduce the baseline")
            no_op_verified = True
        for index, (pair, query) in enumerate(examples):
            base_labels = query["base_labels"]
            metric = "cause" if query["attribute"] == target else "isolation"
            expected = query["donor_labels"] if metric == "cause" else base_labels
            baseline = base_batch[index]
            patched = {key: batch[index] for key, batch in patched_batches.items()}
            if any(result["input_sha256"] != baseline["input_sha256"] for result in patched.values()):
                raise RuntimeError("A rollback variant changed the base prompt tokens")
            baseline_known = matches_answer(baseline["output"], base_labels)
            results = {"base": baseline, **patched}
            for result in results.values():
                result["correct"] = matches_answer(result["output"], expected)
            records.append({"pair_id": pair["pair_id"], "base_entity": pair["base_entity"],
                            "donor_entity": pair["donor_entity"], "attribute": query["attribute"],
                            "metric": metric, "baseline_known": baseline_known, "runs": results})
    return {"target": target, "components": components, "self_swap_verified": no_op_verified,
            "summary": summarize(records, ("base", *variants)), "cases": records}


def accuracy(rows, strategy):
    return {"correct": sum(row["runs"][strategy]["correct"] for row in rows), "total": len(rows)}


def summarize(records, variants):
    result = {}
    cause = [row for row in records if row["metric"] == "cause"]
    isolation = [row for row in records if row["metric"] == "isolation"]
    known_cause = [row for row in cause if row["baseline_known"]]
    known_isolation = [row for row in isolation if row["baseline_known"]]
    full_repairs = [row for row in known_cause if not row["runs"]["base"]["correct"] and row["runs"]["full"]["correct"]]
    full_regressions = [row for row in known_isolation if not row["runs"]["full"]["correct"]]
    for name in variants:
        retained = accuracy(full_repairs, name)["correct"]
        restored = accuracy(full_regressions, name)["correct"]
        new_errors = sum(row["runs"]["full"]["correct"] and not row["runs"][name]["correct"] for row in known_isolation)
        result[name] = {
            "cause": accuracy(cause, name), "isolation": accuracy(isolation, name),
            "cause_base_known": accuracy(known_cause, name), "isolation_base_known": accuracy(known_isolation, name),
            "repairs_retained": retained, "full_repairs": len(full_repairs),
            "regressions_restored": restored, "full_regressions": len(full_regressions),
            "new_collateral_vs_full": new_errors,
            "usable_rollback": (name.startswith("drop-") and bool(full_repairs)
                                and retained == len(full_repairs) and restored > 0 and new_errors == 0),
        }
    return result


def run_validation(manifest, runtime, output):
    start = monotonic()
    patches = {target: runtime.select_features(manifest["examples"]["train"][target]) for target in ATTRIBUTES}
    for target, components in patches.items():
        if len(components) != 3 or len({item["layer"] for item in components}) != 3:
            raise ValueError(f"{target} requires three distinct editable layers")
    # All component IDs are known and published before evaluating any validation outcome.
    save_json(output / "patches.json", {"mode": manifest["mode"], "pairs_per_batch": PAIRS_PER_BATCH,
                                        "metadata": runtime.metadata, "patches": patches})
    reports = {}
    for target, components in patches.items():
        began = monotonic()
        report = measure(runtime, manifest["examples"]["val"][target], target, components)
        report["seconds"] = round(monotonic() - began, 3)
        save_json(output / f"{target.lower()}.json", report)
        reports[target] = report["summary"]
        print(json.dumps({"target": target, "seconds": report["seconds"], "full": report["summary"]["full"],
                          "usable_rollback": [name for name, score in report["summary"].items()
                                              if score["usable_rollback"]]}), flush=True)

    gate = {
        "bundle_count": len(reports),
        "with_repairs": sum(item["full"]["full_repairs"] > 0 for item in reports.values()),
        "with_regressions": sum(item["full"]["full_regressions"] > 0 for item in reports.values()),
        "with_both": sum(item["full"]["full_repairs"] > 0 and item["full"]["full_regressions"] > 0
                         for item in reports.values()),
        "with_usable_rollback": sum(any(row["usable_rollback"] for row in item.values()) for item in reports.values()),
    }
    return {"mode": manifest["mode"], "gate": gate, "summaries": reports, "seconds": round(monotonic() - start, 3),
            "peak_pytorch_gpu_reserved_mib": runtime.peak_memory_mib()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("manifest")
    preparation.add_argument("--mode", choices=SAMPLE_SIZE, default="validation")
    measurement = commands.add_parser("measure")
    measurement.add_argument("--manifest", type=Path, required=True)
    measurement.add_argument("--checkpoint", type=Path, required=True)
    measurement.add_argument("--max-gpu-mib", type=int, help="Cap PyTorch's CUDA allocator and reserve 8192 MiB for others")
    for command in (preparation, measurement):
        command.add_argument("--archive", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "manifest":
            save_json(args.output, build_manifest(args.archive, args.mode))
            return
        if args.output.exists():
            raise FileExistsError("Use a new output directory for each measurement")
        manifest_bytes = args.manifest.read_bytes()
        manifest = json.loads(manifest_bytes)
        if manifest != build_manifest(args.archive, manifest["mode"]):
            raise ValueError("Manifest differs from the fixed RAVEL sampling protocol")
        runtime = GemmaRavelRuntime(args.checkpoint, manifest["seed"], args.max_gpu_mib)
        args.output.mkdir(parents=True)
        report = run_validation(manifest, runtime, args.output)
        save_json(args.output / "summary.json", {"manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                                                 **report})
        print(json.dumps(report["gate"]))
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
