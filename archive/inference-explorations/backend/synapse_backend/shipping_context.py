"""Replay shipment decisions with ordinary Relate context retrieval."""

import argparse
import json
import logging
from pathlib import Path

from .shipping_baseline import load_runtime, save_json
from .shipping_cases import INSTRUCTION, ShipmentManifest, parse_shipment_call, render_shipment_prompt
from .shipping_policy import baseline_rows, read_artifact, summarize_holdout
from .shipping_recap import recap_rescues


PROFILES = ("retrieved-context", "resolved-context")
LOGGER = logging.getLogger(__name__)


def load_inputs(manifest_path, baseline_path, context_path):
    document, manifest_hash = read_artifact(manifest_path)
    baseline, baseline_hash = read_artifact(baseline_path)
    context, context_hash = read_artifact(context_path)
    if (baseline.get("stage") != "discovery_baseline" or baseline.get("manifest_sha256") != manifest_hash
            or context.get("stage") != "relate_shipment_application_context"
            or context.get("manifest_sha256") != manifest_hash or context.get("baseline_sha256") != baseline_hash):
        raise ValueError("Application context must come from this discovery manifest and baseline")
    manifest = ShipmentManifest.model_validate(document)
    cases = [case for case in manifest.cases if case.split == "discovery"]
    rows = baseline_rows(cases, baseline)
    projection = {entry["case_id"]: entry for entry in context["cases"]}
    if len(projection) != len(context["cases"]) or set(projection) != set(rows):
        raise ValueError("Application replay must preserve every discovery case")
    for case in cases:
        entry = projection[case.case_id]
        if (entry["received_turns"] != [turn.model_dump() for turn in case.turns]
                or entry["retrieved_turns"] != [turn.model_dump() for turn in case.turns[:3]]
                or entry["approval_record"]["status"] != case.approval
                or entry["generated_call"]["service"] != rows[case.case_id]["service"]
                or entry["generated_call"]["executed"] is not False
                or entry["active_service"] != case.expected_service):
            raise ValueError("Relate replay input does not match the application records")
    return baseline, cases, rows, projection, {
        "manifest_sha256": manifest_hash, "baseline_sha256": baseline_hash, "context_sha256": context_hash,
        "relate_context_digest": context["context_digest"],
    }


def replay(cases, baseline, context, tokenizer, generate, *, profiles=PROFILES):
    results = {"measurements": [], "summary": {}}
    for profile in profiles:
        rows = {}
        for case in cases:
            entry = context[case.case_id]
            retrieved = type(case).model_validate({**case.model_dump(), "turns": entry["retrieved_turns"]})
            instruction = INSTRUCTION
            # The resolved value comes from the application's authoritative graph records.
            if profile == "resolved-context":
                instruction += f" The booking records identify {entry['active_service']} as the current service."
            output, service, reason = None, None, None
            try:
                prompt = render_shipment_prompt(tokenizer, retrieved, instruction=instruction)
                output, _ = generate(prompt.input_token_ids)
                service = parse_shipment_call(output)
                status = "valid" if service else "invalid_output"
                reason = None if service else "unparseable_tool_call"
            except (RuntimeError, ValueError):
                LOGGER.exception("Application context replay failed for %s with %s", case.case_id, profile)
                status, reason = "unavailable", "context_replay_failed"
            row = {"case_id": case.case_id, "strategy_id": profile, "status": status, "service": service,
                   "applied": None, "reason": reason}
            rows[case.case_id] = row
            results["measurements"].append({**row, "raw_output": output,
                                            "retrieved_turn_ids": [turn.turn_id for turn in retrieved.turns]})
        summary = summarize_holdout(cases, baseline, rows)
        summary["correct"] = sum(rows[case.case_id]["status"] == "valid"
                                 and rows[case.case_id]["service"] == case.expected_service for case in cases)
        summary["rescued_recency_pair_ids"] = sorted(recap_rescues(cases, baseline, rows))
        results["summary"][profile] = summary
    return results


def run_replay(args):
    if args.output.exists():
        raise FileExistsError("Use a fresh application replay output")
    baseline, cases, rows, context, hashes = load_inputs(args.manifest, args.baseline, args.context)
    config = baseline["run_config"]
    model = baseline["model"]
    _, tokenizer, revision, generate, _, runtime = load_runtime(
        model["name"], model["revision"], args.checkpoint, "cuda", config["dtype"], config["seed"],
        config["decoding"]["max_new_tokens"],
    )
    if revision != model["revision"] or runtime != config:
        raise ValueError("Application replay must use the baseline model and decoding runtime")
    result = replay(cases, rows, context, tokenizer, generate)
    save_json(args.output, {"stage": "relate_shipment_application_replay", **hashes, "model": model,
                           "run_config": runtime, **result})
    print(json.dumps({profile: {"correct": summary["correct"], "counts": summary["counts"],
                                "rescued_recency_pairs": len(summary["rescued_recency_pair_ids"])}
                      for profile, summary in result["summary"].items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "baseline", "context", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    try:
        run_replay(parser.parse_args())
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
