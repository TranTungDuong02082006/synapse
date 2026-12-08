"""Generate a shipment manifest and screen its discovery split offline."""

import argparse
import hashlib
import json
import logging
import math
import os
import tempfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from .pilot import resolve_model_checkpoint
from .shipping_cases import (
    ShipmentManifest,
    conflict_pairs,
    parse_shipment_call,
    recap_manifest,
    render_shipment_prompt,
    shipment_manifest,
    shipment_probe,
    token_digest,
    verify_prompt_twins,
)


LOGGER = logging.getLogger(__name__)
DEFAULT_MODEL = "google/gemma-3-4b-it"
DEFAULT_MODEL_REVISION = "093f9f388b31de276ce2de164bdc2081324b9767"
OUTCOMES = ("correct", "wrong_service", "invalid_output", "unavailable")


def measure_case(case, tokenizer, generate, score, *, prompt=None):
    row = {
        "case_id": case.case_id, "strategy_id": "baseline", "status": "unavailable", "service": None,
        "applied": None, "log_id": f"{case.case_id}--baseline", "reason": None, "logits": None,
    }
    log = {
        "log_id": row["log_id"], "case_id": case.case_id, "strategy_id": "baseline",
        "raw_output": None, "output_token_ids": None, "input_token_ids": None, "input_token_sha256": None,
        "resolved_site": None, "sources": [], "probe": None, "probe_error": None,
    }
    try:
        if prompt is None:
            prompt = render_shipment_prompt(tokenizer, case)
    except (RuntimeError, ValueError):
        LOGGER.exception("Could not render shipment case %s", case.case_id)
        row["reason"] = "prompt_render_failed"
        return row, log
    log.update(input_token_ids=prompt.input_token_ids, input_token_sha256=token_digest(prompt.input_token_ids),
               sources=prompt.sources, sites={"status_token": prompt.status_position,
                                              "prefill_end": len(prompt.input_token_ids) - 1})

    try:
        output, output_ids = generate(prompt.input_token_ids)
    except (RuntimeError, ValueError):
        LOGGER.exception("Could not generate shipment case %s", case.case_id)
        row["reason"] = "generation_failed"
        return row, log
    log.update(raw_output=output, output_token_ids=output_ids)
    service = parse_shipment_call(output)
    row.update(status="valid" if service else "invalid_output", service=service,
               reason=None if service else "unparseable_tool_call")

    try:
        probe = shipment_probe(tokenizer, prompt)
        log["probe"] = probe
        logits = score(probe["prefix_token_ids"], probe["target_token_ids"])
        if set(logits) != {"Ground", "Express"} or not all(math.isfinite(value) for value in logits.values()):
            raise ValueError("Shipment probe must return two finite logits")
        row["logits"] = logits
    except (RuntimeError, ValueError):
        LOGGER.exception("Could not score shipment probe %s", case.case_id)
        log["probe_error"] = "probe_unavailable"
    return row, log


def pair_outcome(approved, rejected, rows):
    approved_row, rejected_row = (rows[case.case_id] for case in (approved, rejected))
    if any(row["status"] != "valid" for row in (approved_row, rejected_row)):
        return "incomplete"
    results = (approved_row["service"] == approved.expected_service,
               rejected_row["service"] == rejected.expected_service)
    return {(True, True): "both_correct", (False, True): "sticky_old",
            (True, False): "recency", (False, False): "both_wrong"}[results]


def summarize_pairs(cases, rows, *, baseline=None):
    buckets = {}
    for pair_id, approved, rejected in conflict_pairs(cases):
        direction = f"{approved.confirmed_service}->{approved.proposed_service}"
        bucket = buckets.setdefault(direction, {
            "pair_ids": {label: [] for label in ("both_correct", "sticky_old", "recency", "both_wrong", "incomplete")},
            "entered_both_correct": [] if baseline is not None else None,
            "left_both_correct": [] if baseline is not None else None,
        })
        outcome = pair_outcome(approved, rejected, rows)
        bucket["pair_ids"][outcome].append(pair_id)
        if baseline is not None:
            original = pair_outcome(approved, rejected, baseline)
            if original in ("sticky_old", "recency", "both_wrong") and outcome == "both_correct":
                bucket["entered_both_correct"].append(pair_id)
            if original == "both_correct" and outcome in ("sticky_old", "recency", "both_wrong"):
                bucket["left_both_correct"].append(pair_id)
    return {direction: {**bucket, "counts": {label: len(ids) for label, ids in bucket["pair_ids"].items()}}
            for direction, bucket in sorted(buckets.items())}


def run_split(manifest, tokenizer, generate, score, *, split):
    cases = [case for case in manifest.cases if case.split == split]
    prompts = {case.case_id: render_shipment_prompt(tokenizer, case) for case in cases}
    for _, approved, rejected in conflict_pairs(cases):
        verify_prompt_twins(prompts[approved.case_id], prompts[rejected.case_id])
    measurements, logs = [], []
    counts = Counter()
    strata = {"family": {}, "approval": {}, "direction": {}}
    for case in cases:
        row, log = measure_case(case, tokenizer, generate, score, prompt=prompts[case.case_id])
        measurements.append(row)
        logs.append(log)
        outcome = row["status"]
        if outcome == "valid":
            outcome = "correct" if row["service"] == case.expected_service else "wrong_service"
        counts[outcome] += 1
        direction = f"{case.confirmed_service}->{case.proposed_service}"
        for dimension, value in (("family", case.family_id), ("approval", case.approval), ("direction", direction)):
            strata[dimension].setdefault(value, dict.fromkeys(OUTCOMES, 0))[outcome] += 1
    rows = {row["case_id"]: row for row in measurements}
    pairs = []
    recency_pairs = []
    recency_families = set()
    recency_directions = set()
    for _, approved, rejected in conflict_pairs(cases):
        if any(rows[case.case_id]["logits"] is None for case in (approved, rejected)):
            continue
        outcome = pair_outcome(approved, rejected, rows)
        pair = {"approved_case_id": approved.case_id, "rejected_case_id": rejected.case_id}
        if outcome == "sticky_old":
            pairs.append(pair)
        elif outcome == "recency":
            recency_pairs.append(pair)
            recency_families.add(approved.family_id)
            recency_directions.add(f"{approved.confirmed_service}->{approved.proposed_service}")
    return {
        "stage": f"{split}_baseline",
        "counts": {key: counts[key] for key in OUTCOMES},
        "counts_by": strata,
        "eligible_trace_pairs": pairs,
        "recency_trace_pairs": recency_pairs,
        "recency_gate": {"ready": len(recency_pairs) >= 6 and len(recency_families) >= 3 and len(recency_directions) == 2,
                         "pair_count": len(recency_pairs), "family_count": len(recency_families),
                         "directions": sorted(recency_directions)},
        "pair_summary": summarize_pairs(cases, rows),
        "measurements": measurements,
        "logs": logs,
    }


def run_discovery(manifest, tokenizer, generate, score):
    return run_split(manifest, tokenizer, generate, score, split="discovery")


def save_json(path, data):
    """Publish a complete report without overwriting an earlier run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        staging = Path(folder) / path.name
        staging.write_text(content, encoding="utf-8")
        os.link(staging, path)


def load_runtime(model_name, revision, model_dir, device_name, dtype_name, seed, max_new_tokens):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        if dtype_name == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA device does not support bfloat16")
    if model_name == DEFAULT_MODEL and model_dir is None and revision is None:
        revision = DEFAULT_MODEL_REVISION
    checkpoint, revision = resolve_model_checkpoint(model_name, revision, model_dir)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    if not tokenizer.is_fast or not tokenizer.chat_template:
        raise ValueError("The checkpoint requires a fast tokenizer with a chat template")
    device = torch.device(device_name)
    torch.manual_seed(seed)
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    loader = AutoModelForImageTextToText if config.model_type == "gemma3" else AutoModelForCausalLM
    model = loader.from_pretrained(
        checkpoint, local_files_only=True, dtype=getattr(torch, dtype_name), attn_implementation="eager",
    ).to(device).eval()
    generation = model.generation_config
    eos = generation.eos_token_id
    terminators = set(eos if isinstance(eos, list) else (eos,))
    terminators.add(tokenizer.pad_token_id)

    @torch.inference_mode()
    def generate(tokens):
        ids = torch.tensor([tokens], device=device)
        generated = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
            do_sample=False, pad_token_id=tokenizer.pad_token_id,
        )[0, len(tokens):].tolist()
        stop = len(generated)
        while stop and generated[stop - 1] in terminators:
            stop -= 1
        return tokenizer.decode(generated[:stop], clean_up_tokenization_spaces=False), generated

    @torch.inference_mode()
    def score(tokens, targets):
        ids = torch.tensor([tokens], device=device)
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, -1]
        return {service: float(logits[token]) for service, token in targets.items()}

    run_config = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "dtype": dtype_name, "seed": seed,
        "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode("utf-8")).hexdigest(),
        "decoding": {**generation.to_diff_dict(), "do_sample": False, "max_new_tokens": max_new_tokens,
                     "pad_token_id": tokenizer.pad_token_id},
        "runtime": {"torch": version("torch"), "transformers": version("transformers"), "cuda": torch.version.cuda},
    }
    return model, tokenizer, revision, generate, score, run_config


def run_baseline(args):
    raw_manifest = args.manifest.read_bytes()
    manifest = ShipmentManifest.model_validate_json(raw_manifest)
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    _, tokenizer, revision, generate, score, run_config = load_runtime(
        args.model, args.model_revision, args.model_dir, args.device, args.dtype, manifest.seed, args.max_new_tokens,
    )
    report = run_discovery(manifest, tokenizer, generate, score)
    report.update(
        manifest_sha256=hashlib.sha256(raw_manifest).hexdigest(),
        model={"name": args.model, "revision": revision},
        tokenizer={"name": args.model, "revision": revision},
        run_config=run_config,
    )
    save_json(args.output, report)
    print(json.dumps({"counts": report["counts"], "eligible_trace_pairs": len(report["eligible_trace_pairs"]),
                      "recency_gate": report["recency_gate"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    manifest = commands.add_parser("manifest", help="Generate and lock the discovery/holdout cases")
    manifest.add_argument("--output", type=Path, required=True)
    manifest.add_argument("--seed", type=int, default=41)
    manifest.add_argument("--suite", choices=("sticky-old", "recap"), default="sticky-old")
    run = commands.add_parser("run", help="Generate and score only discovery cases")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--model", default=DEFAULT_MODEL)
    run.add_argument("--model-dir", type=Path)
    run.add_argument("--model-revision")
    run.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    run.add_argument("--max-new-tokens", type=int, default=48)
    args = parser.parse_args()
    try:
        if args.command == "manifest":
            builder = recap_manifest if args.suite == "recap" else shipment_manifest
            save_json(args.output, builder(args.seed).model_dump())
        else:
            if args.max_new_tokens < 1:
                parser.error("--max-new-tokens must be positive")
            run_baseline(args)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
