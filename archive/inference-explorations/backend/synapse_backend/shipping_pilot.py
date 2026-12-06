"""Lock feature selection on CPU, then run the locked shipment pilot on CUDA."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .shipping_baseline import load_runtime, measure_case, run_split, save_json
from .shipping_cases import REPAIR_INSTRUCTION, ShipmentManifest, render_shipment_prompt
from .shipping_hook import GemmaFeatureHook, matched_features
from .shipping_policy import RULE, baseline_rows, build_pilot_lock, compare_rescues, read_artifact, summarize_holdout


def lock_study(args):
    payload = build_pilot_lock(args.manifest, args.baseline, args.traces, factor=args.factor,
                               random_seeds=args.random_seeds, logit_tolerance=args.logit_tolerance)
    payload["locked_at"] = datetime.now(timezone.utc).isoformat()
    save_json(args.output, payload)
    print(json.dumps({key: payload[key] for key in ("holdout_ready", "holdout_blockers")}))


def read_lock(manifest, baseline, traces, lock_path, *, require_ready=True):
    lock, digest = read_artifact(lock_path)
    if lock["stage"] == "recap_pilot_lock":
        from .shipping_recap import recap_lock

        fields = recap_lock(manifest, baseline, traces, lock["site"])
    else:
        fields = build_pilot_lock(manifest, baseline, traces, factor=lock["factor"], random_seeds=lock["random_seeds"],
                                  logit_tolerance=lock["logit_tolerance"])
    if not lock.get("locked_at") or {key: value for key, value in lock.items() if key != "locked_at"} != fields:
        raise ValueError("Lock differs from the selection replayed from discovery")
    if require_ready and not lock["holdout_ready"]:
        raise ValueError("Lock lacks required comparison evidence: " + ", ".join(lock["holdout_blockers"]))
    return lock, digest


def read_cohort_report(path, split, lock, lock_digest):
    report, report_digest = read_artifact(path)
    hashes = ("manifest_sha256", "baseline_sha256", "trace_sha256")
    prefix = "recap_pilot" if lock["stage"] == "recap_pilot_lock" else "shipment_pilot"
    if (report.get("stage") != f"{prefix}_{split}" or report.get("lock_sha256") != lock_digest
            or any(report.get(key) != lock[key] for key in hashes)):
        raise ValueError(f"{split} results do not match the locked study")
    if any(report["run_config"][key] != lock["baseline_run_config"][key]
           for key in ("chat_template_sha256", "decoding", "runtime", "dtype")):
        raise ValueError(f"{split} runtime differs from the locked configuration")
    return report, report_digest


def feature_run(case, tokenizer, generate, score, hook, prompt, candidate, factor, *,
                baseline_log, strategy_id):
    if prompt.input_token_ids != baseline_log["input_token_ids"]:
        raise ValueError("Feature run differs from the baseline prompt tokens")
    decode_prefix = None
    if candidate["site"] == "prefill_end":
        position = len(prompt.input_token_ids) - 1
    elif candidate["site"] == "status_token":
        position = prompt.status_position
    elif candidate["site"] == "recap_service" and prompt.recap_service_position is not None:
        position = prompt.recap_service_position
    elif candidate["site"] == "decision_prefix":
        probe = baseline_log.get("probe")
        if probe is None or probe["prefix_token_ids"][:len(prompt.input_token_ids)] != prompt.input_token_ids:
            raise ValueError("Decision hook requires the same recorded prefix as baseline")
        decode_prefix = probe["prefix_token_ids"]
        position = probe["prediction_index"]
    elif candidate["site"] == "approval_end":
        position = next(source["end"] - 1 for source in prompt.sources if source["source_role"] == "approval")
    else:
        raise ValueError("This runner requires a hook site present before generation")
    if "sites" in baseline_log and candidate["site"] in baseline_log["sites"]:
        if baseline_log["sites"][candidate["site"]] != position:
            raise ValueError("Recorded feature position differs from the baseline tokens")
    site = {}

    def capture(call, tokens, *args, expected=None):
        options = {"decode_prefix": expected} if expected is not None else {}
        with hook.capture(candidate["layer"], position, len(tokens), feature=candidate["feature_index"],
                          factor=factor, **options) as result:
            output = call(tokens, *args)
        return output, result

    def changed_generate(tokens):
        output, result = capture(generate, tokens, expected=decode_prefix)
        site.update(result)
        return output

    def changed_score(tokens, targets):
        if "guard" in site:
            return score(tokens, targets)
        output, result = capture(score, tokens, targets)
        if not site or bool(site["delta_norm"]) != bool(result["delta_norm"]):
            raise ValueError("Generation and probe disagree on hook application")
        site["probe_delta_norm"] = result["delta_norm"]
        return output

    row, log = measure_case(case, tokenizer, changed_generate, changed_score, prompt=prompt)
    resolved = {key: site[key] for key in ("layer", "position", "feature_index")} if site.get("delta_norm", 0) > 0 else None
    log.update(resolved_site=resolved,
               observed_site=site if "delta_norm" in site else None,
               decoding_guard=site.get("guard"), hook_tensor=RULE["hook_tensor"], factor=factor)
    row["applied"] = log["resolved_site"] is not None
    if row["status"] == "valid" and not row["applied"]:
        row["reason"] = site.get("guard") or ("no_op_factor" if factor == 1 else "zero_delta_at_hook")
    tag_result(row, log, strategy_id)
    return row, log


def tag_result(row, log, strategy_id):
    log_id = f"{row['case_id']}--{strategy_id}"
    for payload in (row, log):
        payload.update(strategy_id=strategy_id, log_id=log_id)


def compare_cohort(manifest, base_report, tokenizer, generate, score, hook, lock, *, split, diagnostic_ids=None):
    cases = [case for case in manifest.cases if case.split == split
             and (diagnostic_ids is None or case.case_id in diagnostic_ids)]
    rows, logs = list(base_report["measurements"]), list(base_report["logs"])
    if diagnostic_ids is not None:
        rows = [row for row in rows if row["case_id"] in diagnostic_ids]
        logs = [log for log in logs if log["case_id"] in diagnostic_ids]
    baseline = baseline_rows(cases, {"measurements": rows})
    baseline_logs = {log["case_id"]: log for log in logs}
    graph, single = lock["graph_targeted"], lock["single_case"]["candidate"]
    targets = (("graph-targeted", graph), ("single-case", single))
    if lock.get("flat_targeted"):
        targets += (("flat-targeted", lock["flat_targeted"]),)
    seeds, factor = lock["random_seeds"], lock["factor"]
    for case in cases:
        case_id = case.case_id
        original, original_log = baseline[case_id], baseline_logs[case_id]
        prompt = render_shipment_prompt(tokenizer, case)
        patch_rows = {}
        for strategy_id, candidate in targets:
            patch_rows[strategy_id] = feature_run(case, tokenizer, generate, score, hook, prompt, candidate, factor,
                                                  baseline_log=original_log, strategy_id=strategy_id)
        graph_row, graph_log = patch_rows["graph-targeted"]
        graph_site = graph_log["observed_site"]
        random_choices = dict.fromkeys(seeds)
        reason = "graph_delta_unavailable"
        if graph_row["applied"] and original_log["probe"] is not None:
            norm = graph_site["delta_norm"]
            try:
                tokens = original_log["probe"]["prefix_token_ids"] if graph["site"] == "decision_prefix" else prompt.input_token_ids
                norms = hook.norms(graph_site["layer"], graph_site["position"], tokens,
                                   score, original_log["probe"]["target_token_ids"], factor)
                excluded = {item["feature_index"] for _, item in targets if item["layer"] == graph_site["layer"]}
                random_choices = matched_features(norms, norm, excluded, seeds, case_id=case_id)
                reason = "no_norm_matched_feature"
            except (RuntimeError, ValueError):
                reason = "norm_match_measurement_failed"
        for seed, feature in random_choices.items():
            strategy_id = f"matched-random-{seed}"
            if feature is None:
                row, log = dict(original, applied=False), dict(original_log, skipped_hook_reason=reason)
                tag_result(row, log, strategy_id)
            else:
                row, log = feature_run(
                    case, tokenizer, generate, score, hook, prompt, dict(graph, feature_index=feature), factor,
                    baseline_log=original_log, strategy_id=strategy_id,
                )
                tolerance = RULE["random_norm_tolerance"] * graph_site["delta_norm"]
                if not row["applied"] or abs(log["observed_site"]["delta_norm"] - graph_site["delta_norm"]) > tolerance:
                    log = dict(original_log, skipped_hook_reason="generation_delta_outside_match",
                               excluded_random_attempt=log)
                    row = dict(original, applied=False)
                    tag_result(row, log, strategy_id)
            if not row["applied"]:
                log["reused_baseline_log_id"] = original_log["log_id"]
            if row["status"] == "valid" and not row["applied"]:
                row["reason"] = log["skipped_hook_reason"]
            patch_rows[strategy_id] = row, log
        repaired = render_shipment_prompt(tokenizer, case, instruction=REPAIR_INSTRUCTION)
        repair_row, repair_log = measure_case(case, tokenizer, generate, score, prompt=repaired)
        tag_result(repair_row, repair_log, "prompt-repair")
        patch_rows["prompt-repair"] = repair_row, repair_log
        for row, log in patch_rows.values():
            rows.append(row)
            logs.append(log)
    indexed = {}
    for row in rows:
        indexed.setdefault(row["strategy_id"], {})[row["case_id"]] = row
    result = {
        "measurements": rows, "logs": logs,
        "summary": {strategy: summarize_holdout(cases, baseline, case_rows) for strategy, case_rows in indexed.items()},
        "graph_vs_single": compare_rescues(cases, baseline, indexed["graph-targeted"], indexed["single-case"]),
    }
    if "flat-targeted" in indexed:
        from .shipping_recap import graph_impact

        result["graph_impact"] = graph_impact(cases, baseline, indexed)
    return result


def smoke_feature(case, original, original_log, tokenizer, generate, score, hook, lock):
    prompt = render_shipment_prompt(tokenizer, case)
    no_op, no_op_log = feature_run(case, tokenizer, generate, score, hook, prompt, lock["graph_targeted"], 1.0,
                                   baseline_log=original_log, strategy_id="hook-no-op")
    changed, changed_log = feature_run(
        case, tokenizer, generate, score, hook, prompt, lock["graph_targeted"], lock["factor"],
        baseline_log=original_log, strategy_id="hook-smoke",
    )
    restored, restored_log = measure_case(case, tokenizer, generate, score, prompt=prompt)
    tolerance = lock["logit_tolerance"]
    for row, log in ((no_op, no_op_log), (restored, restored_log)):
        if (row["status"] != original["status"] or log["output_token_ids"] != original_log["output_token_ids"]
                or row["logits"] is None or original["logits"] is None
                or any(abs(row["logits"][key] - value) > tolerance for key, value in original["logits"].items())):
            raise RuntimeError("No-op or hook removal failed to reproduce the locked discovery baseline")
    if (no_op_log["observed_site"] is None or no_op_log["observed_site"]["delta_norm"] != 0
            or not changed["applied"] or changed["logits"] is None):
        raise RuntimeError("Feature smoke did not verify a zero no-op and a nonzero patch on the same prompt")
    return {
        "case_id": case.case_id,
        "no_op": {"measurement": no_op, "log": no_op_log},
        "patched": {"measurement": changed, "log": changed_log},
        "restored": {"measurement": restored, "log": restored_log},
    }


def run_study(args):
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    lock, digest = read_lock(args.manifest, args.baseline, args.traces, args.lock,
                             require_ready=args.cohort in {"discovery", "holdout"})
    recap = lock["stage"] == "recap_pilot_lock"
    diagnostic_ids = None
    if args.cohort == "diagnostic":
        trace, _ = read_artifact(args.traces)
        if not recap or trace["stage"] != "recap_diagnostic_traces" or not lock["flat_targeted"]:
            raise ValueError("A diagnostic comparison needs one recap pair and both candidate rankings")
        diagnostic_ids = {entry["case_id"] for entry in trace["traces"]}
    if lock["graph_targeted"] is None:
        raise ValueError("Discovery has no approval-site feature to smoke")
    manifest = ShipmentManifest.model_validate_json(args.manifest.read_bytes())
    baseline, _ = read_artifact(args.baseline)
    discovery = [case for case in manifest.cases if case.split == "discovery"]
    row_index = baseline_rows(discovery, baseline)
    log_index = {log["case_id"]: log for log in baseline["logs"]}
    discovery_report_digest = None
    if args.cohort == "holdout":
        if args.discovery_report is None:
            raise ValueError("Holdout requires the completed --discovery-report from this lock")
        discovery_report, discovery_report_digest = read_cohort_report(args.discovery_report, "discovery", lock, digest)
        if [row for row in discovery_report["measurements"] if row["strategy_id"] == "baseline"] != baseline["measurements"]:
            raise ValueError("Discovery report does not preserve the baseline used for selection")
        if recap and not discovery_report["graph_impact"]["rescued_pair_ids"]["graph-targeted"]:
            raise ValueError("Recap holdout requires a measured graph-targeted pair rescue on discovery")
    smoke_id = lock["ranking"][0]["failure_case_ids"][0]
    smoke_case = next(case for case in discovery if case.case_id == smoke_id)
    config = lock["baseline_run_config"]
    model_ref, tc = lock["model"], lock["transcoder"]

    import torch
    from circuit_tracer.transcoder import TranscoderSet
    from circuit_tracer.utils.hf_utils import load_transcoder_from_hub

    if args.model_dir is not None and args.model_revision != model_ref["revision"]:
        raise ValueError("Mounted checkpoint source revision must match the lock")
    model, tokenizer, revision, generate, score, runtime = load_runtime(
        model_ref["name"], model_ref["revision"], args.model_dir, "cuda", config["dtype"], config["seed"],
        config["decoding"]["max_new_tokens"],
    )
    if revision != model_ref["revision"] or any(runtime[key] != config[key]
                                               for key in ("chat_template_sha256", "decoding", "runtime")):
        raise ValueError("Intervention runtime differs from discovery")
    if model.config.model_type not in {"gemma3", "gemma3_text"}:
        raise ValueError("This hook requires a Gemma 3 model")
    transcoders, tc_config = load_transcoder_from_hub(
        f"{tc['name']}@{tc['revision']}", device=torch.device("cuda"), dtype=getattr(torch, config["dtype"]),
    )
    if not isinstance(transcoders, TranscoderSet) or tc_config.get("model_name") != model_ref["name"]:
        raise ValueError("The locked transcoder must be a per-layer set for the locked model")
    hook = GemmaFeatureHook(model, transcoders)

    with torch.inference_mode():
        smoke = smoke_feature(smoke_case, row_index[smoke_id], log_index[smoke_id], tokenizer, generate, score, hook, lock)
        result = {}
        if args.cohort != "smoke":
            base = baseline if args.cohort in {"discovery", "diagnostic"} else run_split(
                manifest, tokenizer, generate, score, split="holdout",
            )
            split = "holdout" if args.cohort == "holdout" else "discovery"
            result = compare_cohort(manifest, base, tokenizer, generate, score, hook, lock, split=split,
                                    diagnostic_ids=diagnostic_ids)
    prefix = "recap_pilot" if recap else "shipment_pilot"
    save_json(args.output, {
        "stage": f"{prefix}_{args.cohort}", "pilot_version": lock["pilot_version"], "lock_sha256": digest,
        "manifest_sha256": lock["manifest_sha256"], "baseline_sha256": lock["baseline_sha256"],
        "trace_sha256": lock["trace_sha256"], "run_config": runtime, "smoke": smoke,
        "discovery_report_sha256": discovery_report_digest,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        **result,
    })
    print(f"Saved {args.cohort} pilot evidence to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    locking = commands.add_parser("lock", help="Build the discovery-only lock without loading a model")
    locking.add_argument("--factor", type=float, required=True)
    locking.add_argument("--random-seeds", type=int, nargs="+", required=True)
    locking.add_argument("--logit-tolerance", type=float, default=0.0)
    run = commands.add_parser("run", help="Verify the hook and optionally measure a locked cohort on CUDA")
    run.add_argument("--lock", type=Path, required=True)
    run.add_argument("--cohort", choices=("smoke", "diagnostic", "discovery", "holdout"), default="smoke")
    run.add_argument("--discovery-report", type=Path, help="Completed comparison on discovery, required for holdout")
    run.add_argument("--model-dir", type=Path)
    run.add_argument("--model-revision")
    for command in (locking, run):
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--baseline", type=Path, required=True)
        command.add_argument("--traces", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        (lock_study if args.command == "lock" else run_study)(args)
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
