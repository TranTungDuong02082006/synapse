"""Trace shipment discovery cases after a real baseline run."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from time import monotonic

from .inference_contracts import DecisionProbe, InferenceLog, InferenceRevision, Measurement, TraceSource
from .inference_trace import export_dual_logit_graph, export_independent_logit_graphs
from .pilot import resolve_model_checkpoint
from .shipping_baseline import pair_outcome, save_json
from .shipping_cases import SERVICES, ShipmentManifest, conflict_pairs, parse_shipment_call, render_shipment_prompt, token_digest
from .shipping_directional_policy import screen as screen_directional
from .shipping_policy import baseline_rows


def configure_gemma_chat_attribution(replacement, model_name, selected):
    checkpoint_name = model_name.rsplit("/", 1)[-1]
    if not (checkpoint_name.startswith("gemma-3-") and checkpoint_name.endswith("-it")):
        return
    # A mounted checkpoint can have a directory name in AutoConfig.name_or_path.
    # Circuit Tracer uses the original model name to select the Gemma IT mask.
    if any(probe["prefix_token_ids"][:4] != [2, 105, 2364, 107] for _, _, probe, _ in selected):
        raise ValueError("Gemma IT probe is missing the four chat prefix tokens expected by Circuit Tracer")
    replacement.cfg.model_name = model_name
    replacement.zero_positions = slice(0, 4)


def recap_trace_case_ids(cases, rows, *, pair_index=None, all_recap=False):
    if any(len(case.turns) != 5 for case in cases.values()):
        raise ValueError("Recap tracing requires its separate five-turn manifest")
    pairs = [(approved, rejected) for _, approved, rejected in conflict_pairs(cases.values())
             if pair_outcome(approved, rejected, rows) == "recency"
             and all(rows[case.case_id]["logits"] is not None for case in (approved, rejected))]
    if not all_recap:
        if pair_index is None or not 0 <= pair_index < len(pairs):
            raise ValueError("Requested recap diagnostic pair is unavailable")
        return [case.case_id for case in pairs[pair_index]]
    families = {approved.family_id for approved, _ in pairs}
    directions = {approved.confirmed_service for approved, _ in pairs}
    if len(pairs) < 6 or len(families) < 3 or len(directions) != 2:
        raise ValueError("Recap discovery must pass its locked gate before tracing the cohort")
    # Keep all eligible pairs up to eight, then use the remaining budget for correct rejected controls.
    selected = [case.case_id for pair in pairs[:8] for case in pair]
    controls = [rejected.case_id for _, approved, rejected in conflict_pairs(cases.values())
                if pair_outcome(approved, rejected, rows) == "both_correct"
                and rows[rejected.case_id]["logits"] is not None]
    return selected + controls[:24 - len(selected)]


def read_trace_inputs(manifest_path, baseline_path, pair_index, *, diagnostic_case_id=None, recap_pair_index=None,
                      all_recap=False, directional=False):
    manifest_bytes = manifest_path.read_bytes()
    manifest = ShipmentManifest.model_validate_json(manifest_bytes)
    baseline_bytes = baseline_path.read_bytes()
    baseline = json.loads(baseline_bytes)
    manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
    if baseline.get("stage") != "discovery_baseline" or baseline.get("manifest_sha256") != manifest_digest:
        raise ValueError("Discovery baseline is not bound to this manifest")
    cases = {case.case_id: case for case in manifest.cases if case.split == "discovery"}
    measurements = baseline_rows(cases.values(), baseline)
    logs = {log["log_id"]: log for log in baseline["logs"]}
    if len(logs) != len(baseline["logs"]) or set(logs) != {row["log_id"] for row in measurements.values()}:
        raise ValueError("Expected exactly one log per discovery baseline row")

    pairs = baseline["eligible_trace_pairs"]
    recap = all_recap or recap_pair_index is not None or directional
    if directional:
        cohort = screen_directional(cases.values(), measurements)
        if not cohort["ready"]:
            raise ValueError("Directional discovery lacks error or protection families in one direction")
        selected_ids = cohort["eligible_case_ids"]
    elif recap:
        selected_ids = recap_trace_case_ids(cases, measurements, pair_index=recap_pair_index, all_recap=all_recap)
    elif diagnostic_case_id is not None:
        if diagnostic_case_id not in cases:
            raise ValueError("Diagnostic attribution requires a discovery case")
        selected_ids = [diagnostic_case_id]
    elif pair_index is None:
        if not pairs:
            raise ValueError("Discovery has no sticky-old twin with two usable probes")
        stale_ids = {pair["approved_case_id"] for pair in pairs}
        selected_ids = [
            case.case_id for case in cases.values()
            if measurements[case.case_id]["logits"] is not None
            and (measurements[case.case_id]["service"] == case.expected_service or case.case_id in stale_ids)
        ]
    else:
        if not 0 <= pair_index < len(pairs):
            raise ValueError("Requested discovery pair is unavailable")
        selected_ids = [pairs[pair_index][f"{approval}_case_id"] for approval in ("approved", "rejected")]
        if not set(selected_ids) <= cases.keys():
            raise ValueError("Trace pair must reference discovery cases")
        approved, rejected = (cases[case_id] for case_id in selected_ids)
        if (approved.pair_id != rejected.pair_id or approved.confirmed_service == approved.proposed_service
                or (approved.approval, rejected.approval) != ("approved", "rejected")
                or pair_outcome(approved, rejected, measurements) != "sticky_old"):
            raise ValueError("Trace pair must be a locked discovery twin with an observed stale service")

    selected = []
    for case_id in selected_ids:
        case = cases[case_id]
        row = Measurement.model_validate(measurements[case_id])
        log = InferenceLog.model_validate(logs[row.log_id])
        if (row.strategy_id, log.strategy_id, log.case_id) != ("baseline", "baseline", case_id):
            raise ValueError("Trace pair must reference its baseline measurement and log")
        if (row.status != "valid" or row.logits is None
                or log.raw_output is None or parse_shipment_call(log.raw_output) != row.service):
            raise ValueError("Trace requires a valid observed service and finite logits")
        tokens = log.input_token_ids
        if tokens is None or token_digest(tokens) != log.input_token_sha256:
            raise ValueError("Trace input tokens do not match the baseline hash")
        probe = DecisionProbe.model_validate(log.probe).model_dump()
        prefix = probe["prefix_token_ids"]
        targets = probe["target_token_ids"]
        if (prefix[:len(tokens)] != tokens or probe["prediction_index"] != len(prefix) - 1
                or len(set(targets.values())) != 2):
            raise ValueError("Trace probe does not match the locked baseline input and service targets")
        sources = [TraceSource.model_validate(source).model_dump() for source in log.sources]
        roles = {"confirmed", "proposed", "approval", "recap"} if recap else {"confirmed", "proposed", "approval"}
        if ({source["source_role"] for source in sources} != roles
                or len(sources) != len(roles) or any(source["end"] > len(tokens) for source in sources)
                or any(source["turn_id"] != source["source_role"] for source in sources)):
            raise ValueError("Trace probe needs every source span declared by this study")
        if recap:
            approval = next(source for source in sources if source["source_role"] == "approval")
            sites = log.model_extra.get("sites", {})
            if (set(sites) != {"prefill_end", "status_token"} or sites["prefill_end"] != len(tokens) - 1
                    or not approval["start"] <= sites["status_token"] < approval["end"]):
                raise ValueError("Recap sites must come from the recorded prefill and approval span")
        selected.append((case, log, probe, sources))

    if not selected:
        raise ValueError("No eligible discovery cases to trace")
    return baseline, manifest_digest, hashlib.sha256(baseline_bytes).hexdigest(), selected


def run_trace(args):
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    directional = getattr(args, "directional_discovery", False)
    baseline, manifest_digest, baseline_digest, selected = read_trace_inputs(
        args.manifest, args.baseline, None if args.all_discovery else args.pair_index,
        diagnostic_case_id=args.diagnostic_case_id,
        recap_pair_index=args.recap_pair_index, all_recap=args.recap_discovery, directional=directional,
    )
    model = InferenceRevision.model_validate(baseline["model"])
    config = baseline["run_config"]
    dtype_name = config["dtype"]
    if dtype_name not in {"bfloat16", "float32"}:
        raise ValueError("Unsupported baseline dtype")
    seed = config["seed"]
    if type(seed) is not int or seed < 0:
        raise ValueError("Baseline seed must be a nonnegative integer")
    if args.model_dir is not None and args.model_revision != model.revision:
        raise ValueError("Mounted checkpoint source revision must match the discovery baseline")
    parts = args.transcoder.split("/", 2)
    if len(parts) != 3 or not all(parts):
        raise ValueError("Provide the transcoder as owner/repo/subfolder")
    repo = "/".join(parts[:2])

    import torch
    from circuit_tracer import ReplacementModel, attribute
    from huggingface_hub import HfApi

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if dtype_name == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA device does not support bfloat16")
    checkpoint, resolved_model_revision = resolve_model_checkpoint(model.name, model.revision, args.model_dir)
    if resolved_model_revision != model.revision:
        raise ValueError("Resolved checkpoint differs from the discovery baseline")
    transcoder_revision = HfApi().model_info(repo, revision=args.transcoder_revision).sha
    device = torch.device("cuda")
    torch.manual_seed(seed)
    replacement = ReplacementModel.from_pretrained(
        checkpoint, f"{args.transcoder}@{transcoder_revision}", backend="nnsight",
        dtype=getattr(torch, dtype_name), device=device, lazy_encoder=False,
    )
    configure_gemma_chat_attribution(replacement, model.name, selected)
    traces, candidates = [], {}
    recap = args.recap_discovery or args.recap_pair_index is not None or directional
    if args.recap_service_diagnostic:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    for case, log, probe, sources in selected:
        sites = dict(log.sites) if recap else None
        if args.recap_service_diagnostic:
            prompt = render_shipment_prompt(tokenizer, case)
            if prompt.input_token_ids != log.input_token_ids or prompt.recap_service_position is None:
                raise ValueError("Recap service diagnostic must use the original baseline tokens")
            sites["recap_service"] = prompt.recap_service_position
        if args.recap_decision_diagnostic or directional:
            sites["decision_prefix"] = probe["prediction_index"]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = monotonic()
        def attribute_services(services):
            return attribute(
                torch.tensor(probe["prefix_token_ids"], device=device), replacement,
                attribution_targets=torch.tensor([probe["target_token_ids"][service] for service in services], device=device),
                batch_size=args.batch_size, max_feature_nodes=args.max_feature_nodes, offload=args.offload,
            )

        options = {"node_threshold": args.node_threshold, "edge_threshold": args.edge_threshold, "sites": sites}
        if directional:
            graphs = (attribute_services((service,)) for service in SERVICES)
            result = export_independent_logit_graphs(graphs, probe, sources, **options)
        else:
            result = export_dual_logit_graph(attribute_services(SERVICES), probe, sources, **options)
        torch.cuda.synchronize()
        traces.append({
            "case_id": case.case_id, "baseline_log_id": log.log_id,
            "trace": result.trace.model_dump(exclude_unset=True), "seconds": monotonic() - started,
            **({"sites": sites, "site_activations": result.site_activations} if recap else {}),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        })
        candidates.update((item.candidate_id, item.model_dump()) for item in result.candidates)
    stage = "discovery_traces" if args.all_discovery else "discovery_trace_pair"
    if directional:
        stage = "directional_discovery_traces"
    elif args.diagnostic_case_id is not None:
        stage = "diagnostic_trace"
    elif recap:
        stage = "recap_discovery_traces" if args.recap_discovery else "recap_diagnostic_traces"
    save_json(args.output, {
        "stage": stage,
        **({"diagnostic_pair_index": args.recap_pair_index} if args.recap_pair_index is not None else {}),
        **({"diagnostic_anchor": "recap_service"} if args.recap_service_diagnostic else {}),
        **({"diagnostic_anchor": "decision_prefix"} if args.recap_decision_diagnostic else {}),
        **({"target_pruning": "independent_per_service"} if directional else {}),
        "manifest_sha256": manifest_digest, "baseline_sha256": baseline_digest,
        "model": model.model_dump(), "tokenizer": baseline["tokenizer"],
        "transcoder": {"name": args.transcoder, "revision": transcoder_revision},
        "run_config": {
            "device": torch.cuda.get_device_name(), "dtype": dtype_name, "seed": seed,
            "chat_template_sha256": config["chat_template_sha256"],
            "batch_size": args.batch_size, "max_feature_nodes": args.max_feature_nodes, "offload": args.offload,
            "node_threshold": args.node_threshold, "edge_threshold": args.edge_threshold,
            "runtime": {name: version(name) for name in ("torch", "transformers", "circuit-tracer", "nnsight")},
        },
        "candidates": sorted(candidates.values(), key=lambda item: item["candidate_id"]), "traces": traces,
    })
    print(f"Exported {len(traces)} discovery traces to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument("--pair-index", type=int, default=0)
    cohort.add_argument("--all-discovery", action="store_true", help="Trace eligible failures and valid correct cases")
    cohort.add_argument("--diagnostic-case-id", help="Trace one observed discovery case for runtime checks only")
    cohort.add_argument("--recap-pair-index", type=int, help="Trace one observed recap pair for runtime checks only")
    cohort.add_argument("--recap-discovery", action="store_true", help="Trace the recap cohort after its discovery gate")
    cohort.add_argument("--directional-discovery", action="store_true",
                        help="Trace the locked bidirectional recap discovery cohort at the decision token")
    anchors = parser.add_mutually_exclusive_group()
    anchors.add_argument("--recap-service-diagnostic", action="store_true",
                         help="Inspect the proposal token in the recap on one observed pair")
    anchors.add_argument("--recap-decision-diagnostic", action="store_true",
                         help="Inspect the generated canonical decision prefix on one observed pair")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--model-revision")
    parser.add_argument("--transcoder", required=True)
    parser.add_argument("--transcoder-revision", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-feature-nodes", type=int, default=128)
    parser.add_argument("--offload", choices=("cpu", "disk"))
    parser.add_argument("--node-threshold", type=float, default=0.8)
    parser.add_argument("--edge-threshold", type=float, default=0.98)
    args = parser.parse_args()
    if args.recap_service_diagnostic and args.recap_pair_index is None:
        parser.error("--recap-service-diagnostic requires --recap-pair-index")
    if args.recap_decision_diagnostic and args.recap_pair_index is None:
        parser.error("--recap-decision-diagnostic requires --recap-pair-index")
    if args.batch_size < 1 or args.max_feature_nodes < 1:
        parser.error("Trace batch size and max feature nodes must be positive")
    if not (0 < args.node_threshold <= 1 and 0 < args.edge_threshold <= 1):
        parser.error("Trace thresholds must be in (0, 1]")
    try:
        run_trace(args)
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
