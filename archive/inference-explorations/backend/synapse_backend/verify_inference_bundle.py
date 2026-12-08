"""Verify a v2 study, its log references and the release checksum manifest."""

import argparse
import hashlib
import re
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from .inference_contracts import (
    FEATURE_STRATEGIES,
    DecisionProbe,
    InferenceLog,
    InferenceStudy,
    TraceSource,
)
from .shipping_cases import parse_shipment_call, token_digest


BUNDLE_FILES = {"study.json", "logs.jsonl", "SHA256SUMS"}
CHECKSUM_LINE = re.compile(r"([0-9a-f]{64})  (study\.json|logs\.jsonl)")


@dataclass(frozen=True)
class VerifiedInferenceBundle:
    study: InferenceStudy
    logs: list[InferenceLog]
    bundle_digest: str


def unique_index(items, field):
    indexed = {getattr(item, field): item for item in items}
    if len(indexed) != len(items):
        raise ValueError(f"Duplicate {field}")
    return indexed


def validate_trace(trace, candidates, turn_ids=None):
    if trace.prediction_index != len(trace.prefix_token_ids) - 1:
        raise ValueError("Trace prediction_index must be the last prefix position")
    sources = unique_index(trace.sources, "source_role")
    for source in sources.values():
        if source.end > len(trace.prefix_token_ids) or (turn_ids is not None and source.turn_id not in turn_ids):
            raise ValueError("Trace source spans must reference prompt tokens and a known turn")

    nodes = unique_index(trace.nodes, "node_id")
    targets = unique_index(trace.targets, "service")
    unique_index(trace.targets, "token_id")
    unique_index(trace.targets, "node_id")
    if set(targets) != {"Ground", "Express"}:
        raise ValueError("Trace needs one target for each service")
    target_ids = {target.node_id for target in trace.targets}
    if {node.node_id for node in trace.nodes if node.kind == "logit"} != target_ids:
        raise ValueError("Trace logit nodes must match the service targets")
    for node in nodes.values():
        if node.position > trace.prediction_index:
            raise ValueError("Trace node position exceeds prefix tokens")
        if node.kind == "logit" and node.position != trace.prediction_index:
            raise ValueError("Both logits must refer to the same prediction position")
        if node.kind == "feature" and node.candidate_id not in candidates:
            raise ValueError("Trace feature must reference a known candidate")
        if node.kind != "feature" and "candidate_id" in node.model_fields_set:
            raise ValueError("Only feature nodes can reference a candidate")

    edges = {(edge.source_id, edge.target_id): edge.weight for edge in trace.edges}
    if len(edges) != len(trace.edges):
        raise ValueError("Duplicate directed trace edge")
    if any(source not in nodes or target not in nodes for source, target in edges):
        raise ValueError("Trace edge references an unknown node")
    unique_index(trace.paths, "path_id")
    for path in trace.paths:
        start = nodes.get(path.node_ids[0])
        source = sources.get(path.source_role)
        if (start is None or source is None or start.kind != "embedding"
                or not source.start <= start.position < source.end):
            raise ValueError("Trace path must start at an embedding in the named source span")
        if path.node_ids[-1] != targets[path.target_service].node_id:
            raise ValueError("Trace path ends at the wrong service target")
        if len(set(path.node_ids)) != len(path.node_ids):
            raise ValueError("Trace path repeats a node")
        weights = [edges.get(pair) for pair in pairwise(path.node_ids)]
        if not all(weights):
            raise ValueError("Trace path is missing a nonzero directed edge")
        negative = sum(weight < 0 for weight in weights) % 2
        if path.signed_score == 0 or (path.signed_score < 0) != bool(negative):
            raise ValueError("Trace path score sign does not match its edges")


def validate_probe(log, tokens):
    stored = log.model_extra.get("probe")
    if stored is None:
        return None
    probe = DecisionProbe.model_validate(stored)
    targets = probe.target_token_ids
    if (probe.prediction_index != len(probe.prefix_token_ids) - 1 or targets.Ground == targets.Express
            or (tokens is not None and probe.prefix_token_ids[:len(tokens)] != tokens)):
        raise ValueError("The two-logit probe differs from the recorded prompt or target position")
    return probe


def validate_measurement(row, log, strategy, baseline_log, case, selected, *, tokens):
    if (log.case_id, log.strategy_id) != (row.case_id, row.strategy_id):
        raise ValueError("Measurement and log disagree on case or strategy")
    if row.status == "valid":
        if log.raw_output is None or row.service is None or parse_shipment_call(log.raw_output) != row.service:
            raise ValueError("Valid measurement must match the raw shipment call")
    else:
        if row.service is not None or not row.reason or not row.reason.strip():
            raise ValueError("A terminal failure must have a reason and no parsed service")
        if row.status == "invalid_output" and (log.raw_output is None or parse_shipment_call(log.raw_output)):
            raise ValueError("Invalid output must retain an unparseable raw call")

    probe = validate_probe(log, tokens)
    if strategy.kind in FEATURE_STRATEGIES:
        if row.applied is None or row.applied != (log.resolved_site is not None):
            raise ValueError("Feature run and resolved hook site disagree")
        if log.input_token_sha256 != baseline_log.input_token_sha256:
            raise ValueError("Feature interventions must use the same input as baseline")
        baseline_probe = validate_probe(baseline_log, tokens)
        if baseline_probe is not None and (probe is not None or row.logits is not None) and probe != baseline_probe:
            raise ValueError("Feature interventions must score the same probe as baseline")
    elif row.applied is not None or log.resolved_site is not None:
        raise ValueError("Baseline and prompt repair have no feature hook")

    trace = case.trace
    if strategy.kind == "baseline" and trace is not None and tokens is not None:
        if trace.prefix_token_ids[:len(tokens)] != tokens:
            raise ValueError("Trace prefix does not contain the baseline input tokens")
        if probe is not None and (trace.prefix_token_ids != probe.prefix_token_ids
                                 or {target.service: target.token_id for target in trace.targets}
                                 != probe.target_token_ids.model_dump()):
            raise ValueError("Trace and baseline must score the same two-logit probe")
    site = log.resolved_site
    if strategy.kind == "graph_targeted" and site is not None:
        if (site.layer, site.feature_index) != (selected.layer, selected.feature_index):
            raise ValueError("Graph-targeted hook does not match the selected feature")
        if trace is not None:
            position = trace.prediction_index
            if selected.site == "approval_end":
                source = next((source for source in trace.sources if source.source_role == "approval"), None)
                if source is None:
                    raise ValueError("Graph-targeted approval hook requires an approval span")
                position = source.end - 1
            if site.position != position:
                raise ValueError("Graph-targeted hook does not match the selected position")
        elif selected.site == "approval_end" and baseline_log.model_extra.get("sources"):
            sources = [TraceSource.model_validate(source) for source in baseline_log.model_extra["sources"]]
            approval = unique_index(sources, "source_role").get("approval")
            if (approval is None or (tokens is not None and approval.end > len(tokens))
                    or site.position != approval.end - 1):
                raise ValueError("Graph-targeted hook does not match the baseline approval span")


def validate_study(study, logs):
    cases = unique_index(study.cases, "case_id")
    strategies = unique_index(study.strategies, "strategy_id")
    candidates = unique_index(study.candidates, "candidate_id")
    if any(candidate.site not in {"approval_end", "decision_prefix"} for candidate in study.candidates):
        raise ValueError("The published v2 bundle only accepts its original intervention sites")
    logs_by_id = unique_index(logs, "log_id")
    selection = candidates.get(study.selection.candidate_id)
    if selection is None:
        raise ValueError("Selection references an unknown candidate")
    baselines = [strategy.strategy_id for strategy in study.strategies if strategy.kind == "baseline"]
    if len(baselines) != 1:
        raise ValueError("Study requires exactly one baseline strategy")
    seeds = [strategy.seed for strategy in study.strategies if strategy.kind == "matched_random"]
    if None in seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Matched random strategies require distinct seeds")

    splits = {}
    for case in study.cases:
        if splits.setdefault(case.family_id, case.split) != case.split:
            raise ValueError("A case family cannot appear in both study splits")
        expected = case.proposed_service if case.approval == "approved" else case.confirmed_service
        if case.expected_service != expected:
            raise ValueError("Expected service does not follow approval")
        turns = unique_index(case.turns, "turn_id")
        if case.trace is not None:
            if any(source.source_role == "recap" for source in case.trace.sources):
                raise ValueError("The published v2 bundle does not include recap trace sources")
            validate_trace(case.trace, candidates, turns)

    measurements = {(row.case_id, row.strategy_id): row for row in study.measurements}
    if len(measurements) != len(study.measurements) or set(measurements) != {
        (case_id, strategy_id) for case_id in cases for strategy_id in strategies
    }:
        raise ValueError("Study requires exactly one measurement for every case and strategy")
    log_ids = {row.log_id for row in study.measurements}
    if len(log_ids) != len(study.measurements) or log_ids != logs_by_id.keys():
        raise ValueError("Study requires exactly one referenced log per measurement")

    registered_inputs = study.run_config.input_token_ids_by_sha256
    for expected, tokens in registered_inputs.items():
        if not tokens or token_digest(tokens) != expected:
            raise ValueError("Run config contains a mismatched input token hash")
    baseline_id = baselines[0]
    for row in study.measurements:
        log = logs_by_id[row.log_id]
        tokens = log.input_token_ids or registered_inputs.get(log.input_token_sha256)
        if tokens is not None and token_digest(tokens) != log.input_token_sha256:
            raise ValueError("Log input token hash does not match its token IDs")
        if tokens is None and study.provenance == "measured":
            raise ValueError("Measured logs require input token IDs or a run-config reference")
        baseline_log = logs_by_id[measurements[row.case_id, baseline_id].log_id]
        validate_measurement(row, log, strategies[row.strategy_id], baseline_log, cases[row.case_id],
                             selection, tokens=tokens)


def verify_inference_bundle(directory: Path, *, require_measured=False):
    if {entry.name for entry in directory.iterdir()} != BUNDLE_FILES:
        raise ValueError("Expected exactly study.json, logs.jsonl and SHA256SUMS")
    manifest = (directory / "SHA256SUMS").read_bytes()
    lines = manifest.decode("ascii").splitlines()
    checksums = {}
    for line in lines:
        match = CHECKSUM_LINE.fullmatch(line)
        if match is None:
            raise ValueError("Invalid SHA256SUMS row")
        checksum, name = match.groups()
        checksums[name] = checksum
    if len(lines) != 2 or set(checksums) != {"study.json", "logs.jsonl"}:
        raise ValueError("SHA256SUMS must cover both data files exactly once")
    contents = {}
    for name, expected in checksums.items():
        data = (directory / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}")
        contents[name] = data
    study = InferenceStudy.model_validate_json(contents["study.json"])
    if require_measured and study.provenance != "measured":
        raise ValueError("Release requires a measured bundle")
    logs = [InferenceLog.model_validate_json(line) for line in contents["logs.jsonl"].splitlines()]
    validate_study(study, logs)
    return VerifiedInferenceBundle(study, logs, hashlib.sha256(manifest).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--release", action="store_true", help="Require measured provenance")
    args = parser.parse_args()
    try:
        bundle = verify_inference_bundle(args.directory, require_measured=args.release)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{bundle.study.study_id}: {len(bundle.study.cases)} cases, {len(bundle.logs)} logs, "
          f"{bundle.study.provenance}, SHA-256 {bundle.bundle_digest}")


if __name__ == "__main__":
    main()
