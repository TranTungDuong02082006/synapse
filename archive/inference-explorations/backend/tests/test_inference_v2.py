import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from synapse_backend.inference_trace import AttributionSlice, export_attribution_slice, export_dual_logit_graph
from synapse_backend.shipping_cases import shipment_manifest, token_digest
from synapse_backend.shipping_trace import read_trace_inputs
from synapse_backend.verify_inference_bundle import verify_inference_bundle


PROBE = {
    "prefix_token_ids": [11, 12, 13, 14],
    "prediction_index": 3,
    "target_token_ids": {"Ground": 51, "Express": 52},
}
SOURCES = [
    {"source_role": name, "turn_id": name, "start": index, "end": index + 1}
    for index, name in enumerate(("confirmed", "proposed", "approval"))
]


def attribution():
    return AttributionSlice(
        input_tokens=PROBE["prefix_token_ids"], logit_tokens=[52, 51], n_layers=2,
        features=[(0, 3, 17), (1, 2, 41), (1, 1, 73), (0, 3, 11)],
        retained_nodes={0, 1, 2, 3, 12, 13, 14, 16, 17},
        edges=[
            (12, 0, 2.0), (0, 17, 3.0), (0, 16, -4.0),
            (13, 1, -2.0), (1, 16, -2.0), (13, 2, 3.0), (2, 16, 1.0),
            (12, 3, 1.0), (3, 17, 0.5), (12, 17, 8.0),
        ],
    )


def test_dual_logit_export_preserves_target_mapping_sign_and_weaker_site_routes():
    result = export_attribution_slice(attribution(), PROBE, SOURCES)
    trace = result.trace
    assert {(target.service, target.node_id, target.token_id) for target in trace.targets} == {
        ("Ground", "n17", 51), ("Express", "n16", 52),
    }
    assert {(candidate.candidate_id, candidate.site) for candidate in result.candidates} >= {
        ("approval_end-l1-f41", "approval_end"), ("decision_prefix-l0-f17", "decision_prefix"),
    }
    by_route = {(p.source_role, p.target_service, tuple(p.node_ids)): p.signed_score for p in trace.paths}
    assert by_route["confirmed", "Ground", ("n12", "n17")] == pytest.approx(8 / 11.5)
    assert by_route["confirmed", "Ground", ("n12", "n0", "n17")] > 0
    assert by_route["confirmed", "Ground", ("n12", "n3", "n17")] > 0
    assert by_route["confirmed", "Express", ("n12", "n0", "n16")] < 0
    assert by_route["proposed", "Express", ("n13", "n1", "n16")] > 0
    assert {path.source_role for path in trace.paths} == {"confirmed", "proposed"}
    assert all("candidate_id" not in node for node in trace.model_dump(exclude_unset=True)["nodes"]
               if node["kind"] != "feature")


def test_dual_logit_export_keeps_the_target_when_a_path_is_pruned():
    graph = attribution()
    pruned = replace(graph, retained_nodes=graph.retained_nodes - {16},
                     edges=[edge for edge in graph.edges if edge[1] != 16])
    trace = export_attribution_slice(pruned, PROBE, SOURCES).trace
    assert {target.service for target in trace.targets} == {"Ground", "Express"}
    assert all(path.target_service != "Express" for path in trace.paths)


def test_dual_logit_export_uses_circuit_tracer_pruning():
    torch = pytest.importorskip("torch")
    pytest.importorskip("circuit_tracer.graph")
    sample = attribution()
    matrix = torch.zeros(18, 18)
    for source, target, weight in sample.edges:
        matrix[target, source] = weight
    graph = SimpleNamespace(
        input_tokens=torch.tensor(sample.input_tokens),
        logit_targets=[SimpleNamespace(vocab_idx=token) for token in sample.logit_tokens],
        logit_probabilities=torch.tensor([0.5, 0.5]),
        cfg=SimpleNamespace(n_layers=sample.n_layers),
        active_features=torch.tensor(sample.features),
        selected_features=torch.arange(len(sample.features)),
        adjacency_matrix=matrix,
    )
    result = export_dual_logit_graph(graph, PROBE, SOURCES, node_threshold=1.0, edge_threshold=1.0)
    assert {target.service for target in result.trace.targets} == {"Ground", "Express"}
    assert any(path.signed_score < 0 and path.target_service == "Express" for path in result.trace.paths)
    assert any(candidate.site == "approval_end" for candidate in result.candidates)


def test_dual_logit_export_rejects_changed_prefix_and_cycles():
    graph = attribution()
    with pytest.raises(ValueError, match="locked probe prefix"):
        export_attribution_slice(replace(graph, input_tokens=[1, 2]), PROBE, SOURCES)
    with pytest.raises(ValueError, match="contains a cycle"):
        export_attribution_slice(replace(graph, edges=[*graph.edges, (0, 1, 1.0), (1, 0, 1.0)]), PROBE, SOURCES)


@pytest.fixture
def bundle_rows():
    exported = export_attribution_slice(attribution(), PROBE, SOURCES)
    manifest = shipment_manifest(41)
    discovery = next(case for case in manifest.cases if case.split == "discovery" and case.approval == "approved")
    holdout = next(case for case in manifest.cases if case.split == "holdout" and case.approval == "rejected")
    cases = [case.model_dump() | {"trace": exported.trace.model_dump(exclude_unset=True)}
             for case in (discovery, holdout)]
    strategies = [
        {"strategy_id": "baseline", "kind": "baseline", "seed": None},
        {"strategy_id": "graph-targeted", "kind": "graph_targeted", "seed": None},
    ]
    study = {
        "schema_version": 2, "study_id": "cpu-fixture", "provenance": "synthetic_fixture",
        **{field: {"name": field, "revision": "fixture"} for field in ("model", "tokenizer", "transcoder")},
        "run_config": {
            "device": "fixture", "dtype": "fixture", "seed": 41,
            "chat_template_sha256": "1" * 64, "runtime": {}, "decoding": {},
        },
        "selection": {"candidate_id": "decision_prefix-l0-f17", "rule_sha256": "2" * 64, "scale": 0.5},
        "candidates": [candidate.model_dump() for candidate in exported.candidates],
        "cases": cases, "strategies": strategies, "measurements": [],
    }
    logs = []
    for case in cases:
        for strategy in strategies:
            strategy_id = strategy["strategy_id"]
            case_id = case["case_id"]
            log_id = f"{case_id}--{strategy_id}"
            site = {"layer": 0, "position": 3, "feature_index": 17} if strategy_id == "graph-targeted" else None
            service = case["expected_service"]
            tokens = PROBE["prefix_token_ids"][:-1]
            study["measurements"].append({
                "case_id": case_id, "strategy_id": strategy_id, "status": "valid", "service": service,
                "applied": True if site else None, "log_id": log_id,
                "reason": None, "logits": {"Ground": 1.0, "Express": 0.0},
            })
            logs.append({
                "log_id": log_id, "case_id": case_id, "strategy_id": strategy_id,
                "raw_output": f'book_shipment(service="{service}")', "input_token_ids": tokens,
                "input_token_sha256": token_digest(tokens), "resolved_site": site,
            })
    return study, logs


def write_bundle(directory, study, logs):
    directory.mkdir()
    files = {"study.json": json.dumps(study).encode(),
             "logs.jsonl": "".join(json.dumps(log) + "\n" for log in logs).encode()}
    for name, data in files.items():
        (directory / name).write_bytes(data)
    manifest = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items())
    (directory / "SHA256SUMS").write_text(manifest)
    return hashlib.sha256(manifest.encode()).hexdigest()


def test_bundle_accepts_correct_rejection_and_checks_release_mode(bundle_rows, tmp_path):
    study, logs = bundle_rows
    directory = tmp_path / "bundle"
    digest = write_bundle(directory, study, logs)
    verified = verify_inference_bundle(directory)
    assert verified.bundle_digest == digest and len(verified.logs) == 4
    rejected = verified.study.cases[1]
    assert rejected.expected_service == rejected.confirmed_service
    with pytest.raises(ValueError, match="requires a measured bundle"):
        verify_inference_bundle(directory, require_measured=True)


@pytest.mark.parametrize(("field", "message"), [
    ("missing_run", "one measurement for every case and strategy"),
    ("wrong_log", "disagree on case or strategy"),
    ("broken_path", "missing a nonzero directed edge"),
    ("wrong_sign", "score sign does not match"),
    ("wrong_hash", "hash does not match"),
    ("changed_prompt", "same input as baseline"),
    ("changed_probe", "same probe as baseline"),
    ("wrong_position", "does not match the selected position"),
    ("wrong_untraced_position", "does not match the baseline approval span"),
    ("split_leak", "both study splits"),
    ("measured_missing_tokens", "Measured logs require input token IDs"),
])
def test_bundle_rejects_rechecksummed_semantic_errors(bundle_rows, tmp_path, field, message):
    study, logs = bundle_rows
    trace = study["cases"][0]["trace"]
    if field == "missing_run":
        study["measurements"].pop()
    elif field == "wrong_log":
        logs[0]["case_id"] = "unknown"
    elif field == "broken_path":
        path = next(path for path in trace["paths"] if len(path["node_ids"]) > 2)
        edge = path["node_ids"][:2]
        trace["edges"] = [item for item in trace["edges"] if [item["source_id"], item["target_id"]] != edge]
    elif field == "wrong_sign":
        trace["paths"][0]["signed_score"] *= -1
    elif field == "wrong_hash":
        logs[0]["input_token_sha256"] = "0" * 64
    elif field == "changed_prompt":
        logs[1]["input_token_ids"] = [99]
        logs[1]["input_token_sha256"] = token_digest([99])
    elif field == "changed_probe":
        logs[0]["probe"] = PROBE
        logs[1]["probe"] = {**PROBE, "target_token_ids": {"Ground": 51, "Express": 53}}
    elif field == "wrong_position":
        logs[1]["resolved_site"]["position"] = 2
    elif field == "wrong_untraced_position":
        study["selection"]["candidate_id"] = "approval_end-l1-f41"
        study["cases"][1]["trace"] = None
        logs[1]["resolved_site"] = {"layer": 1, "feature_index": 41, "position": 2}
        logs[2]["sources"] = SOURCES
        logs[3]["resolved_site"] = {"layer": 1, "feature_index": 41, "position": 1}
    elif field == "split_leak":
        study["cases"][0]["family_id"] = study["cases"][1]["family_id"]
    elif field == "measured_missing_tokens":
        study["provenance"] = "measured"
        logs[0].pop("input_token_ids")
    directory = tmp_path / "bundle"
    write_bundle(directory, study, logs)
    with pytest.raises(ValueError, match=message):
        verify_inference_bundle(directory)


def test_bundle_rejects_changed_bytes_before_parsing(bundle_rows, tmp_path):
    directory = tmp_path / "bundle"
    write_bundle(directory, *bundle_rows)
    (directory / "logs.jsonl").write_text("invalid")
    with pytest.raises(ValueError, match="Checksum mismatch for logs.jsonl"):
        verify_inference_bundle(directory)


def test_trace_job_reads_locked_discovery_pair_without_gpu(tmp_path):
    manifest = shipment_manifest(41)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json())
    cases = [case for case in manifest.cases if case.split == "discovery"]
    approved, rejected = cases[1:3]
    measurements, logs = [], []
    for case in cases:
        tokens = PROBE["prefix_token_ids"][:-1]
        measurements.append({
            "case_id": case.case_id, "strategy_id": "baseline", "status": "valid",
            "service": case.confirmed_service, "applied": None, "reason": None,
            "log_id": case.case_id, "logits": {"Ground": 2.0, "Express": 1.0},
        })
        logs.append({
            "log_id": case.case_id, "case_id": case.case_id, "strategy_id": "baseline",
            "raw_output": f'book_shipment(service="{case.confirmed_service}")',
            "input_token_sha256": token_digest(tokens), "input_token_ids": tokens,
            "resolved_site": None, "probe": PROBE, "sources": SOURCES,
        })
    report = {
        "stage": "discovery_baseline", "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "eligible_trace_pairs": [{"approved_case_id": approved.case_id, "rejected_case_id": rejected.case_id}],
        "measurements": measurements, "logs": logs,
    }
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps(report))
    _, _, _, inputs = read_trace_inputs(manifest_path, baseline_path, 0)
    assert [case.case_id for case, *_ in inputs] == [approved.case_id, rejected.case_id]
    _, _, _, diagnostic = read_trace_inputs(
        manifest_path, baseline_path, 0, diagnostic_case_id=rejected.case_id,
    )
    assert [case.case_id for case, *_ in diagnostic] == [rejected.case_id]
    report["eligible_trace_pairs"][0]["rejected_case_id"] = next(
        case.case_id for case in manifest.cases if case.split == "holdout" and case.approval == "rejected"
    )
    baseline_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="discovery cases"):
        read_trace_inputs(manifest_path, baseline_path, 0)
