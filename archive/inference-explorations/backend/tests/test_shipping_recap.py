"""Tests for the recap discovery gate and the two ranking methods."""

import os
import shutil
from collections import Counter
from types import SimpleNamespace

import pytest

from graph.recap import build_store, explain, ranking
from synapse_backend import shipping_contrast
from synapse_backend.inference_contracts import Candidate
from synapse_backend.shipping_baseline import run_discovery
from synapse_backend.shipping_cases import conflict_pairs, recap_manifest, render_shipment_prompt, verify_prompt_twins
from synapse_backend.shipping_policy import artifact_digest
from synapse_backend.shipping_recap import graph_impact, recap_rescues, rank_controls
from synapse_backend.shipping_trace import recap_trace_case_ids

from test_shipping_baseline import CharacterTokenizer


class RecapTokenizer(CharacterTokenizer):
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        assert [item["role"] for item in messages] == ["user", "assistant", "user", "assistant", "user"]
        return "".join(f"[{item['role']}] {item['content']}\n" for item in messages) + "[model] "


def test_recap_locks_twins_token_positions_and_family_split():
    manifest = recap_manifest(41)
    assert manifest == recap_manifest(41)
    assert len(manifest.cases) == 120
    assert Counter(case.split for case in manifest.cases) == {"discovery": 60, "holdout": 60}
    tokenizer = RecapTokenizer()
    for _, approved, rejected in conflict_pairs(manifest.cases):
        assert approved.turns[3:] == rejected.turns[3:]
        prompts = [render_shipment_prompt(tokenizer, case) for case in (approved, rejected)]
        verify_prompt_twins(*prompts)
        assert all(prompt.text[prompt.status_position] == "d" for prompt in prompts)
        assert all(prompt.text[prompt.recap_service_position] == approved.proposed_service[-1] for prompt in prompts)
        assert prompts[0].sources[-1]["source_role"] == "recap"


def test_recap_screen_gates_bulk_traces_and_requires_both_twins_correct_for_rescue():
    manifest = recap_manifest(41)
    cases = {case.case_id: case for case in manifest.cases if case.split == "discovery"}
    tokenizer = RecapTokenizer()
    lookup = {tuple(render_shipment_prompt(tokenizer, case).input_token_ids): case for case in cases.values()}

    def score(*_):
        return {"Ground": 2.0, "Express": 1.0}

    by_pair = {}
    for _, approved, rejected in conflict_pairs(cases.values()):
        by_pair[rejected.case_id] = approved.case_id
    allowed_errors = set(list(by_pair)[:5])

    def generate(tokens):
        case = lookup[tuple(tokens)]
        service = case.proposed_service if case.case_id in allowed_errors else case.expected_service
        raw = f'book_shipment(service="{service}")'
        return raw, list(map(ord, raw))

    report = run_discovery(manifest, tokenizer, generate, score)
    assert report["recency_gate"]["pair_count"] == 5 and not report["recency_gate"]["ready"]
    indexed = {row["case_id"]: row for row in report["measurements"]}
    assert len(recap_trace_case_ids(cases, indexed, pair_index=0)) == 2
    with pytest.raises(ValueError, match="locked gate"):
        recap_trace_case_ids(cases, indexed, all_recap=True)
    for case_id in cases:
        if case_id in by_pair:
            allowed_errors.add(case_id)
    ready = run_discovery(manifest, tokenizer, generate, score)
    assert ready["recency_gate"]["ready"]
    ready_rows = {row["case_id"]: row for row in ready["measurements"]}
    assert len(recap_trace_case_ids(cases, ready_rows, all_recap=True)) <= 24
    rejected_id, approved_id = next(iter(by_pair.items()))
    fixed = {**ready_rows, rejected_id: {**ready_rows[rejected_id], "service": cases[rejected_id].expected_service}}
    assert list(recap_rescues(cases.values(), ready_rows, fixed).values()) == [cases[rejected_id].family_id]
    fixed[approved_id] = {**fixed[approved_id], "status": "invalid_output", "service": None}
    assert not recap_rescues(cases.values(), ready_rows, fixed)


def test_graph_effect_requires_two_families_and_counts_missing_as_losses():
    manifest = recap_manifest(41)
    all_pairs = list(conflict_pairs(case for case in manifest.cases if case.split == "holdout"))
    _, first, first_rejected = all_pairs[0]
    _, second, second_rejected = next(pair for pair in all_pairs if pair[1].family_id != first.family_id)
    cases = [first, first_rejected, second, second_rejected]
    flat = {case.case_id: {"status": "valid", "service": case.proposed_service} for case in cases}
    graph = {case.case_id: {"status": "valid", "service": case.expected_service} for case in cases}
    outcomes = {"graph-targeted": graph, "flat-targeted": flat}
    summary = graph_impact(cases, flat, outcomes)
    assert summary["graph_minus_flat_rescues"] == 2
    assert summary["meets_pilot_demo_bar"]
    graph[first.case_id] = {"status": "unavailable", "service": None}
    summary = graph_impact(cases, flat, outcomes)
    assert summary["baseline_correct_losses_including_unavailable"]["graph-targeted"] == 1
    assert not summary["meets_pilot_demo_bar"]


def evidence_fixture():
    records = {part: [] for part in ("cases", "sources", "targets", "features", "instances", "paths", "passages")}
    features = {key: Candidate(candidate_id=key, site="prefill_end", layer=0, feature_index=index)
                for index, key in enumerate(("route", "active"))}
    records["features"] = [item.model_dump() for item in features.values()]
    for case_id, family, cohort in (("bad-a", "a", "failure"), ("bad-b", "b", "failure"), ("good-a", "a", "correct")):
        records["cases"].append({"case_id": case_id, "family_id": family, "cohort": cohort, "chosen": "Ground"})
        source, target = f"{case_id}/recap", f"{case_id}/Ground"
        records["sources"].append({"key": source, "role": "recap", "case_id": case_id})
        records["targets"].append({"key": target, "service": "Ground"})
        for key in features:
            instance, path = f"{case_id}/{key}", f"{case_id}/path-{key}"
            score = (1.0 if cohort == "failure" else -1.0) if key == "route" else 0.5
            records["instances"].append({"key": instance, "candidate_id": key, "case_id": case_id, "position": 23})
            records["paths"].append({"key": path, "source": source, "target": target, "score": score, "case_id": case_id})
            records["passages"].append({"path": path, "instance": instance})
    return SimpleNamespace(records=records, candidates=features, margins={"bad-a": 2.0, "bad-b": 1.0},
                           activations={case["case_id"]: {"route": 1.0, "active": 3.0} for case in records["cases"]})


def test_relationship_ablation_changes_relate_rank_and_leaves_flat_control_unchanged(tmp_path):
    if not shutil.which(os.environ.get("RELATE", "relate")):
        pytest.skip("Relate CLI required for graph ranking parity")
    fixture = evidence_fixture()

    def all_rankings(label):
        digest = artifact_digest(fixture.records)
        store = tmp_path / f"{label}.rl"
        build_store(store, fixture.records, digest)
        graph, flat, source, single = rank_controls(
            fixture.records, fixture.activations, fixture.margins, fixture.candidates, "prefill_end",
        )
        assert ranking(store, "prefill_end", digest) == graph
        witnesses = explain(store, "prefill_end", digest, graph[0]["candidate_id"])
        assert sorted({row["case_id"] for row in witnesses if row["cohort"] == "failure"}) == graph[0]["failure_case_ids"]
        assert all(row["score"] > 0 and row["source_role"] == "recap" for row in witnesses)
        assert source == "bad-a"
        return graph[0]["candidate_id"], flat[0]["candidate_id"], single

    assert all_rankings("signed") == ("route", "active", "route")
    for path in fixture.records["paths"]:
        if path["case_id"] == "bad-a" and path["key"].endswith("path-route"):
            path["score"] = -1.0
    assert all_rankings("mutated") == ("active", "active", "active")


def test_direct_contrast_uses_two_measured_edges_at_the_decision_position():
    retained = {
        "targets": [{"node_id": "g", "service": "Ground"}, {"node_id": "e", "service": "Express"}],
        "nodes": [{"node_id": key, "kind": "feature", "position": pos, "candidate_id": key}
                  for key, pos in (("signed", 8), ("missing-express", 8), ("earlier", 7))],
        "edges": [{"source_id": source, "target_id": target, "weight": weight}
                  for source, target, weight in (("signed", "g", -11.75), ("signed", "e", -0.75),
                                                 ("missing-express", "g", -6.0),
                                                 ("earlier", "g", -8.0), ("earlier", "e", 3.0))],
    }
    result = shipping_contrast.direct_contributions(retained, 8, {"signed", "missing-express", "earlier"}, "Ground")
    assert result == {"signed": {"Ground": -11.75, "Express": -0.75}}


def test_contrast_diagnostic_compares_the_same_candidate_pool(monkeypatch, tmp_path):
    if not shutil.which(os.environ.get("RELATE", "relate")):
        pytest.skip("Relate CLI required for signed contrast")
    edges = {"signed": {"Ground": -11.75, "Express": -0.75},
             "active": {"Ground": 2.0, "Express": 3.0}}
    activations = {"signed": 20.0, "active": 400.0, "excluded": 900.0}
    candidates = {key: {"candidate_id": key} for key in edges}
    monkeypatch.setattr(shipping_contrast, "load_evidence",
                        lambda args: (None, None, None, edges, activations, candidates, None, {}))
    args = SimpleNamespace(store=tmp_path / "test.rl", output=tmp_path / "lock.json", factor=2.6)
    shipping_contrast.rank(args)
    lock, _ = shipping_contrast.read_artifact(args.output)
    assert lock["graph"]["candidate_id"] == "signed"
    assert lock["flat"]["candidate_id"] == "active"
    assert lock["factor"] == 2.6


def test_contrast_transfer_excludes_the_calibration_pair_and_holdout():
    manifest = recap_manifest(41)
    _, approved, rejected = next(conflict_pairs(case for case in manifest.cases if case.split == "discovery"))
    calibration = {approved.case_id, rejected.case_id}
    transfer = shipping_contrast.transfer_cases(manifest, calibration)
    assert len(transfer) == 58
    assert all(case.split == "discovery" and case.case_id not in calibration for case in transfer)
