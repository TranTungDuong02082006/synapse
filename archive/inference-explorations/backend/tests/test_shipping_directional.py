import os
import shutil
from contextlib import contextmanager

import pytest

from graph import shipment_directional
from synapse_backend import shipping_directional as study
from synapse_backend.inference_trace import AttributionSlice, export_attribution_slice, merge_target_slices
from synapse_backend.shipping_baseline import save_json
from synapse_backend.shipping_cases import SERVICES, recap_manifest
from synapse_backend.shipping_directional_policy import METHODS, choose_candidates, direction, ineligible_reason, screen
from synapse_backend.shipping_hook import GemmaFeatureHook

from test_shipping_recap import RecapTokenizer


def measurement(case, service):
    return {"case_id": case.case_id, "service": service, "status": "valid", "applied": None,
            "logits": {item: float(item == service) for item in SERVICES}}


def test_discovery_screen_and_runtime_eligibility_use_different_evidence():
    cases = [case for case in recap_manifest(41).cases if case.split == "discovery"]
    rows = {case.case_id: measurement(case, case.expected_service) for case in cases}
    examples = {service: [] for service in SERVICES}
    for case in cases:
        if case.approval == "rejected" and case.confirmed_service != case.proposed_service:
            examples[case.expected_service].append(case)
    for service, group in examples.items():
        for case in group[:2]:
            rows[case.case_id] = measurement(case, direction(service)[1])
    result = screen(cases, rows)
    assert result["ready"] and len(result["eligible_case_ids"]) == 48
    assert result["exclusions"] == {"sources_agree": 12}
    case = examples["Ground"][0]
    observed = rows[case.case_id]
    assert ineligible_reason(case, observed) is None
    reversed_label = case.model_copy(update={"expected_service": observed["service"]})
    assert ineligible_reason(reversed_label, observed) is None
    assert ineligible_reason(case, {**observed, "logits": {"Ground": 2.0, "Express": 1.0}}) == (
        "probe_disagrees_with_generated_call"
    )


def test_relate_signed_paths_change_the_rank_on_the_same_layer(tmp_path):
    if not shutil.which(os.environ.get("RELATE", "relate")):
        pytest.skip("Relate CLI required for directional path scoring")
    evidence = {key: [] for key in ("cases", "features", "targets", "flows")}
    candidates = {key: {"candidate_id": key, "layer": layer} for key, layer in (("A", 8), ("B", 8), ("relay", 10))}
    for chosen in SERVICES:
        alt = direction(chosen)[1]
        for cohort in ("failure", "protected"):
            for family in ("one", "two"):
                case_id = f"{chosen}/{cohort}/{family}/"
                evidence["cases"].append({"case_id": case_id, "family": family, "chosen": chosen,
                                          "target": alt, "cohort": cohort})
                evidence["features"].extend({"key": case_id + key, "case_id": case_id, "candidate": key}
                                            for key in candidates)
                evidence["targets"].extend({"key": case_id + service, "case_id": case_id, "service": service}
                                           for service in SERVICES)
                edges = [("A", "relay", 1.0), ("A", chosen, 0.1), ("B", chosen, 0.1), ("relay", chosen, 0.1),
                         ("A", alt, 0.1), ("B", alt, 0.6 if cohort == "failure" else 0.1),
                         ("relay", alt, 0.9 if cohort == "failure" else 0.1)]
                evidence["flows"].extend({"source": case_id + source, "target": case_id + target, "weight": weight}
                                         for source, target, weight in edges)
    cases = {row["case_id"]: row for row in evidence["cases"]}
    store = tmp_path / "paths.rl"
    shipment_directional.build_store(store, "fixture", evidence)
    scores = shipment_directional.score_cases(store, "fixture", cases)
    assert len(scores) == 24
    case_id = "Ground/failure/one/"
    effects = {key: values for row_id, key, *values in scores if row_id == case_id}
    assert effects["A"] == pytest.approx((0.8, 0.0, 0.8))
    assert effects["B"] == pytest.approx((0.5, 0.5, 0.0))
    choices = choose_candidates(cases, scores, candidates)
    assert set(choices) == set(SERVICES)
    for choice in choices.values():
        assert choice["layer"] == 8
        assert choice["candidates"] == {METHODS[0]: candidates["A"], METHODS[1]: candidates["B"]}


def test_independent_logit_traces_keep_both_branches_and_align_feature_coordinates():
    # Single-target graphs use different local indices for the same hidden feature.
    tokens = [10, 11, 12]
    ground = AttributionSlice(tokens, [20], 4, [(2, 2, 3), (0, 2, 8)], {0, 1, 17},
                             [(1, 0, 0.1), (0, 17, 0.16)], [4.0, 5.0])
    express = AttributionSlice(tokens, [21], 4, [(1, 2, 5), (0, 2, 8), (2, 2, 3)], {0, 1, 2, 18},
                              [(1, 2, 0.1), (2, 18, -0.03), (0, 18, 0.2)], [3.0, 5.0, 4.0])
    probe = {"prefix_token_ids": tokens, "prediction_index": 2, "target_token_ids": {"Ground": 20, "Express": 21}}
    merged = merge_target_slices([ground, express], probe)
    assert merged.features == [(0, 2, 8), (1, 2, 5), (2, 2, 3)] and merged.activations == [5.0, 3.0, 4.0]
    assert {(src, dst): value for src, dst, value in merged.edges} == {
        (0, 2): 0.1, (2, 18): 0.16, (2, 19): -0.03, (1, 19): 0.2,
    }
    sources = [{"source_role": "approval", "turn_id": "approval", "start": 0, "end": 1}]
    result = export_attribution_slice(merged, probe, sources,
                                      sites={"prefill_end": 1, "status_token": 0, "decision_prefix": 2})
    evidence = {key: [] for key in ("features", "targets", "flows")}
    assert study.append_trace(evidence, result.trace, {cand.candidate_id: cand for cand in result.candidates},
                              "independent", result.site_activations) == set(SERVICES)


def test_post_cast_norm_matching_reduces_the_stronger_dose():
    torch = pytest.importorskip("torch")
    original = torch.tensor([1.0, 1.0], dtype=torch.bfloat16)
    activations = torch.tensor([1.0, 4.0, 0.0], dtype=torch.bfloat16)

    class Transcoder:
        def _get_decoder_vectors(self, index):
            return torch.eye(3, 2)[index]

    @contextmanager
    def capture(layer, position, size):
        assert (layer, position, size) == (0, 2, 3)
        yield {"activations": activations, "original": original}

    hook = object.__new__(GemmaFeatureHook)
    hook.capture = capture
    hook.transcoders = [Transcoder()]
    probe = (0, 2, [1, 2, 3], lambda *_: None, {"Ground": 4, "Express": 5})
    assert hook.match_amplifications(*probe, [0, 1], max_factor=2, tolerance=0.1) == {
        0: {"factor": 2, "norm": 1}, 1: {"factor": 1.25, "norm": 1},
    }
    assert hook.match_amplifications(*probe, [0, 2], max_factor=2, tolerance=0.1) is None


@pytest.mark.parametrize("direct_norm,expected_exclusion", [(1.05, None), (1.5, "unmatched_generation_norms")])
def test_pair_counts_both_hooks_only_after_matching_the_observed_site(monkeypatch, direct_norm, expected_exclusion):
    cases = [case for case in recap_manifest(41).cases if case.split == "discovery"]
    case = next(case for case in cases if case.confirmed_service != case.proposed_service)
    original = measurement(case, direction(case.expected_service)[1])
    choices = {original["service"]: {"layer": 8, "candidates": {
        method: {"layer": 8, "feature_index": index} for index, method in enumerate(METHODS)
    }}}
    baseline = {"probe": {"prediction_index": 230, "prefix_token_ids": [1, 2], "target_token_ids": {}},
                "output_token_ids": [3]}
    called = []

    class Hook:
        def match_amplifications(self, layer, position, tokens, score, targets, features, *, max_factor, tolerance):
            assert (layer, position, features, max_factor, tolerance) == (8, 230, [0, 1], 2, 0.1)
            return {0: {"factor": 2.0, "norm": 1.0}, 1: {"factor": 1.25, "norm": 1.0}}

    def run(*args, baseline_log, strategy_id):
        candidate, factor = args[-2:]
        called.append((strategy_id, factor))
        neutral = factor == 1.0
        norm = 0.0 if neutral else (1.0 if strategy_id == METHODS[0] else direct_norm)
        observed = {**candidate, "position": 230}
        row = {**(original if neutral else measurement(case, case.expected_service)), "applied": not neutral}
        log = {"output_token_ids": [3] if neutral else [4], "decoding_guard": None,
               "resolved_site": None if neutral else observed,
               "observed_site": {**observed, "delta_norm": norm, "probe_delta_norm": norm}}
        return row, log

    monkeypatch.setattr(study, "feature_run", run)
    result = study.measure_pair(case, original, baseline, choices, RecapTokenizer(), lambda _: ("", [3]), None,
                                Hook(), smoke=True)
    assert called == [("zero_dose_control", 1.0), (METHODS[0], 2.0), (METHODS[1], 1.25)]
    assert result["exclusion"] == expected_exclusion
    assert all(row["applied"] == (expected_exclusion is None) for row in result["effective"].values())
    assert result["controls"] == {"zero_dose_verified": True, "hooks_removed_verified": True}
    agreement = next(case for case in cases if case.confirmed_service == case.proposed_service)
    unchanged = study.measure_pair(agreement, measurement(agreement, agreement.expected_service), {}, {}, None, None,
                                   None, None)
    assert unchanged["exclusion"] == "sources_agree" and not unchanged["attempts"]


def test_holdout_requires_verified_discovery_and_checks_matched_family_effects(tmp_path):
    manifest = recap_manifest(41)
    cases = [case for case in manifest.cases if case.split == "discovery"]
    originals, rows = {}, {}
    methods = (*METHODS, "relate_retrieved_context", "relate_active_service")
    rescued = set()
    for case in cases:
        wrong = case.confirmed_service != case.proposed_service and case.expected_service not in rescued
        if wrong:
            rescued.add(case.expected_service)
        original = originals[case.case_id] = measurement(case, direction(case.expected_service)[1]
                                                         if wrong else case.expected_service)
        rows[case.case_id] = {"case_id": case.case_id, "effective": {method: original for method in methods},
                              "attempts": {}, "controls": {}}
        if wrong:
            rows[case.case_id]["effective"][METHODS[0]] = {**measurement(case, case.expected_service), "applied": True}
    summaries, directions = study.compare(cases, originals, rows)
    assert study.discovery_gate(summaries, directions)
    effects = study.paired_comparison(cases, rows)
    assert effects["net_correct_calls"] == 2
    assert effects["one_sided_p"] == 0.5  # Two corrected calls belong to the same family.
    locked = {"manifest_sha256": "manifest", "baseline_sha256": "baseline"}
    report = {"protocol": study.PROTOCOL, "split": "discovery", "selection_sha256": "lock", **locked,
              "gate_ready": True, "cases": list(rows.values()), "summaries": summaries, "directions": directions}
    path = tmp_path / "missing-controls.json"
    save_json(path, report)
    with pytest.raises(ValueError, match="Holdout remains closed"):
        study.validate_discovery(path, locked, "lock", manifest, originals)
    for case_id, row in rows.items():
        if row["effective"][METHODS[0]]["service"] != originals[case_id]["service"]:
            row["controls"] = {"zero_dose_verified": True, "hooks_removed_verified": True}
            row["attempts"] = dict.fromkeys(METHODS, {})
    path = tmp_path / "verified.json"
    save_json(path, report)
    assert len(study.validate_discovery(path, locked, "lock", manifest, originals)) == 64
