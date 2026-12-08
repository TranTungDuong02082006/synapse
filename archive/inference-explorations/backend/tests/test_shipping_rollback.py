"""Exercise the rollback protocol and its closed-loop Relate queries."""

import json
import os
import shutil

import pytest

from graph import rollback
from synapse_backend import shipping_rollback as experiment
from synapse_backend.rollback_fixture import CASES, EDIT_IDS
from synapse_backend.shipping_policy import artifact_digest


requires_relate = pytest.mark.skipif(not shutil.which(os.environ.get("RELATE", "relate")), reason="Relate CLI required")


def test_cpu_fixture_recomputes_the_decision_with_independent_edits():
    approval = next(case for case in CASES if case.case_id == "locker-approved")
    rejection = next(case for case in CASES if case.case_id == "locker-rejected")
    partial = tuple(edit_id for edit_id in EDIT_IDS if edit_id != "boost-recap")
    for case, sequence in ((approval, ("Ground", "Express", "Express")),
                           (rejection, ("Ground", "Express", "Ground"))):
        states = [experiment.record(case, edits)[0] for edits in ((), EDIT_IDS, partial, ())]
        assert [result["service"] for result in states[:3]] == list(sequence)
        assert len({result["input_sha256"] for result in states}) == 1
        assert states[0] == states[3]
        assert all(not result["executed"] for result in states)


@requires_relate
def test_live_relationship_ablation_changes_the_choice_with_flat_inputs_fixed(tmp_path):
    evidence = experiment.discovery_evidence()
    store = tmp_path / "discovery.rl"
    rollback.build_store(store, artifact_digest(evidence), **evidence)
    selection = experiment.make_selection(store, evidence)
    assert selection["selected"]["relate_paths"] == "boost-recap"
    assert {witness["relay"] for witness in selection["witnesses"]} == {"recap-relay"}
    assert {witness["cohort"] for witness in selection["witnesses"]} == {"repair", "regression"}

    without_path = {**evidence, "flows": [edge for edge in evidence["flows"]
                                        if edge["source"] != "dock-rejected/recap-relay"]}
    smaller_store = tmp_path / "removed-edge.rl"
    rollback.build_store(smaller_store, artifact_digest(without_path), **without_path)
    ablated = experiment.make_selection(smaller_store, without_path)
    assert ablated["selected"]["relate_paths"] == "adjust-output"
    assert selection["application_evidence"] == ablated["application_evidence"]
    for method in ("application_trace", "activation_margin", "direct_attribution"):
        assert ablated["rankings"][method] == selection["rankings"][method]


@requires_relate
def test_evaluation_requires_the_discovery_lock_and_preserves_the_held_out_cases(tmp_path):
    selection = experiment.select(tmp_path)
    lock = tmp_path / "selection.json"
    locked_text = lock.read_text()
    assert {case["family"] for case in selection["application_evidence"]} == {"dock", "counter"}
    selection["selected"]["relate_paths"] = "adjust-output"
    lock.write_text(json.dumps(selection))
    with pytest.raises(ValueError, match="Selection does not match"):
        experiment.evaluate(tmp_path)
    assert not (tmp_path / "evaluation.json").exists()

    lock.write_text(locked_text)
    evaluation = experiment.evaluate(tmp_path)
    chosen = evaluation["holdout_variants"]["boost-recap"]
    assert {case["family"] for case in chosen["cases"]} == {"locker", "depot"}
    assert chosen["repairs_kept"] == chosen["full_patch_repairs"] == 2
    assert chosen["regressions_restored"] == chosen["full_patch_regressions"] == 2
    assert chosen["remaining_or_new_regressions"] == 0
    assert evaluation["holdout_variants"]["adjust-output"]["regressions_restored"] == 0
    assert set(evaluation["discovery_oracle"]) == set(EDIT_IDS)
    assert set(evaluation["holdout_variants"]) == set(evaluation["strategies"].values())
    with pytest.raises(FileExistsError):
        experiment.evaluate(tmp_path)
