import json
import os
import shutil
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from graph import ravel_rollback as graph
from synapse_backend import ravel_rollback as study
from synapse_backend.api import create_app
from synapse_backend.shipping_policy import artifact_digest


LAYERS = (8, 16, 24)
COMPONENTS = [{"layer": layer, "feature": layer + 1} for layer in LAYERS]


def test_test_replays_each_locked_removal_once(monkeypatch):
    metadata = {"model": {"name": "test-model"}, "max_pytorch_gpu_mib": 123}
    choices = dict(zip(study.METHODS, (16, 16, 16, 8), strict=True))
    selection = {"selected": {"Country": {"choices": choices, "components": COMPONENTS}},
                 "excluded": {"Language": "no regression"}, "metadata": metadata}
    runtime = SimpleNamespace(metadata={**metadata, "max_pytorch_gpu_mib": 321})
    manifest = {"mode": "test", "examples": {"test": {"Country": ["test-case"], "Language": []}}}
    observed = []

    def measure(selected_runtime, pairs, target, components, *, removals):
        observed.append((selected_runtime, pairs, target, components, removals))
        base = {"repairs_retained": 2, "full_repairs": 2, "regressions_restored": 0, "full_regressions": 2,
                "new_collateral_vs_full": 0}
        return {"summary": {"drop-layer-8": {**base, "regressions_restored": 2}, "drop-layer-16": base}}

    monkeypatch.setattr(study, "measure", measure)
    result = study.evaluate_selection(runtime, manifest, selection)
    assert observed == [(runtime, ["test-case"], "Country", COMPONENTS, [8, 16])]
    assert result["unique_removal_runs"] == 2
    assert result["available_patches"] == 2
    assert result["comparison"]["relate_application"]["outcome"] == "synapse_ahead"
    assert result["selection_sha256"] == artifact_digest(selection)
    with pytest.raises(ValueError, match="test split"):
        study.evaluate_selection(runtime, {**manifest, "mode": "validation"}, selection)
    changed_runtime = SimpleNamespace(metadata={"model": {"name": "different"}})
    with pytest.raises(ValueError, match="runtime differs"):
        study.evaluate_selection(changed_runtime, manifest, selection)


def test_selection_stops_before_model_and_test_without_a_usable_removal(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(study, "validation_reports", lambda *_: ({}, {}, {
        "Country": (COMPONENTS, {"full": {"usable_rollback": False}}, []),
    }))

    def must_not_run(*_args):
        pytest.fail("Gate must stop before loading the model or opening the test split")

    monkeypatch.setattr(study, "GemmaRavelRuntime", must_not_run)
    monkeypatch.setattr(study, "build_test_manifest", must_not_run)
    output = tmp_path / "study"
    monkeypatch.setattr("sys.argv", ["rollback", "select", "--archive", "archive", "--validation", "val",
                                    "--manifest", "manifest", "--checkpoint", "model", "--output-dir", str(output)])
    with pytest.raises(SystemExit) as caught:
        study.main()
    assert caught.value.code == 1
    assert "No usable rollback was measured on validation" in capsys.readouterr().err
    assert not output.exists()


def test_report_endpoint_displays_locked_state_and_rejects_a_different_evaluation(monkeypatch, tmp_path):
    monkeypatch.delenv("SYNAPSE_ROLLBACK_DIR", raising=False)
    client = TestClient(create_app())
    assert client.get("/api/v2/rollback").status_code == 503
    monkeypatch.setenv("SYNAPSE_ROLLBACK_DIR", str(tmp_path))
    selection = {"protocol": study.PROTOCOL, "selection_split": "validation", "excluded": {"Language": "no regression"},
                 "metadata": {"model": {"name": "test-model"}}, "selected": {"Country": {
                     "components": COMPONENTS, "choices": dict.fromkeys(study.METHODS, 8), "witnesses": []}}}
    (tmp_path / "selection.json").write_text(json.dumps(selection))
    result = client.get("/api/v2/rollback").json()
    assert result["split"] is None
    assert result["patches"][0]["choices"]["synapse_paths"] == "Layer 8 · Feature 9"
    assert result["patches"][0]["scores"] is None
    (tmp_path / "evaluation.json").write_text(json.dumps({"source": "measured_ravel", "split": "test",
                                                          "selection_sha256": "different"}))
    assert client.get("/api/v2/rollback").status_code == 503
    case = {"attribute": "Language", "base_entity": "London", "metric": "isolation", "baseline_known": True,
            "runs": {"base": {"output": "English", "correct": True}, "full": {"output": "French", "correct": False},
                     "drop-layer-8": {"output": "English", "correct": True}}}
    measured = {"source": "measured_ravel", "split": "test", "selection_sha256": artifact_digest(selection),
                "results": {"Country": {"choices": selection["selected"]["Country"]["choices"], "report": {
                    "components": COMPONENTS, "cases": [case], "summary": {"drop-layer-8": {"regressions_restored": 1}}}}}}
    (tmp_path / "evaluation.json").write_text(json.dumps(measured))
    response = client.get("/api/v2/rollback")
    assert response.status_code == 200
    data = response.json()
    assert data["split"] == "test"
    assert data["patches"][0]["scores"]["synapse_paths"]["regressions_restored"] == 1
    assert data["patches"][0]["cases"] == [{"label": "London · Language", "cohort": "Regression",
                                           "outputs": ["English", "French", "English"]}]


@pytest.mark.skipif(not shutil.which(os.environ.get("RELATE", "relate")), reason="Relate CLI is required")
def test_signed_paths_and_application_use_different_evidence(tmp_path):
    evidence = {key: [] for key in ("behavior", "removals", "probes", "sites", "flows")}
    for key in ("repair", "regression"):
        evidence["behavior"].append({"key": key, "patch": "Country", "cohort": key, "prompt": "Prompt",
                                     "baseline": "Baseline", "full": "Patched"})
        for layer in LAYERS:
            evidence["removals"].append({"key": key, "layer": layer, "correct": key == "repair" or layer == 24,
                                         "output": "Replay"})
        regression = key == "regression"
        study.add_probe(evidence, "Country", key, key, LAYERS,
                        {"margin": 1, "changes": [1, 1, 1], "direct": [-1, -2, -1] if regression else [1, 1, 1],
                         "relays": [(0, 1, 2 if regression else 0), (0, 2, 0), (1, 2, 3 if regression else 0)]})
    digest = artifact_digest(evidence)
    store = tmp_path / "test.rl"
    graph.build_store(store, digest, evidence)
    ranking = graph.read_ranking(store, digest, "Country", LAYERS)
    assert ranking["synapse_paths"][0]["layer"] == 8
    assert ranking["direct_attribution"][0]["layer"] == 16
    assert ranking["relate_application"][0]["layer"] == 24
    paths = graph.read_witnesses(store, "Country", 8)
    assert any(len(path["path"]) == 4 and path["effect"] == -6 for path in paths)
    route = next(edge for edge in evidence["flows"] if edge["source"] == "regression/layer-8"
                 and edge["target"] == "regression/layer-16")
    route["weight"] = 0
    digest = artifact_digest(evidence)
    changed = tmp_path / "changed.rl"
    graph.build_store(changed, digest, evidence)
    rerank = graph.read_ranking(changed, digest, "Country", LAYERS)
    assert rerank["synapse_paths"][0]["layer"] == 16
    assert all(rerank[method] == ranking[method] for method in study.METHODS if method != "synapse_paths")
