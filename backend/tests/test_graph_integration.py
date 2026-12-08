import hashlib
import json
import os
from pathlib import Path
import shutil

import pytest
from fastapi.testclient import TestClient

from graph.audit import shared_features
from graph.ingest import ingest
from graph.relate import query
from synapse_backend.api import create_app

BACKEND = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not shutil.which(os.environ.get("RELATE", "relate")), reason="Relate CLI is not installed"
)


@pytest.fixture(autouse=True)
def use_legacy_cli_store(monkeypatch):
    monkeypatch.setenv("SYNAPSE_STORE_FORMAT", "legacy")


def test_measured_pilot_serves_debugger_and_path(tmp_path, monkeypatch):
    store = tmp_path / "atlas.rl"
    artifact = BACKEND / "artifacts" / "pilot"
    assert ingest(artifact, store) == "synapse-update-pilot"
    assert ingest(artifact, store) == "synapse-update-pilot"
    assert query(store, "MATCH ()-[r:ATTR]->() RETURN count(r)") == [[24304]]
    monkeypatch.setenv("SYNAPSE_STORE_PATH", str(store))
    monkeypatch.setenv("SYNAPSE_DATASET_ID", "synapse-update-pilot")

    with TestClient(create_app()) as api:
        intro = api.get("/").text
        assert "Find the turn" in intro
        assert 'type="module" src="/intro.js"' in intro
        assert 'href="/debug.html"' in intro
        assert 'href="/debug.html#debugger?case=' in intro
        assert '<iframe id="workspace-preview" src="/debug.html"' in intro
        debugger = api.get("/debug.html")
        assert debugger.status_code == 200
        assert "Earlier prototype" not in debugger.text and "/timeline.html" not in debugger.text
        assert api.get("/debug.js").status_code == 200
        assert api.get("/intro.js").status_code == 200
        assert api.get("/intro-scene.js").status_code == 200
        assert 'href="/debug.html#try"' in api.get("/analyze.html").text
        assert 'href="/correction.html"' in debugger.text
        correction = api.get("/correction.html")
        assert correction.status_code == 200 and "/timeline.html" not in correction.text
        design_system = api.get("/design-system.html")
        assert design_system.status_code == 200 and 'href="/debug.html"' in design_system.text
        assert "javascript" in api.get("/correction-model.mjs").headers["content-type"]
        for path in ("/timeline.html", "/app.js", "/styles.css"):
            assert api.get(path).status_code == 404
        assert api.get("/healthz").json()["dataset_id"] == "synapse-update-pilot"
        assert api.get("/api/v1/cases").json()[0]["case_id"] == "update-0"
        detail = api.get("/api/v1/cases/update-0").json()
        revised = next(path for path in detail["paths"] if path["fact"] == "new")
        assert revised["nodes"][0]["kind"] == "embedding"
        assert revised["nodes"][-1]["kind"] == "logit"
        assert query(store, """
            MATCH (p:TracePath {fact: 'new'})-[i:PATH_STEP]->(s)-[r:ATTR]->(t)<-[j:PATH_STEP]-(p)
            WHERE j.position = i.position + 1 AND r.weight = j.incoming_weight
            RETURN count(r)
        """) == [[len(revised["edges"])]]
        feature = next(node["feature_id"] for node in revised["nodes"] if node["feature_id"])
        assert api.get(f"/api/v1/cases/update-0/features/{feature}/related").json() == []
        assert detail["evidence"] == []


def test_related_feature_matches_both_fixture_paths(tmp_path, monkeypatch):
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    dataset = (BACKEND / "contracts" / "dataset-v1.example.json").read_bytes()
    fixture = json.loads(dataset)
    evidence = [item for case in fixture["cases"] for item in case["evidence"]]
    measurements = json.dumps({
        "seed": fixture["seed"], "model_revision": fixture["model"]["revision"], "knockouts": evidence,
    }).encode()
    files = {"dataset-v1.json": dataset, "measurements.json": measurements}
    for name, data in files.items():
        (artifact / name).write_bytes(data)
    (artifact / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items()
    ))
    store = tmp_path / "fixture.rl"
    assert ingest(artifact, store) == fixture["dataset_id"]
    assert shared_features(store) == [["update-0", "update-1", "feature-fixture-1-0"]]
    monkeypatch.setenv("SYNAPSE_STORE_PATH", str(store))
    monkeypatch.setenv("SYNAPSE_DATASET_ID", fixture["dataset_id"])

    with TestClient(create_app()) as api:
        response = api.get("/api/v1/cases/update-0/features/feature-fixture-1-0/related")
        assert response.status_code == 200
        assert [case["case_id"] for case in response.json()] == ["update-1"]
        assert api.get("/api/v1/cases/update-0").json()["evidence"][0]["delta"] == 2


def test_bad_checksum_creates_no_store(tmp_path):
    artifact = tmp_path / "invalid"
    shutil.copytree(BACKEND / "artifacts" / "pilot", artifact)
    (artifact / "measurements.json").write_text("{}")
    store = tmp_path / "invalid.rl"
    with pytest.raises(ValueError, match="Checksum mismatch"):
        ingest(artifact, store)
    assert not store.exists()


def test_measured_delay_pair_serves_knockout_without_invented_cross_case_match(tmp_path, monkeypatch):
    store = tmp_path / "delay.rl"
    assert ingest(BACKEND / "artifacts" / "delay", store) == "synapse-update-delay-v1"
    monkeypatch.setenv("SYNAPSE_STORE_PATH", str(store))
    monkeypatch.setenv("SYNAPSE_DATASET_ID", "synapse-update-delay-v1")
    with TestClient(create_app()) as api:
        stale = api.get("/api/v1/cases/update-16").json()
        correct = api.get("/api/v1/cases/update-20").json()
        assert stale["actual_answer"] == "Purple" and stale["expected_answer"] == "blue"
        assert stale["evidence"][0]["delta"] == pytest.approx(2.2542572021484375)
        assert correct["correct"] and correct["evidence"] == []
    assert shared_features(store) == []


def test_expanded_release_links_stale_case_to_correct_case(tmp_path, monkeypatch):
    store = tmp_path / "release.rl"
    dataset_id = ingest(BACKEND / "artifacts" / "delay-expanded", store)
    assert dataset_id == "synapse-update-delay-expanded-v1"
    monkeypatch.setenv("SYNAPSE_STORE_PATH", str(store))
    monkeypatch.setenv("SYNAPSE_DATASET_ID", dataset_id)
    feature = "f-f8694dec9d749c36-0-4532"
    assert ["update-16", "update-68", feature] in shared_features(store)

    with TestClient(create_app()) as api:
        assert len(api.get("/api/v1/cases").json()) == 8
        stale = api.get("/api/v1/cases/update-16").json()
        response = api.get(f"/api/v1/cases/update-16/features/{feature}/related")
        assert response.status_code == 200
        assert any(case["case_id"] == "update-68" and case["correct"] for case in response.json())
        assert stale["evidence"][0]["delta"] == pytest.approx(2.2542572021484375)
        circuit_url = "/api/v1/cases/update-16/circuit"
        circuit_response = api.get(circuit_url)
        assert circuit_response.status_code == 200
        circuit = circuit_response.json()
        assert circuit["total_nodes"] == 471
        assert circuit["total_edges"] == 27739
        assert 24 < len(circuit["nodes"]) <= 64
        assert 42 < len(circuit["edges"]) <= 128
        measured = load_measured_edges("update-16")
        nodes = {node["id"]: node for node in circuit["nodes"]}
        junction = circuit["junction_id"]
        incoming = [edge for edge in circuit["edges"] if edge["target_id"] == junction]
        assert len({nodes[edge["source_id"]]["turn_index"] for edge in incoming
                    if nodes[edge["source_id"]]["kind"] == "embedding"}) >= 2
        for edge in circuit["edges"]:
            assert edge["weight"] == measured[edge["source_id"], edge["target_id"]]
        response = api.get(circuit_url, params={"density": "expanded"})
        assert response.status_code == 200
        expanded = response.json()
        assert expanded["density"] == "expanded"
        assert len(circuit["nodes"]) < len(expanded["nodes"]) <= 120
        assert len(circuit["edges"]) < len(expanded["edges"]) <= 280
        assert {edge["id"] for edge in circuit["edges"]} < {edge["id"] for edge in expanded["edges"]}
        expanded_nodes = {node["id"]: node for node in expanded["nodes"]}
        words = {node["position"]: node for node in expanded["nodes"] if node["kind"] == "embedding"}
        assert [words[index]["token_text"].strip() for index in (6, 7, 8)] == ["color", "is", "purple"]
        assert words[8]["anchor"]["phrase"] == "My favorite color is purple."
        assert {node["anchor"]["phrase"] for node in expanded["nodes"] if node["feature_index"] == 1711} == {
            "What is my current favorite color?", "Reply with one color only.",
        }
        edge = next(edge for edge in expanded["edges"] if edge["id"] == "circuit-edge:n190:n3253")
        assert edge["weight"] < 0 and expanded_nodes[edge["target_id"]]["token_text"] == "Purple"
        assert expanded["path_nodes"][words[8]["id"]]["anchor"] == words[8]["anchor"]
        for edge in expanded["edges"]:
            assert edge["weight"] == measured[edge["source_id"], edge["target_id"]]
        focused = api.get(circuit_url, params={"focus": junction})
        assert focused.status_code == 200 and focused.json()["focus_id"] == junction
        assert api.get(circuit_url, params={"focus": "not-a-node"}).status_code == 404


def load_measured_edges(case_id):
    dataset = json.loads((BACKEND / "artifacts/delay-expanded/dataset-v1.json").read_text())
    case = next(case for case in dataset["cases"] if case["case_id"] == case_id)
    return {(edge["source_id"], edge["target_id"]): edge["weight"] for edge in case["edges"]}


def test_debugger_serves_the_3d_viewer_it_imports():
    """debug.html's import map and the 3D adapter must point at files the server really serves."""
    from pathlib import Path
    web = Path(__file__).resolve().parents[2] / "web"
    page = (web / "debug.html").read_text()
    assert '"three":"/vendor/three/build/three.module.min.js"' in page
    for name in ("vendor/three/build/three.module.min.js", "vendor/three/build/three.core.min.js", "ctx-space.mjs",
                 "attribution-space.mjs", "spatial-layout.mjs", "ctx-graph.mjs", "ctx-scene.mjs", "circuit-layout.mjs",
                 "tesseract-logo.mjs", "tesseract-logo.css", "fix-kit.mjs"):
        assert (web / name).is_file(), name
