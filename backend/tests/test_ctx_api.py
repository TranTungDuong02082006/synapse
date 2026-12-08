import json
import os
import shutil
from pathlib import Path

import pytest

RELATE = os.environ.get("RELATE") or shutil.which("relate") or str(Path.home() / ".local/bin/relate")
pytestmark = pytest.mark.skipif(not Path(RELATE).is_file(), reason="Relate CLI is not installed")


def turn(idx, role, kind, group, text, synapse, oracle, features=()):
    return {"idx": idx, "role": role, "kind": kind, "group": group, "text": text, "oracle": oracle,
            "scores": {"synapse_feature": synapse, "lexical": synapse, "attention": 0.1, "grad_x_input_abs": 0.2},
            "features": list(features)}


def case(cid, family, chosen, features, repairs):
    turns = [turn(0, "user", "fact", "old_source", "Pick up at Maple.", 0.9, 8.0, features),
             turn(1, "user", "correction", "correction", "Change it to Cedar.", 0.2, -6.0),
             {"idx": 2, "role": "user", "kind": "question", "group": "question", "text": "Where?"}]
    return {"id": cid, "family": family, "split": "discovery", "chosen": chosen, "old": "Maple", "new": "Cedar",
            "margin": -3.0, "replies": {"full": "Maple"}, "turns": turns, "repairs": repairs}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from graph import ctxdebug_build
    from synapse_backend.api import create_app

    shared = [{"layer": 5, "feature": 11, "support": 0.9}]
    bundle = {"study": {"id": "t", "model": "m"}, "conversations": [
        case("a-1", "f1", "old", shared, {"restate_correction": True, "generic_note": False}),
        case("b-1", "f2", "old", shared, {"restate_correction": True, "generic_note": False}),
        case("c-1", "f1", "new", [], {})]}
    art = tmp_path / "art"
    art.mkdir()
    (art / "bundle.json").write_text(json.dumps(bundle))
    (art / "results.json").write_text(json.dumps({"study": {"id": "t"}, "diagnosis": {}}))
    import hashlib
    (art / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((art / n).read_bytes()).hexdigest()}  {n}\n" for n in ("bundle.json", "results.json")))
    store = tmp_path / "ctx.rl"
    monkeypatch.setenv("RELATE", RELATE)
    monkeypatch.setattr("sys.argv", ["x", str(art), str(store)])
    ctxdebug_build.main()
    monkeypatch.setenv("SYNAPSE_CTX_STORE", str(store))
    monkeypatch.setenv("SYNAPSE_CTX_BUNDLE", str(art))
    return TestClient(create_app(open_store=lambda: None, expected_dataset_id="x"))


def test_health_and_listing(client):
    assert client.get("/api/ctx/health").json()["conversations"] == 3
    stale = client.get("/api/ctx/cases", params={"outcome": "stale"}).json()
    assert {c["id"] for c in stale} == {"a-1", "b-1"}


def test_case_detail_has_scores_similar_failures_and_a_verdict(client):
    detail = client.get("/api/ctx/cases/a-1").json()
    assert [t["idx"] for t in detail["turns"]] == [0, 1, 2]
    assert detail["turns"][0]["norm"]["synapse"] == pytest.approx(1.0)
    assert detail["verdict"]["stale"] is True and detail["verdict"]["lead_turn"] == 0
    assert [s["id"] for s in detail["similar"]] == ["b-1"]
    options = {o["policy"]: o["fixed"] for o in detail["repair_options"]}
    assert options["restate_correction"] is True and options["generic_note"] is False
    assert detail["similar_repairs"][0]["policy"] == "restate_correction"


def test_bad_ids_and_missing_cases(client):
    assert client.get("/api/ctx/cases/nope").status_code == 404
    assert client.get("/api/ctx/cases/bad id!").status_code == 400
    assert client.get("/api/ctx/cases", params={"split": "x"}).status_code == 422


def test_store_missing_is_a_503(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from synapse_backend.api import create_app

    monkeypatch.setenv("SYNAPSE_CTX_STORE", str(tmp_path / "missing.rl"))
    client = TestClient(create_app(open_store=lambda: None, expected_dataset_id="x"))
    assert client.get("/api/ctx/health").status_code == 503
