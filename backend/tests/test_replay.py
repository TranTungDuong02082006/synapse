import json
import importlib.util
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from synapse_backend import ctx_api
from synapse_backend.ctxdebug.live import Busy, ReplayError, _find_correction, parse

REPO = Path(__file__).resolve().parents[2]
DENTIST = [
    {"role": "user", "text": "Book my dentist appointment for Sunday."},
    {"role": "assistant", "text": "Your dentist appointment is set."},
    {"role": "user", "text": "Change of plans: it is Monday now."},
    {"role": "assistant", "text": "Understood, I have updated that."},
    {"role": "user", "text": "Which day is the dentist appointment on? Reply with only the value."},
]


def test_parse_finds_the_correction_turn():
    request = parse(DENTIST, "Sunday", "Monday")
    assert request.correction == 2
    assert [t.role for t in request.turns] == ["user", "assistant", "user", "assistant", "user"]


def test_parse_accepts_an_explicit_correction_but_only_a_user_turn():
    assert parse(DENTIST, "Sunday", "Monday", 2).correction == 2
    with pytest.raises(ReplayError, match="correction"):
        parse(DENTIST, "Sunday", "Monday", 1)
    with pytest.raises(ReplayError, match="correction"):
        parse(DENTIST, "Sunday", "Monday", 4)


def test_no_correction_when_the_new_value_never_appears_after_the_old_one():
    turns = parse([{"role": "user", "text": "Sunday please."}, {"role": "assistant", "text": "ok"},
                   {"role": "user", "text": "Which day?"}], "Sunday", "Monday")
    assert turns.correction is None
    assert _find_correction(turns.turns, "Sunday", "Monday") is None


@pytest.mark.parametrize("old,new,turns,message", [
    ("", "Monday", DENTIST, "both"),
    ("Sunday", "sunday", DENTIST, "same"),
    ("Sunday", "Monday", DENTIST[:2], "at least three"),
    ("Sunday", "Monday", DENTIST[:4], "end with the user"),
    ("Sunday", "Monday", [DENTIST[1]] + DENTIST[:3], "alternate"),
    ("Sunday", "Monday", DENTIST[:2] + [dict(DENTIST[2], text="x" * 5000)] + DENTIST[3:], "longer"),
    ("Sunday", "Monday", DENTIST[:1] + [{"role": "assistant", "text": ""}] + DENTIST[2:], "needs a role"),
    ("Sunday", "Monday", [{"role": "user", "text": "hi"}] * 40, "At most"),
    ("S" * 100, "Monday", DENTIST, "characters"),
    ("Sunday", "Monday", "not a list", "at least three"),
])
def test_parse_rejects_unusable_input_with_a_readable_message(old, new, turns, message):
    with pytest.raises(ReplayError, match=message):
        parse(turns, old, new)


@pytest.fixture()
def api(monkeypatch, tmp_path):
    monkeypatch.setenv("SYNAPSE_CTX_MODEL", str(tmp_path / "no-model"))
    monkeypatch.setenv("SYNAPSE_CTX_BUNDLE", str(tmp_path))
    app = FastAPI()
    ctx_api.install_ctx_routes(app)
    return TestClient(app), tmp_path


def test_status_explains_what_is_missing(api):
    client, _ = api
    status = client.get("/api/ctx/replay/status").json()
    assert status["available"] is False
    assert "make demo-live" in status["reason"]
    response = client.post("/api/ctx/replay", json={"turns": DENTIST, "old": "Sunday", "new": "Monday"})
    assert response.status_code == 503 and "make demo-live" in response.json()["detail"]


def _available(monkeypatch, replayer):
    monkeypatch.setattr(ctx_api, "replay_status", lambda: {"available": True, "model": "fake"})
    monkeypatch.setattr(ctx_api, "_replayer", lambda path: replayer)


def test_bad_input_is_a_422_and_a_busy_model_is_a_429(api, monkeypatch):
    client, _ = api

    class Fake:
        def analyse(self, request):
            raise Busy("Other replays are queued. Try again in a moment.")

    _available(monkeypatch, Fake())
    bad = client.post("/api/ctx/replay", json={"turns": DENTIST[:2], "old": "Sunday", "new": "Monday"})
    assert bad.status_code == 422 and "three turns" in bad.json()["detail"]
    busy = client.post("/api/ctx/replay", json={"turns": DENTIST, "old": "Sunday", "new": "Monday"})
    assert busy.status_code == 429


def test_a_crash_is_a_500_without_leaking_the_cause(api, monkeypatch):
    client, _ = api

    class Fake:
        def analyse(self, request):
            raise RuntimeError("/secret/path exploded")

    _available(monkeypatch, Fake())
    response = client.post("/api/ctx/replay", json={"turns": DENTIST, "old": "Sunday", "new": "Monday"})
    assert response.status_code == 500 and "secret" not in response.text


def test_examples_are_served_from_the_bundle_folder(api):
    client, tmp = api
    assert client.get("/api/ctx/replay/examples").json() == []
    (tmp / "live-examples.json").write_text(json.dumps([{"id": "x"}]))
    assert client.get("/api/ctx/replay/examples").json() == [{"id": "x"}]


def test_shipped_examples_are_valid_recorded_replays():
    examples = json.loads((REPO / "backend/artifacts/ctxdebug/live-examples.json").read_text())
    assert {e["id"] for e in examples} == {"appointment", "shipping"}
    for e in examples:
        request = parse(e["turns"], e["old"], e["new"])  # still acceptable input
        result = e["result"]
        assert result["correction"] == request.correction
        assert len(result["removal"]) == len(e["turns"]) - 1
        assert result["label"] == "old" and {f["key"] for f in result["fixes"]} >= {"restate_correction", "generic_note"}
    shipping = next(e for e in examples if e["id"] == "shipping")["result"]
    assert shipping["fragile"] is True  # this recording is the one that shows the app saying so


MODEL = REPO / "data/models/gemma-3-1b-it"


@pytest.mark.skipif(importlib.util.find_spec("torch") is None or not (MODEL / "config.json").is_file(),
                    reason="needs torch and the Gemma 3 1B IT weights")
def test_live_replay_reproduces_the_recorded_result():
    from synapse_backend.ctxdebug.live import Replayer

    recorded = json.loads((REPO / "backend/artifacts/ctxdebug/live-examples.json").read_text())[0]
    result = Replayer(str(MODEL), "cpu").analyse(parse(recorded["turns"], recorded["old"], recorded["new"]))
    want = recorded["result"]
    assert result["label"] == want["label"] == "old"
    assert {f["key"]: f["fixed"] for f in result["fixes"]} == {f["key"]: f["fixed"] for f in want["fixes"]}
    top = lambda r: max(r["removal"], key=lambda x: x["effect"])["idx"]  # noqa: E731
    assert top(result) == top(want)
