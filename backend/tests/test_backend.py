import json
import re
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from synapse_backend.api import create_app
from synapse_backend.contracts import Dataset
from synapse_backend.pilot import (
    CHALLENGE_VARIANTS, DELAY_VARIANTS, render_case, resolve_model_checkpoint,
    select_graph_cases, update_candidates,
)
from synapse_backend.verify_artifact import verify_artifact

CONTRACTS = Path(__file__).resolve().parents[1] / "contracts"
HTTP = json.loads((CONTRACTS / "http-v1.example.json").read_text())


class FixtureStore:
    def dataset_id(self):
        return HTTP["dataset_id"]

    def list_cases(self):
        return HTTP["cases"]

    def get_case(self, case_id):
        return HTTP["details"].get(case_id)

    def related_cases(self, case_id, feature_id):
        if feature_id == "unshared":
            return []
        if feature_id == "feature-fixture-1-0":
            return HTTP["related"].get(case_id)
        return None


@contextmanager
def open_fixture():
    yield FixtureStore()


def test_dataset_matches_schema():
    dataset = Dataset.model_validate_json((CONTRACTS / "dataset-v1.example.json").read_text())
    assert dataset.cases[0].evidence[0].delta == 2
    assert Dataset.model_json_schema() == json.loads((CONTRACTS / "dataset-v1.schema.json").read_text())


@pytest.mark.parametrize(
    "change",
    [
        lambda data: data.update(schema_version=2),
        lambda data: data["cases"][0]["edges"][0].update(target_id="missing"),
        lambda data: data["cases"][0]["evidence"][0].update(delta=123),
        lambda data: data["cases"][0]["evidence"][0].update(turn_id="missing"),
        lambda data: data["cases"][0]["old_fact"]["span"].update(end=2),
        lambda data: data["cases"][0].update(eta=float("nan")),
        lambda data: data["cases"][0].update(correct=True),
    ],
)
def test_dataset_rejects_invalid_input(change):
    data = json.loads((CONTRACTS / "dataset-v1.example.json").read_text())
    change(data)
    with pytest.raises(ValidationError):
        Dataset.model_validate(data)


def test_http_contract():
    with TestClient(create_app(open_fixture, "test-fixture")) as client:
        assert client.get("/healthz").json() == {"status": "ready", "dataset_id": "test-fixture"}
        assert client.get("/api/v1/cases").json() == HTTP["cases"]
        assert client.get("/api/v1/cases/update-0").json() == HTTP["details"]["update-0"]
        assert client.get("/api/v1/cases/update-1").json()["evidence"] == []
        base = "/api/v1/cases/update-0/features"
        assert client.get(f"{base}/feature-fixture-1-0/related").json() == HTTP["related"]["update-0"]
        assert client.get(f"{base}/unshared/related").json() == []
        for path, status, code in (
            ("/api/v1/cases/invalid.id", 400, "invalid_id"),
            ("/api/v1/cases/missing", 404, "case_not_found"),
            (f"{base}/missing/related", 404, "case_or_feature_not_found"),
        ):
            response = client.get(path)
            assert (response.status_code, response.json()["code"]) == (status, code)
            assert response.json()["message"]


def test_health_rejects_wrong_dataset():
    with TestClient(create_app(open_fixture, "wrong-release")) as client:
        assert client.get("/healthz").status_code == 503
        assert client.get("/api/v1/cases").status_code == 503


def test_store_unavailable_does_not_leak_path():
    @contextmanager
    def broken_store():
        raise OSError("/private/missing/store.rl")
        yield

    with TestClient(create_app(broken_store, "test-fixture")) as client:
        response = client.get("/healthz")
        assert response.status_code == 503
        assert response.json() == {"code": "store_unavailable", "message": "The dataset is not ready."}


def test_mounted_checkpoint_uses_explicit_provenance(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").touch()
    source = "kaggle:google/gemma-3/transformers/gemma-3-4b-it/1"
    assert resolve_model_checkpoint("google/gemma-3-4b-it", source, tmp_path) == (str(tmp_path), source)
    with pytest.raises(ValueError, match="requires --model-revision"):
        resolve_model_checkpoint("google/gemma-3-4b-it", None, tmp_path)
    with pytest.raises(ValueError, match="Transformers checkpoint"):
        resolve_model_checkpoint("google/gemma-3-4b-it", source, tmp_path / "missing")


@pytest.mark.parametrize("variant", ("baseline", *CHALLENGE_VARIANTS, *DELAY_VARIANTS))
def test_render_case_resolves_spans_when_chat_template_strips_content(variant):
    class TrimmingTokenizer:
        chat_template = True

        def __init__(self):
            self.vocab = {}

        def apply_chat_template(self, messages, **_kwargs):
            return "".join(message["content"].strip() + "\n" for message in messages) + "assistant\n"

        def __call__(self, prompt, **_kwargs):
            words = list(re.finditer(r"\S+", prompt))
            return SimpleNamespace(
                input_ids=[self.vocab.setdefault(word.group(), len(self.vocab)) for word in words],
                offset_mapping=[word.span() for word in words],
            )

        def encode(self, prompt, **_kwargs):
            return self(prompt).input_ids

    tokenizer = TrimmingTokenizer()
    _tokens, turns, old, new, answer_pairs = render_case(tokenizer, "red", "blue", "", variant)
    assert "What is my current favorite color?" in turns[-1].text
    assert old.turn_id == turns[0].turn_id and new.turn_id == turns[2].turn_id
    assert len(turns) == 5 + 2 * DELAY_VARIANTS.get(variant, 0)
    assert old.answer_token_id != new.answer_token_id
    assert (tokenizer.vocab["red"], tokenizer.vocab["blue"]) in answer_pairs
    assert (tokenizer.vocab["Red"], tokenizer.vocab["Blue"]) in answer_pairs


def test_expanded_update_candidates_are_bounded_seeded_and_distinct():
    cohort = list(update_candidates(41, 80, "update"))
    assert len(cohort) == len(set(cohort)) == 80
    assert cohort[:8] == list(update_candidates(41, 8, "update"))
    assert all(old != new for old, new, _, _ in cohort)
    assert list(update_candidates(41, 12, "baseline"))[0] == ("yellow", "green", "", "baseline")
    challenge = list(update_candidates(41, 80, "challenge"))
    assert len(challenge) == len(set(challenge)) == 80
    assert {variant for _, _, _, variant in challenge} == set(CHALLENGE_VARIANTS)
    delay = list(update_candidates(41, 80, "delay"))
    assert len(delay) == len(set(delay)) == 80
    assert {variant for _, _, _, variant in delay} == set(DELAY_VARIANTS)


def test_measured_pilot_artifact_verifies():
    data = verify_artifact(CONTRACTS.parent / "artifacts" / "pilot")
    assert data.dataset_id == "synapse-update-pilot"
    assert [(case.case_id, case.correct, len(case.evidence)) for case in data.cases] == [
        ("update-0", True, 0)
    ]


def test_graph_selection_preserves_pair_and_prioritizes_shared_answer_token():
    cases = [
        {"case_id": "correct-first", "correct": True, "actual_answer": "Blue"},
        {"case_id": "stale-first", "correct": False, "actual_answer": "Purple"},
        {"case_id": "other-correct", "correct": True, "actual_answer": "Green"},
        {"case_id": "same-answer-correct", "correct": True, "actual_answer": "PURPLE"},
    ]
    assert select_graph_cases(cases, 1) == [cases[1]]
    assert select_graph_cases(cases, 2) == [cases[1], cases[0]]
    assert select_graph_cases(cases, 3) == [cases[1], cases[0], cases[3]]
