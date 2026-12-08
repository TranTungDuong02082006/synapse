import json
from contextlib import contextmanager
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from synapse_backend import api


HEALTH = {
    "status": "ready", "study_id": "shipping-fixture-v2", "provenance": "synthetic_fixture",
    "bundle_digest": "a" * 64, "relate_version": "1.2.0",
}
CASE = {"case": {"case_id": "d-approved", "trace": None}, "measurements": [], "logs": []}
STUDY = {"study_id": HEALTH["study_id"], "cases": [{"case_id": "d-approved"}], "ranking": [], "summary": []}


@contextmanager
def fixture_reader():
    thread = get_ident()

    def result(value):
        assert get_ident() == thread
        return value

    yield SimpleNamespace(
        health=lambda: result(HEALTH), get_study=lambda: result(STUDY),
        get_case=lambda case_id: result(CASE if case_id == "d-approved" else None),
    )


@pytest.mark.parametrize(("url", "expected"), [
    ("/api/v2/health", HEALTH), ("/api/v2/study", STUDY), ("/api/v2/cases/d-approved", CASE),
])
def test_inference_endpoints_read_the_injected_store(url, expected):
    response = TestClient(api.create_app(open_study=fixture_reader)).get(url)
    assert response.status_code == 200 and response.json() == expected


def test_published_inference_http_example_round_trips():
    example_path = Path(__file__).resolve().parents[1] / "contracts/inference-v2/http.example.json"
    expected = json.loads(example_path.read_text())["requests"]
    root = "/api/v2"
    cases = {
        route.rsplit("/", 1)[-1]: reply["body"]
        for route, reply in expected.items()
        if route.startswith(f"GET {root}/cases/")
    }

    @contextmanager
    def published_reader():
        yield SimpleNamespace(
            health=lambda: expected[f"GET {root}/health"]["body"],
            get_study=lambda: expected[f"GET {root}/study"]["body"],
            get_case=cases.get,
        )

    with TestClient(api.create_app(open_study=published_reader)) as client:
        for route, reply in expected.items():
            verb, url = route.split(" ", 1)
            response = client.request(verb, url)
            assert response.status_code == reply["status"], url
            assert response.json() == reply["body"], url


@pytest.mark.parametrize(("case_id", "status", "code", "message"), [
    ("bad%20id", 400, "invalid_id", "Invalid case ID."),
    ("unlisted-case", 404, "case_not_found", "Case does not exist."),
])
def test_inference_case_errors_match_contract(case_id, status, code, message):
    response = TestClient(api.create_app(open_study=fixture_reader)).get(f"/api/v2/cases/{case_id}")
    assert response.status_code == status
    assert response.json() == {"code": code, "message": message}


def test_inference_store_is_opened_at_the_configured_path(monkeypatch, tmp_path):
    path = tmp_path / "study.rl"
    monkeypatch.setenv("SYNAPSE_INFERENCE_STORE", str(path))

    def adapter(name):
        assert name == "graph.inference_v2"

        def open_study(store_path):
            assert isinstance(store_path, Path) and store_path == path
            return fixture_reader()

        return SimpleNamespace(open_study=open_study)

    monkeypatch.setattr(api, "import_module", adapter)
    response = TestClient(api.create_app()).get("/api/v2/health")
    assert response.status_code == 200 and response.json() == HEALTH


@pytest.mark.parametrize("url", ["/api/v2/health", "/api/v2/study", "/api/v2/cases/d-approved"])
def test_inference_missing_store_reports_503(url, monkeypatch):
    monkeypatch.delenv("SYNAPSE_INFERENCE_STORE", raising=False)
    response = TestClient(api.create_app()).get(url)
    assert response.status_code == 503
    assert response.json() == {"code": "store_unavailable", "message": "The study is not ready."}


def test_inference_store_failure_does_not_expose_the_internal_error():
    @contextmanager
    def failed_store():
        def fail():
            raise RuntimeError("internal path to a study")

        yield SimpleNamespace(health=fail)

    response = TestClient(api.create_app(open_study=failed_store)).get("/api/v2/health")
    assert response.status_code == 503
    assert response.json() == {"code": "store_unavailable", "message": "The study is not ready."}
