"""Exercise the measured release through the default HTTP adapter."""

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from graph.importer import build_staging
from synapse_backend.api import create_app


def test_measured_release_http(tmp_path, monkeypatch):
    bundle = Path(__file__).resolve().parents[2] / "backend/artifacts/delay-expanded"
    stage = build_staging(bundle, tmp_path, max_hops=8)
    dataset_id = "synapse-update-delay-expanded-v1"
    monkeypatch.delenv("SYNAPSE_STORE_FORMAT", raising=False)
    monkeypatch.setenv("SYNAPSE_STORE_PATH", str(stage / "atlas.rl"))
    monkeypatch.setenv("SYNAPSE_DATASET_ID", dataset_id)
    with TestClient(create_app()) as api:
        assert api.get("/healthz").json() == {"status": "ready", "dataset_id": dataset_id}
        summaries = api.get("/api/v1/cases").json()
        assert len(summaries) == 8
        assert {row["correct"] for row in summaries} == {False, True}

        case_url = "/api/v1/cases/update-16"
        case = api.get(case_url).json()
        feature = "f-f8694dec9d749c36-0-4532"
        assert case["actual_answer"] == "Purple"
        assert case["expected_answer"] == "blue"
        assert any(node["feature_id"] == feature for path in case["paths"] for node in path["nodes"])
        related = api.get(f"{case_url}/features/{feature}/related").json()
        assert any(row["case_id"] == "update-68" and row["correct"] for row in related)
        evidence = case["evidence"]
        assert len(evidence) == 1
        assert evidence[0]["delta"] == pytest.approx(2.2542572021484375)
        assert evidence[0]["log_ref"] == "measurements.json"

        off_path = api.get(f"/api/v1/cases/update-17/features/{feature}/related")
        assert off_path.status_code == 200
        assert off_path.json() == []
        assert api.get(f"{case_url}/features/not-a-release-feature/related").status_code == 404
