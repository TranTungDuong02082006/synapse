import copy
import hashlib
import json

import pytest

from graph.tests.test_import import build, fixture_bundle


@pytest.fixture
def related_store(tmp_path):
    bundle = fixture_bundle(tmp_path)
    dataset = bundle / "dataset-v1.json"
    data = json.loads(dataset.read_bytes())
    _, case_b = data["cases"]
    case_c = copy.deepcopy(case_b)
    case_c["case_id"] = "update-2"
    case_c["edges"].append({"source_id": "embedding", "target_id": "logit", "weight": 2.0})
    # Both facts of B reach the same feature, so two paths must yield one case.
    old_embedding = dict(case_b["nodes"][0], node_id="old-embedding", position=0, token_id=11)
    case_b["nodes"].append(old_embedding)
    case_b["edges"].append({"source_id": "old-embedding", "target_id": "feature", "weight": 1.0})
    data["cases"].append(case_c)
    raw = json.dumps(data).encode()
    dataset.write_bytes(raw)
    (bundle / "SHA256SUMS").write_text(f"{hashlib.sha256(raw).hexdigest()}  {dataset.name}\n")

    return build(bundle, tmp_path / "out", profile="fixture", max_hops=8) / "atlas.rl"


def test_related_requires_membership_on_both_sides_and_deduplicates(related_store):
    from graph import open_read_store

    feature = "feature-fixture-1-0"
    with open_read_store(related_store) as store:
        assert [row["case_id"] for row in store.related_cases("update-0", feature)] == ["update-1"]
        assert [path["fact"] for path in store.get_case("update-1")["paths"]] == ["old", "new"]
        assert store.related_cases("update-2", feature) == []


def test_api_returns_200_for_known_off_path_feature(related_store, monkeypatch):
    from fastapi.testclient import TestClient
    from synapse_backend.api import create_app

    monkeypatch.setenv("SYNAPSE_STORE_PATH", str(related_store))
    monkeypatch.setenv("SYNAPSE_DATASET_ID", "test-fixture")
    response = TestClient(create_app()).get("/api/v1/cases/update-2/features/feature-fixture-1-0/related")
    assert response.status_code == 200
    assert response.json() == []
