from concurrent.futures import ThreadPoolExecutor

import pytest
import relate

from graph.tests.test_import import build, fixture_bundle


@pytest.fixture
def store_path(tmp_path):
    return build(fixture_bundle(tmp_path), tmp_path / "out", profile="fixture", max_hops=6) / "atlas.rl"


def test_staging_checks_both_facts_under_one_case_deadline(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from graph import paths, store

    now = 0.0
    monkeypatch.setattr(paths, "monotonic", lambda: now)
    monkeypatch.setattr(store, "monotonic", lambda: now)
    rank_paths = paths.rank_paths

    def slow_rank(db, *args, **kwargs):
        first_query = True

        def execute(query, params):
            nonlocal first_query, now
            if first_query:
                now += 6.0
                first_query = False
            return db.execute(query, params)

        return rank_paths(SimpleNamespace(execute=execute), *args, **kwargs)

    monkeypatch.setattr(paths, "rank_paths", slow_rank)
    releases = tmp_path / "out"
    with pytest.raises(RuntimeError, match="attribution traversal deadline exceeded"):
        build(fixture_bundle(tmp_path), releases, profile="fixture", max_hops=6)
    assert not list((releases / ".staging").iterdir())


def test_adapter_contract(store_path):
    from graph import open_read_store
    from synapse_backend.contracts import CaseDetail, CaseSummary

    with open_read_store(store_path) as store:
        summaries = store.list_cases()
        assert [c["case_id"] for c in summaries] == ["update-0", "update-1"]
        for row in summaries:
            CaseSummary.model_validate(row)
        assert [c["case_id"] for c in store.related_cases("update-0", "feature-fixture-1-0")] == ["update-1"]
        assert [p["fact"] for p in store.get_case("update-0")["paths"]] == ["old"]
        assert [p["fact"] for p in store.get_case("update-1")["paths"]] == ["new"]
        for case in summaries:
            result = store.get_case(case["case_id"])
            CaseDetail.model_validate(result)
            for path in result["paths"]:
                for source, edge, target in zip(path["nodes"][:-1], path["edges"], path["nodes"][1:], strict=True):
                    assert set(edge) == {"source_id", "target_id", "weight"}
                    assert (edge["source_id"], edge["target_id"]) == (source["node_id"], target["node_id"])
        assert store.get_case("missing") is None
        assert store.related_cases("update-0", "missing") is None
        assert store.related_cases("missing", "feature-fixture-1-0") is None
        with pytest.raises(relate.OperationalError, match="read-only"):
            store._db.execute("CREATE (:Test)")


def test_parallel_reads(store_path):
    from graph import open_read_store

    def read(_):
        with open_read_store(store_path) as store:
            return store.get_case("update-0")
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(read, range(2))
    assert first == second


def test_api_real_factory(store_path, monkeypatch):
    from fastapi.testclient import TestClient
    from graph import open_read_store
    from synapse_backend.api import create_app

    monkeypatch.setenv("SYNAPSE_STORE_PATH", str(store_path))
    with open_read_store(store_path) as store:
        dataset_id = store.dataset_id()
    monkeypatch.setenv("SYNAPSE_DATASET_ID", dataset_id)
    client = TestClient(create_app())
    assert client.get("/healthz").json() == {"status": "ready", "dataset_id": dataset_id}
    case = client.get("/api/v1/cases/update-0").json()
    assert case["paths"][0]["fact"] == "old"
    assert case["evidence"][0]["delta"] == 2.0
    assert case["evidence"][0]["log_ref"] == "fixture-only"
    related = "/api/v1/cases/update-0/features/feature-fixture-1-0/related"
    assert [c["case_id"] for c in client.get(related).json()] == ["update-1"]
    assert client.get("/api/v1/cases/bad.id").status_code == 400
    assert client.get("/api/v1/cases/unknown").status_code == 404
    monkeypatch.setenv("SYNAPSE_DATASET_ID", "wrong")
    assert client.get("/healthz").status_code == 503
    monkeypatch.setenv("SYNAPSE_STORE_PATH", str(store_path.with_name("absent.rl")))
    assert client.get("/healthz").status_code == 503
