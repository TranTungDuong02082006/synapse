import os
import shutil
from pathlib import Path

import pytest

RELATE = os.environ.get("RELATE") or shutil.which("relate") or str(Path.home() / ".local/bin/relate")
pytestmark = pytest.mark.skipif(not Path(RELATE).is_file(), reason="Relate CLI is not installed")


def conv(cid, family, chosen, features, tried):
    turns = [
        {"idx": 0, "role": "user", "kind": "fact", "group": "old_source", "text": "old", "features": features},
        {"idx": 1, "role": "user", "kind": "correction", "group": "correction", "text": "new", "features": []},
    ]
    return {"id": cid, "family": family, "split": "discovery", "chosen": chosen, "old": "a", "new": "b",
            "margin": -1.0, "traced": True, "reply": "x", "turns": turns, "oracle": 0,
            "diagnoses": {"synapse_total": [(0, 2.0), (1, 0.1)]}, "tried": tried}


def test_cross_conversation_queries(tmp_path, monkeypatch):
    monkeypatch.setenv("RELATE", RELATE)
    from graph import ctxdebug_store as store

    shared = [{"layer": 5, "feature": 11, "support": 0.9}, {"layer": 7, "feature": 2, "support": 0.4}]
    convs = [
        conv("a-1", "fam1", "old", shared, {"restate": True, "generic": False}),
        conv("b-1", "fam2", "old", shared[:1], {"restate": True, "generic": False}),
        conv("c-1", "fam3", "old", [{"layer": 9, "feature": 99, "support": 0.5}], {"restate": False}),
        conv("d-1", "fam1", "new", [{"layer": 5, "feature": 11, "support": -0.5}], {}),
    ]
    path = tmp_path / "study.rl"
    digest = store.ingest({"id": "t", "model": "m"}, convs, path)
    assert len(digest) == 64

    top = store.stale_features(path, "discovery")
    assert top[0][:3] == ["L5F11", 2, 2]  # two families, two conversations; the lone feature of c-1 ranks below

    near = dict((n, s) for n, s in store.similar_failures(path, "a-1"))
    assert near == {"b-1": 1}  # c-1 shares nothing; d-1 is not a stale failure

    outcomes = dict((p, (f, n)) for p, f, n in store.policy_outcomes(path, ["a-1", "b-1"]))
    assert outcomes == {"restate": (2, 2), "generic": (0, 2)}
