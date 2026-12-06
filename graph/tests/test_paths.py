import json

import pytest
import relate

from graph.tests.oracle import source_winner
from graph.tests.test_import import PILOT, build, fixture_bundle


@pytest.mark.parametrize("pilot", [False, True])
def test_live_paths_match_source_oracle(tmp_path, pilot):
    from graph.paths import fact_targets, rank_paths

    bundle = PILOT if pilot else fixture_bundle(tmp_path)
    stage = build(bundle, tmp_path / "out", profile="measured" if pilot else "fixture", max_hops=6)
    assert not (tmp_path / "out" / "CURRENT").exists()
    cases = json.loads((bundle / "dataset-v1.json").read_bytes())["cases"]
    with relate.connect(str(stage / "atlas.rl"), read_only=True) as db:
        for case in cases:
            rows = list(db.execute(
                "MATCH (c:Conversation {case_id:$id})-[:HAS_TRACE]->(t:TraceRun) RETURN t.key AS key",
                {"id": case["case_id"]},
            ))
            trace = rows[0]["key"]
            for fact in fact_targets(db, trace):
                expected = source_winner(case, fact["role"], 6, exhaustive=not pilot)
                actual = rank_paths(db, trace, (fact["start"], fact["end"]), fact["target"], 6)
                if expected is None:
                    assert actual is None
                else:
                    assert actual.ids == expected[2]
                    assert actual.cost == pytest.approx(expected[0], abs=1e-9, rel=0)
                    if pilot:
                        assert actual.ids == {
                            "old": ("n2162", "n3", "n116", "n2227"),
                            "new": ("n2192", "n15", "n2227"),
                        }[fact["role"]]


def test_frontier_budget_rejects_oversized_node():
    from graph.paths import frontier_batches

    assert list(frontier_batches({"a": 3, "b": 2, "c": 1, "d": 0}, budget=4)) == [
        (["a"], 3), (["b", "c"], 3),
    ]
    with pytest.raises(RuntimeError, match="8192"):
        list(frontier_batches({"a": 8193}))


def test_rank_paths_rejects_deadline_expired_processing_last_batch(monkeypatch):
    from types import SimpleNamespace

    from graph import paths

    now = 0.0
    monkeypatch.setattr(paths, "monotonic", lambda: now)

    class SlowCost(float):
        def as_integer_ratio(self):
            nonlocal now
            now = 11.0
            return super().as_integer_ratio()

    def execute(query, _params):
        if query == paths.FRONTIER_QUERY:
            return [{"src": "seed", "dst": "target", "local_id": "target",
                     "degree": 0, "cost": SlowCost(1.0)}]
        return [{"key": "seed", "local_id": "seed", "degree": 1}]

    with pytest.raises(RuntimeError, match="attribution traversal deadline exceeded"):
        paths.rank_paths(SimpleNamespace(execute=execute), "trace", (0, 1), "target", 1, deadline=10.0)


def test_ranking_sign_ties_multitoken_and_hop_limit(tmp_path):
    from types import SimpleNamespace

    from graph.importer import write_store
    from graph.paths import rank_paths
    from graph.projection import Projection, normalize_edges

    graph = Projection()
    graph.node("TraceRun", "trace")
    source_edges = [
        ("s", "f", 2.0), ("x", "f", -6.0), ("f", "o", -3.0),
        ("y", "o", 1.0), ("s", "o", 1.0), ("s", "z", 0.0),
        ("a", "p", -1.0), ("b", "p", 1.0), ("p", "q", -1.0), ("q", "r", 1.0),
        ("r", "o", 9.0),
        ("near", "lex-a", 1.0), ("x", "lex-a", 2**-52), ("near", "lex-b", 1.0),
        ("lex-a", "merge", 1.0), ("lex-b", "merge", 1.0), ("merge", "o", 1.0),
    ]
    rows, degrees = normalize_edges([
        SimpleNamespace(source_id=src, target_id=dst, weight=weight) for src, dst, weight in source_edges
    ])
    positions = {"s": 0, "a": 1, "b": 2, "x": 3, "y": 4, "near": 6}
    nodes = []
    for node in sorted({endpoint for src, dst, _ in source_edges for endpoint in (src, dst)}, reverse=True):
        kind = "embedding" if node in positions else "logit" if node in {"o", "z"} else "feature"
        props = {"kind": kind, "position": positions.get(node)}
        graph.node("TraceNode", node, trace_key="trace", source_node_id=node,
                   traversable_outdegree=degrees[node], **props)
        graph.link("TraceRun", "trace", "HAS_NODE", "TraceNode", node)
        nodes.append({"node_id": node, **props})
    graph.link("TraceRun", "trace", "TARGET", "TraceNode", "o")
    for src, dst, attrs in reversed(rows):
        graph.link("TraceNode", src, "ATTR", "TraceNode", dst, **attrs)
    store = tmp_path / "ranking.rl"
    write_store(store, graph, "", lambda _: None)
    case = {
        "nodes": nodes,
        "edges": [{"source_id": s, "target_id": t, "weight": w} for s, t, w in source_edges],
        "old_fact": {"span": {"start": 0, "end": 3}},
        "logit_node_id": "o",
    }
    with relate.connect(str(store), read_only=True) as db:
        for hops, ids in ((1, ("s", "o")), (3, ("s", "o")), (4, ("a", "p", "q", "r", "o"))):
            expected = source_winner(case, "old", hops, exhaustive=True)
            result = rank_paths(db, "trace", (0, 3), "o", hops)
            assert result.ids == expected[2] == ids
            assert result.cost == pytest.approx(expected[0], abs=1e-9, rel=0)
        assert rank_paths(db, "trace", (0, 3), "z", 6) is None
        assert rank_paths(db, "trace", (5, 6), "o", 6) is None
        # The two completed costs round to the same float, but lex-b has
        # the lower exact sum of the binary64 edge costs.
        case["old_fact"]["span"] = {"start": 6, "end": 7}
        expected = source_winner(case, "old", 3, exhaustive=True)
        near = rank_paths(db, "trace", (6, 7), "o", 3)
        assert near.ids == expected[2] == ("near", "lex-b", "merge", "o")
        assert near.cost == expected[0]
