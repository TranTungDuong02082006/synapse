"""Read the original signed attribution edges for a single recorded case."""

from synapse_backend.circuit import CircuitDensity, select_circuit
from synapse_backend.contracts import Edge, Node
from synapse_backend.trace_text import node_context

from .recorded_text import recorded_spans
from .relate import query


def _legacy_rows(store, case_id):
    rows = query(store.path, """
        MATCH (n:TraceNode) WHERE n.key STARTS WITH $prefix RETURN n.key, n.payload
    """, prefix=f"{case_id}/")
    keys = {key: Node.model_validate_json(payload) for key, payload in rows}
    edges = []
    for offset in range(0, len(keys), 512):
        batch = list(keys)[offset:offset + 512]
        groups = query(store.path, """
            UNWIND $keys AS key
            MATCH (s:TraceNode {key:key})-[e:ATTR]->(n:TraceNode)
            RETURN s.key, collect({target:n.key, weight:e.weight})
        """, keys=batch)
        for source, outgoing in groups:
            edges.extend(Edge(source_id=keys[source].node_id,
                              target_id=keys[item["target"]].node_id, weight=item["weight"])
                         for item in outgoing if item["target"] in keys)
    nodes = list(keys.values())
    return nodes, edges, next(node.node_id for node in nodes if node.kind == "logit")


def _db2_rows(store, case_id):
    # Reuse the read-only handle and selected dataset from the DB-2 adapter.
    db = store._db
    params = {"case": case_id, "dataset": store._release["dataset_key"]}
    rows = list(db.execute("""
        MATCH (:Dataset {key:$dataset})-[:HAS_CASE]->(:Conversation {case_id:$case})-[:HAS_TRACE]->(t:TraceRun)
        MATCH (t)-[:HAS_NODE]->(n:TraceNode)
        RETURN n.key AS key, n.source_node_id AS node_id, n.kind AS kind, n.position AS position,
               n.feature_id AS feature_id, n.layer AS layer, n.feature_index AS feature_index,
               n.token_id AS token_id
    """, params))
    keys = {row.pop("key"): Node.model_validate(row) for row in rows}
    groups = db.execute("""
        UNWIND $keys AS key MATCH (s:TraceNode {key:key})-[e:ATTR]->(n:TraceNode)
        RETURN s.key AS source, n.key AS target, e.weight AS weight
    """, {"keys": list(keys)})
    edges = [
        Edge(source_id=keys[row["source"]].node_id, target_id=keys[row["target"]].node_id, weight=row["weight"])
        for row in groups if row["target"] in keys
    ]
    nodes = list(keys.values())
    return nodes, edges, next(node.node_id for node in nodes if node.kind == "logit")


def read_circuit(store, case_id, focus, density: CircuitDensity = "standard"):
    case = store.get_case(case_id)
    if case is None:
        return None
    if hasattr(store, "_db") and hasattr(store, "_release"):
        nodes, edges, target = _db2_rows(store, case_id)
    elif hasattr(store, "path"):
        nodes, edges, target = _legacy_rows(store, case_id)
    else:
        raise RuntimeError("The graph adapter does not expose circuit edges")

    def label(node):
        if node.kind == "logit":
            return f'Answer token {case["actual_answer"]!r}'
        if node.kind == "feature":
            return f"Feature {node.feature_index} · L{node.layer}"
        if node.kind == "embedding":
            for role in ("old", "new"):
                fact = case[f"{role}_fact"]
                if fact["span"]["start"] <= node.position < fact["span"]["end"]:
                    return f'{fact["text"]} · input {node.position}'
            return f"Input token {node.position}"
        return f"Reconstruction error · L{node.layer}"

    paths = [[Edge.model_validate(edge) for edge in path["edges"]] for path in case["paths"]]
    anchors = [case["old_fact"]["span"], case["new_fact"]["span"]]
    turns = case["turns"]
    spans = recorded_spans(turns, nodes)

    def describe(node):
        return node_context(node, turns, spans, case["actual_answer"])

    circuit = select_circuit(nodes, edges, target, turns, label, focus=focus, paths=paths,
                             anchor_spans=anchors, density=density, describe=describe)
    if circuit is not None and focus is None:
        circuit["path_nodes"] = {
            node.node_id: describe(node)
            for path in case["paths"]
            for node in map(Node.model_validate, path["nodes"])
        }
    return circuit
