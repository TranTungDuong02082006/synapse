"""Validate and atomically import a Synapse artifact into a Relate .rl store."""

import argparse
import hashlib
import os
import tempfile
from collections import defaultdict
from pathlib import Path

from synapse_backend.contracts import CaseDetail
from synapse_backend.verify_artifact import verify_artifact

from .relate import literal, query, run


def strongest_path(case, fact, depth=8, *, exclude_path=()):
    """Select the strongest feature-bearing walk other than the excluded path."""
    incoming = defaultdict(float)
    outgoing = defaultdict(list)
    nodes = {node.node_id: node for node in case.nodes}
    for edge in case.edges:
        incoming[edge.target_id] += abs(edge.weight)
        if edge.weight:
            outgoing[edge.source_id].append(edge)
    states = {
        (node.node_id, False, not exclude_path or node.node_id != exclude_path[0]):
        (1.0, ((node.node_id, 0.0),))
        for node in case.nodes
        if node.kind == "embedding" and node.position is not None
        and fact.span.start <= node.position < fact.span.end
    }
    best = (0.0, ())
    for hop in range(1, depth + 1):
        excluded_node = exclude_path[hop] if hop < len(exclude_path) else None
        following = {}
        for (source, seen_feature, differs), (score, steps) in states.items():
            for edge in outgoing[source]:
                target = edge.target_id
                key = target, seen_feature or nodes[target].kind == "feature", differs or target != excluded_node
                strength = score * abs(edge.weight) / incoming[target]
                if key not in following or strength > following[key][0]:
                    following[key] = strength, (*steps, (target, edge.weight))
        states = following
        for differs in (True, False):
            if not differs and hop + 1 == len(exclude_path):
                continue
            candidate = states.get((case.logit_node_id, True, differs))
            if candidate is not None and candidate[0] > best[0]:
                best = candidate
    return best[1]


def append_batches(script, rows, body, size=500):
    for start in range(0, len(rows), size):
        script.append(f"UNWIND {literal(rows[start:start + size])} AS row {body}")


def build_script(dataset, digest):
    script = [
        "CREATE INDEX trace_node_key FOR (n:TraceNode) ON (n.key)",
        f"CREATE (:SynapseDataset {{dataset_id: {literal(dataset.dataset_id)}, digest: {literal(digest)}}})",
    ]
    for case in dataset.cases:
        case_id = literal(case.case_id)
        detail = CaseDetail.model_validate({
            **case.model_dump(exclude={"nodes", "edges", "input_token_ids", "logit_node_id"}),
            "paths": [],
        })
        script.append(f"CREATE (:TraceCase {{case_id: {case_id}, title: {literal(case.title)}, "
                      f"correct: {literal(case.correct)}, payload: {literal(detail.model_dump_json())}}})")
        prefix = case.case_id + "/"
        append_batches(script, [
            {"key": prefix + n.node_id, "feature": n.feature_id, "payload": n.model_dump_json()}
            for n in case.nodes
        ], "CREATE (:TraceNode {key: row.key, feature_id: row.feature, payload: row.payload})")
        append_batches(script, [
            {"source": prefix + e.source_id, "target": prefix + e.target_id, "weight": e.weight}
            for e in case.edges
        ], "MATCH (s:TraceNode {key: row.source}), (t:TraceNode {key: row.target}) "
           "CREATE (s)-[:ATTR {weight: row.weight}]->(t)")
        for fact in ("old", "new"):
            steps = strongest_path(case, getattr(case, f"{fact}_fact"))
            if not steps:
                continue
            script.append(f"MATCH (c:TraceCase {{case_id: {case_id}}}) "
                          f"CREATE (c)-[:HAS_PATH]->(:TracePath {{case_id: {case_id}, fact: '{fact}'}})")
            append_batches(script, [
                {"key": prefix + node, "position": position, "weight": weight}
                for position, (node, weight) in enumerate(steps)
            ], f"MATCH (p:TracePath {{case_id: {case_id}, fact: '{fact}'}}), (n:TraceNode {{key: row.key}}) "
               "CREATE (p)-[:PATH_STEP {position: row.position, incoming_weight: row.weight}]->(n)")
    return ";\n".join(script) + ";\n"


def ingest(artifact, path):
    if path.suffix != ".rl":
        raise ValueError("Relate output must be a single-file .rl store")
    dataset = verify_artifact(artifact)
    digest = hashlib.sha256((artifact / "SHA256SUMS").read_bytes()).hexdigest()
    if path.is_file():
        rows = query(path, "MATCH (d:SynapseDataset) RETURN d.digest")
        if rows == [[digest]]:
            return dataset.dataset_id
        raise FileExistsError("Use a new store path for a different artifact")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        staging = Path(folder) / "staged.rl"
        run(staging, build_script(dataset, digest), read_only=False)
        expected = sum(len(case.edges) for case in dataset.cases)
        rows = query(staging, "MATCH ()-[e:ATTR]->() RETURN count(e)")
        if rows != [[expected]]:
            raise RuntimeError(f"Expected {expected} imported attribution edges, got {rows}")
        # Link only after validation. A concurrent importer cannot overwrite the winner.
        try:
            os.link(staging, path)
        except FileExistsError:
            if query(path, "MATCH (d:SynapseDataset) RETURN d.digest") != [[digest]]:
                raise
    return dataset.dataset_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("store", type=Path)
    args = parser.parse_args()
    print(ingest(args.artifact, args.store))


if __name__ == "__main__":
    main()
