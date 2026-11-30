"""Relate read-store adapter for the Synapse API."""

import json
from contextlib import contextmanager

from .relate import query


class ReadStore:
    def __init__(self, path):
        self.path = path

    def dataset_id(self):
        rows = query(self.path, "MATCH (d:SynapseDataset) RETURN d.dataset_id AS id")
        if len(rows) != 1:
            raise RuntimeError("Expected exactly one Synapse dataset in the store")
        return rows[0][0]

    def list_cases(self):
        return summaries(query(self.path, """
            MATCH (c:TraceCase)
            RETURN c.case_id, c.title, c.correct ORDER BY c.case_id
        """))

    def get_case(self, case_id):
        rows = query(self.path, """
            MATCH (c:TraceCase {case_id: $case_id})
            RETURN c.payload
        """, case_id=case_id)
        if not rows:
            return None
        case = json.loads(rows[0][0])
        case["paths"] = []
        for fact, position, payload, weight in query(self.path, """
            MATCH (p:TracePath {case_id: $case_id})-[s:PATH_STEP]->(n:TraceNode)
            RETURN p.fact, s.position, n.payload, s.incoming_weight
            ORDER BY p.fact, s.position
        """, case_id=case_id):
            if position == 0:
                case["paths"].append({"fact": fact, "nodes": [], "edges": []})
            path = case["paths"][-1]
            node = json.loads(payload)
            if path["nodes"]:
                path["edges"].append({
                    "source_id": path["nodes"][-1]["node_id"],
                    "target_id": node["node_id"],
                    "weight": weight,
                })
            path["nodes"].append(node)
        return case

    def related_cases(self, case_id, feature_id):
        present = query(self.path, """
            MATCH (p:TracePath {case_id: $case_id})-[:PATH_STEP]->(n:TraceNode {feature_id: $feature_id})
            RETURN n.feature_id LIMIT 1
        """, case_id=case_id, feature_id=feature_id)
        if not present:
            known = query(self.path, """
                MATCH (:TraceCase {case_id: $case_id})
                MATCH (n:TraceNode {feature_id: $feature_id})
                RETURN n.feature_id LIMIT 1
            """, case_id=case_id, feature_id=feature_id)
            return [] if known else None
        return summaries(query(self.path, """
            MATCH (c:TraceCase)-[:HAS_PATH]->(:TracePath)-[:PATH_STEP]->(n:TraceNode {feature_id: $feature_id})
            WHERE c.case_id <> $case_id
            RETURN DISTINCT c.case_id, c.title, c.correct ORDER BY c.case_id
        """, case_id=case_id, feature_id=feature_id))


def summaries(rows):
    return [{"case_id": case_id, "title": title, "correct": correct} for case_id, title, correct in rows]


@contextmanager
def open_read_store(path):
    if not path.is_file():
        raise RuntimeError("Relate store does not exist")
    yield ReadStore(path)
