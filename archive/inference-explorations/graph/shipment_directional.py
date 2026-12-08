"""Rank same-site shipment features using linked attribution evidence in Relate."""

import os
import tempfile
from pathlib import Path

from .ingest import append_batches
from .relate import literal, query, run


SCORES = """
MATCH (c:DirectionalCase {case_id: $case_id})-[:HAS_FEATURE]->(f:DirectionalFeature)
MATCH p = (f)-[:DIRECTIONAL_FLOW*1..3]->(t:DirectionalTarget)
WHERE t.case_id = c.case_id
WITH c, f, t, p, reduce(w = 1.0, edge IN relationships(p) | w * edge.weight) AS weight
WITH f, t, p, CASE WHEN t.service = c.target THEN weight ELSE -weight END AS effect
WITH f, count(DISTINCT t.service) AS targets,
     sum(CASE WHEN length(p) = 1 THEN effect ELSE 0.0 END) AS direct,
     sum(CASE WHEN length(p) > 1 THEN effect ELSE 0.0 END) AS mediated
WHERE targets = 2
RETURN f.candidate, direct + mediated, direct, mediated ORDER BY f.candidate
"""


def build_store(path, digest, evidence):
    statements = [
        f"CREATE (:DirectionalEvidence {{digest: {literal(digest)}}})",
        "CREATE INDEX directional_endpoint FOR (n:DirectionalEndpoint) ON (n.key)",
        "CREATE INDEX directional_case FOR (n:DirectionalCase) ON (n.case_id)",
    ]
    append_batches(statements, evidence["cases"], """
        CREATE (:DirectionalCase {case_id: row.case_id, target: row.target, family: row.family, cohort: row.cohort})
    """)
    append_batches(statements, evidence["features"], """
        MATCH (c:DirectionalCase {case_id: row.case_id})
        CREATE (c)-[:HAS_FEATURE]->(:DirectionalEndpoint:DirectionalFeature {key: row.key, candidate: row.candidate})
    """)
    append_batches(statements, evidence["targets"], """
        CREATE (:DirectionalEndpoint:DirectionalTarget {key: row.key, case_id: row.case_id, service: row.service})
    """)
    append_batches(statements, evidence["flows"], """
        MATCH (s:DirectionalEndpoint {key: row.source}), (t:DirectionalEndpoint {key: row.target})
        CREATE (s)-[:DIRECTIONAL_FLOW {weight: row.weight}]->(t)
    """)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / "directional.rl"
        run(staged, ";\n".join(statements) + ";\n", read_only=False)
        for label, field in (("DirectionalCase", "cases"), ("DirectionalFeature", "features"), ("DirectionalTarget", "targets")):
            if query(staged, f"MATCH (n:{label}) RETURN count(n)") != [[len(evidence[field])]]:
                raise ValueError(f"Incomplete directional Relate import for {field}")
        if query(staged, "MATCH ()-[r:DIRECTIONAL_FLOW]->() RETURN count(r)") != [[len(evidence["flows"])]]:
            raise ValueError("Incomplete directional Relate flow import")
        os.link(staged, path)


def score_cases(path, digest, cases):
    if not path.is_file() or query(path, "MATCH (n:DirectionalEvidence) RETURN n.digest") != [[digest]]:
        raise ValueError("Relate store differs from the locked discovery trace evidence")
    return [(case_id, *value) for case_id in sorted(cases) for value in query(path, SCORES, case_id=case_id)]
