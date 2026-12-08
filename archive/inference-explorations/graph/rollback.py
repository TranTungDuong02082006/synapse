"""Relate queries for selecting a component to remove from an inference patch."""

import os
import tempfile
from pathlib import Path

from .ingest import append_batches
from .relate import literal, query, run


SITES = """
MATCH (e:RollbackEdit)-[:MODIFIES]->(s:RollbackSite)<-[:HAS_SITE]-(c:RollbackCase)
      -[:HAS_DECISION]->(d:RollbackDecision)
WHERE c.cohort IN ['repair', 'regression']
"""

RANK = SITES + """
OPTIONAL MATCH (s)-[direct:ROLLBACK_FLOW]->(d)
OPTIONAL MATCH (s)-[first:ROLLBACK_FLOW]->(:RollbackRelay)-[second:ROLLBACK_FLOW]->(d)
WITH e, c, s, direct.weight AS direct_weight, sum(first.weight * second.weight) AS mediated_weight
WITH e, c, s.delta_activation * (coalesce(direct_weight, 0.0) + coalesce(mediated_weight, 0.0))
     * c.correct_sign AS effect_for_expected
WITH e, c.cohort AS cohort, c.family AS family, avg(effect_for_expected) AS family_effect
WITH e, cohort, avg(family_effect) AS effect
WITH e, CASE WHEN cohort = 'regression' THEN -effect ELSE 0.0 END AS restoration,
        CASE WHEN cohort = 'repair' THEN effect ELSE 0.0 END AS retention
WITH e, sum(restoration) AS restore_score, sum(retention) AS retain_score
RETURN e.edit_id AS edit_id, restore_score, retain_score, restore_score - retain_score AS rollback_score
ORDER BY rollback_score DESC, edit_id ASC
"""

WITNESSES = SITES + """
  AND e.edit_id = $edit
OPTIONAL MATCH (s)-[direct:ROLLBACK_FLOW]->(d)
OPTIONAL MATCH (s)-[first:ROLLBACK_FLOW]->(m:RollbackRelay)-[second:ROLLBACK_FLOW]->(d)
RETURN c.case_id AS case_id, c.family AS family, c.cohort AS cohort, d.output_pair AS output_pair,
       e.layer AS layer, e.position AS position, c.correct_sign AS correct_sign, s.delta_activation AS delta_activation,
       direct.weight AS direct_weight, m.node_id AS relay, first.weight AS first_weight, second.weight AS second_weight
ORDER BY case_id, relay
"""

APPLICATION_TRACE = """
MATCH (c:RollbackCase)-[:READ_CONTEXT]->(i:RollbackInput),
      (c)-[:HAS_EXPECTED_SERVICE]->(expected:RollbackExpectedService),
      (c)-[:BEFORE_PATCH]->(b:RollbackCall), (c)-[:AFTER_PATCH]->(p:RollbackCall)
RETURN c.case_id, c.family, i.context, expected.service, b.service, p.service, b.raw, p.raw
ORDER BY c.case_id
"""


def build_store(path, digest, edits, cases, sites, relays, flows):
    statements = [f"CREATE (:RollbackEvidence {{digest:{literal(digest)}}})"]
    append_batches(statements, edits, """
        CREATE (:RollbackEdit {edit_id: row.edit_id, layer: row.layer, position: row.position, factor: row.factor})
    """)
    append_batches(statements, cases, """
        CREATE (c:RollbackCase {case_id: row.case_id, family: row.family, cohort: row.cohort, correct_sign: row.correct_sign}),
               (c)-[:READ_CONTEXT]->(:RollbackInput {context: row.context}),
               (c)-[:HAS_EXPECTED_SERVICE]->(:RollbackExpectedService {service: row.expected}),
               (c)-[:BEFORE_PATCH]->(:RollbackCall {service: row.before, raw: row.before_call}),
               (c)-[:AFTER_PATCH]->(:RollbackCall {service: row.after, raw: row.after_call}),
               (c)-[:HAS_DECISION]->(:RollbackNode:RollbackDecision {key: row.decision, output_pair: 'Express − Ground'})
    """)
    append_batches(statements, sites, """
        MATCH (e:RollbackEdit {edit_id: row.edit_id}), (c:RollbackCase {case_id: row.case_id})
        CREATE (e)-[:MODIFIES]->(s:RollbackNode:RollbackSite {key: row.key, delta_activation: row.delta_activation}),
               (c)-[:HAS_SITE]->(s)
    """)
    append_batches(statements, relays, """
        CREATE (:RollbackNode:RollbackRelay {key: row.key, node_id: row.node_id})
    """)
    append_batches(statements, flows, """
        MATCH (s:RollbackNode {key: row.source}), (t:RollbackNode {key: row.target})
        CREATE (s)-[:ROLLBACK_FLOW {weight: row.weight}]->(t)
    """)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        staging = Path(folder) / "rollback.rl"
        run(staging, ";\n".join(statements) + ";\n", read_only=False)
        for relationship, count in (("HAS_SITE", len(sites)), ("ROLLBACK_FLOW", len(flows))):
            if query(staging, f"MATCH ()-[r:{relationship}]->() RETURN count(r)") != [[count]]:
                raise ValueError(f"Incomplete Relate import for {relationship}")
        os.link(staging, path)


def verify_store(path, digest):
    if not path.is_file() or query(path, "MATCH (e:RollbackEvidence) RETURN e.digest") != [[digest]]:
        raise ValueError("Relate store does not match the discovery evidence")


def rank(path):
    fields = ("edit_id", "restore_score", "retain_score", "rollback_score")
    return [dict(zip(fields, row, strict=True)) for row in query(path, RANK)]


def explain(path, edit_id):
    fields = ("case_id", "family", "cohort", "output_pair", "layer", "position", "correct_sign",
              "delta_activation", "direct_weight", "relay", "first_weight", "second_weight")
    return [dict(zip(fields, row, strict=True)) for row in query(path, WITNESSES, edit=edit_id)
            if row[8] is not None or row[9] is not None]
