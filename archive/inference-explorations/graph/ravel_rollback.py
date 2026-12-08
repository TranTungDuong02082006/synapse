"""Query measured rollback candidates and their influence paths in Relate."""

import os
import tempfile
from pathlib import Path

from .ingest import append_batches
from .relate import literal, query, run


PATHS = """
MATCH (c:RavelProbe {patch: $patch})-[:HAS_SITE]->(s:RavelSite)
MATCH p = (s)-[:RAVEL_FLOW*1..3]->(d:RavelDecision)
WHERE d.key = c.key
WITH c, s, p, reduce(weight = 1.0, edge IN relationships(p) | weight * edge.weight) AS influence
"""

RANK = PATHS + """
WITH c, s, sum(influence) AS total,
     sum(CASE WHEN length(p) = 1 THEN influence ELSE 0.0 END) AS direct
WITH s.layer AS layer, c.cohort AS cohort, avg(s.delta * total) AS path_effect,
     avg(s.delta * direct) AS direct_effect, avg(abs(s.delta) / c.margin_scale) AS activation_effect
WITH layer, CASE WHEN cohort = 'regression' THEN -1.0 ELSE 1.0 END AS direction,
     path_effect, direct_effect, activation_effect
RETURN layer, sum(direction * path_effect), sum(direction * direct_effect), sum(-direction * activation_effect)
ORDER BY layer
"""

WITNESSES = PATHS + """
WHERE s.layer = $layer AND length(p) > 1 AND influence <> 0.0 AND s.delta <> 0.0
RETURN c.key, c.cohort, [n IN nodes(p) | n.key], influence, s.delta * influence
"""

BEHAVIOR = """
MATCH (c:RavelBehavior {patch: $patch})-[:OBSERVED_REMOVAL]->(r:RavelBehaviorRun)
RETURN r.layer, sum(CASE WHEN c.cohort = 'repair' AND NOT r.correct THEN 1 ELSE 0 END) AS lost_repairs,
       sum(CASE WHEN c.cohort = 'preserved' AND NOT r.correct THEN 1 ELSE 0 END) AS new_errors,
       sum(CASE WHEN c.cohort = 'regression' AND r.correct THEN 1 ELSE 0 END) AS restored
ORDER BY lost_repairs ASC, new_errors ASC, restored DESC, r.layer ASC
"""


def build_store(path, digest, evidence):
    script = [
        f"CREATE (:RavelEvidence {{digest: {literal(digest)}}})",
        "CREATE INDEX ravel_graph_key FOR (n:RavelEndpoint) ON (n.key)",
        "CREATE INDEX ravel_probe_key FOR (n:RavelProbe) ON (n.key)",
        "CREATE INDEX ravel_behavior_key FOR (n:RavelBehavior) ON (n.key)",
    ]
    append_batches(script, evidence["behavior"], """
        CREATE (:RavelBehavior {key: row.key, patch: row.patch, cohort: row.cohort,
                                prompt: row.prompt, baseline: row.baseline, full: row.full})
    """)
    append_batches(script, evidence["removals"], """
        MATCH (c:RavelBehavior {key: row.key})
        CREATE (c)-[:OBSERVED_REMOVAL]->(:RavelBehaviorRun {layer: row.layer, correct: row.correct, output: row.output})
    """)
    append_batches(script, evidence["probes"], """
        CREATE (:RavelProbe {key: row.key, patch: row.patch, cohort: row.cohort, margin_scale: row.margin_scale}),
               (:RavelEndpoint:RavelDecision {key: row.key})
    """)
    append_batches(script, evidence["sites"], """
        MATCH (c:RavelProbe {key: row.case})
        CREATE (c)-[:HAS_SITE]->(:RavelEndpoint:RavelSite {key: row.key, layer: row.layer, delta: row.delta})
    """)
    append_batches(script, evidence["flows"], """
        MATCH (s:RavelEndpoint {key: row.source}), (t:RavelEndpoint {key: row.target})
        CREATE (s)-[:RAVEL_FLOW {weight: row.weight}]->(t)
    """)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / "ravel.rl"
        run(staged, ";\n".join(script) + ";\n", read_only=False)
        for label, field in (("RavelBehaviorRun", "removals"), ("RavelProbe", "probes"), ("RavelSite", "sites")):
            if query(staged, f"MATCH (n:{label}) RETURN count(n)") != [[len(evidence[field])]]:
                raise ValueError(f"Incomplete Relate import for {field}")
        if query(staged, "MATCH ()-[r:RAVEL_FLOW]->() RETURN count(r)") != [[len(evidence["flows"])]]:
            raise ValueError("Incomplete Relate flow import")
        os.link(staged, path)


def read_ranking(path, digest, patch, expected_layers):
    if query(path, "MATCH (n:RavelEvidence) RETURN n.digest") != [[digest]]:
        raise ValueError("Relate store does not match the validation evidence")
    ranked = query(path, RANK, patch=patch)
    behavior = query(path, BEHAVIOR, patch=patch)
    for rows in (ranked, behavior):
        if sorted(row[0] for row in rows) != sorted(expected_layers):
            raise ValueError(f"Relate evidence did not rank every candidate for {patch}")
    results = {"relate_application": [dict(zip(("layer", "lost_repairs", "new_errors", "restored"), row, strict=True))
                                     for row in behavior]}
    for column, method in enumerate(("synapse_paths", "direct_attribution", "activation_margin"), start=1):
        scores = [{"layer": row[0], "score": float(format(row[column], ".12g"))} for row in ranked]
        results[method] = sorted(scores, key=lambda row: (-row["score"], row["layer"]))
    return results


def read_witnesses(path, patch, layer):
    fields = ("case_id", "cohort", "path", "influence", "effect")
    paths = [dict(zip(fields, row, strict=True)) for row in query(path, WITNESSES, patch=patch, layer=layer)]
    return sorted(paths, key=lambda row: (-abs(row["effect"]), row["case_id"], row["path"]))[:12]
