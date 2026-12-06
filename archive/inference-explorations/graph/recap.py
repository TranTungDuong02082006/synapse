"""Read-only feature ranking over signed evidence in a separate Relate store."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from .ingest import append_batches
from .relate import literal, query, run


MATCH_EVIDENCE = """
MATCH (c:RecapCase)-[:HAS_SOURCE]->(s:RecapSource)-[:SUPPORTS]->(p:RecapPath)
      -[:ENDS_AT]->(t:RecapTarget),
      (p)-[:PASSES_THROUGH]->(i:RecapInstance)-[:INSTANCE_OF]->(f:RecapFeature)
WHERE f.site = $site AND p.score > 0 AND t.service = c.chosen
  AND (c.cohort = 'correct' OR (c.cohort = 'failure' AND s.role IN ['recap', 'proposed']))
"""


RANK = MATCH_EVIDENCE + """
WITH f,
     count(DISTINCT CASE WHEN c.cohort = 'failure' THEN c.family_id ELSE null END) AS fixes,
     count(DISTINCT CASE WHEN c.cohort = 'correct' THEN c.family_id ELSE null END) AS protections,
     collect(DISTINCT CASE WHEN c.cohort = 'failure' THEN c.case_id ELSE null END) AS failure_ids,
     collect(DISTINCT CASE WHEN c.cohort = 'correct' THEN c.case_id ELSE null END) AS correct_ids
WHERE fixes > 0
RETURN f.candidate_id AS candidate_id, fixes, protections, failure_ids, correct_ids
ORDER BY (fixes - protections) DESC, fixes DESC, candidate_id ASC
"""

EXPLAIN = MATCH_EVIDENCE + """
  AND f.candidate_id = $candidate
RETURN DISTINCT c.case_id AS case_id, c.family_id AS family_id, c.cohort AS cohort, s.role AS source_role,
                t.service AS target_service, p.key AS path_key, i.position AS position, p.score AS score
ORDER BY case_id, source_role, path_key
"""


def build_script(evidence):
    script = [
        "CREATE INDEX recap_case_key FOR (c:RecapCase) ON (c.case_id)",
        "CREATE INDEX recap_source_key FOR (s:RecapSource) ON (s.key)",
        "CREATE INDEX recap_target_key FOR (t:RecapTarget) ON (t.key)",
        "CREATE INDEX recap_path_key FOR (p:RecapPath) ON (p.key)",
        "CREATE INDEX recap_feature_key FOR (f:RecapFeature) ON (f.candidate_id)",
        "CREATE INDEX recap_instance_key FOR (i:RecapInstance) ON (i.key)",
    ]
    append_batches(script, evidence["cases"],
                   "CREATE (:RecapCase {case_id: row.case_id, family_id: row.family_id, cohort: row.cohort, chosen: row.chosen})")
    append_batches(script, evidence["features"],
                   "CREATE (:RecapFeature {candidate_id: row.candidate_id, site: row.site, "
                   "layer: row.layer, feature_index: row.feature_index})")
    append_batches(script, evidence["sources"], """
        MATCH (c:RecapCase {case_id: row.case_id})
        CREATE (c)-[:HAS_SOURCE]->(:RecapSource {key: row.key, role: row.role})
    """)
    append_batches(script, evidence["targets"],
                   "CREATE (:RecapTarget {key: row.key, service: row.service})")
    append_batches(script, evidence["paths"], """
        MATCH (s:RecapSource {key: row.source}), (t:RecapTarget {key: row.target})
        CREATE (s)-[:SUPPORTS]->(:RecapPath {key: row.key, score: row.score})-[:ENDS_AT]->(t)
    """)
    append_batches(script, evidence["instances"], """
        MATCH (f:RecapFeature {candidate_id: row.candidate_id})
        CREATE (:RecapInstance {key: row.key, position: row.position})-[:INSTANCE_OF]->(f)
    """)
    append_batches(script, evidence["passages"], """
        MATCH (p:RecapPath {key: row.path}), (i:RecapInstance {key: row.instance})
        CREATE (p)-[:PASSES_THROUGH]->(i)
    """)
    return ";\n".join(script) + ";\n"


def build_store(output, evidence, digest):
    if output.suffix != ".rl":
        raise ValueError("Recap evidence must use a .rl store")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        staging = Path(folder) / "recap.rl"
        revision = f"CREATE (:RecapRevision {{digest: {literal(digest)}}});\n"
        run(staging, revision + build_script(evidence), read_only=False)
        if query(staging, "MATCH ()-[r:PASSES_THROUGH]->() RETURN count(r)") != [[len(evidence["passages"])]]:
            raise RuntimeError("Relate import lost recap path memberships")
        os.link(staging, output)


def verify_store(output, digest):
    if query(output, "MATCH (m:RecapRevision) RETURN m.digest") != [[digest]]:
        raise ValueError("Relate store does not match this recap evidence")


def ranking(output, site, digest):
    verify_store(output, digest)
    return [
        {"candidate_id": candidate, "fix_families": fixes, "protection_families": protections,
         "failure_case_ids": sorted(item for item in failure_ids if item is not None),
         "protected_case_ids": sorted(item for item in correct_ids if item is not None)}
        for candidate, fixes, protections, failure_ids, correct_ids in query(output, RANK, site=site)
    ]


def explain(output, site, digest, candidate):
    verify_store(output, digest)
    fields = ("case_id", "family_id", "cohort", "source_role", "target_service", "path_key", "position", "score")
    return [dict(zip(fields, row, strict=True)) for row in query(output, EXPLAIN, site=site, candidate=candidate)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--candidate", help="Show the signed evidence for a candidate in place of the ranking")
    args = parser.parse_args()
    try:
        lock = json.loads(args.lock.read_bytes())
        if lock["stage"] != "recap_pilot_lock":
            raise ValueError("Recap ranking requires a recap evidence lock")
        if args.candidate:
            result = explain(args.store, lock["site"], lock["evidence_sha256"], args.candidate)
        else:
            result = ranking(args.store, lock["site"], lock["evidence_sha256"])
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
