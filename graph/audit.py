"""Find feature IDs shared by published paths from a measured stale and correct case."""

import argparse
from pathlib import Path

from .relate import query


def shared_features(store):
    return query(store, """
        MATCH (stale:TraceCase {correct:false})-[:HAS_PATH]->(:TracePath)-[:PATH_STEP]->(a:TraceNode),
              (correct:TraceCase {correct:true})-[:HAS_PATH]->(:TracePath)-[:PATH_STEP]->(b:TraceNode)
        WHERE a.feature_id IS NOT NULL AND a.feature_id = b.feature_id
        RETURN DISTINCT stale.case_id AS stale, correct.case_id AS correct, a.feature_id AS feature
        ORDER BY stale, correct, feature
    """)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("--require-shared", action="store_true")
    args = parser.parse_args()
    matches = shared_features(args.store)
    for stale, correct, feature in matches:
        print(f"{stale} -> {correct}: {feature}")
    if not matches:
        print("No shared feature on published stale and correct paths.")
        if args.require_shared:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
