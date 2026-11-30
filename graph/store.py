"""Read-only adapter for one immutable Synapse graph release."""
from contextlib import contextmanager
from pathlib import Path
from time import monotonic

import relate

from .path_publication import verify_path
from .paths import POLICY, REQUEST_TIMEOUT, SUPPORTED_MAX_HOPS, live_paths
from .release import digest

RELATED_QUERY = (Path(__file__).with_name("queries") / "related.cypher").read_text(encoding="utf-8")
LOADED_SOURCE_SHA256 = digest(Path(__file__).read_bytes())


def _span_fields(row):
    row["span"] = {"start": row.pop("start"), "end": row.pop("end")}
    return row


class ReadStore:
    def __init__(self, db):
        self._db = db
        rows = list(db.execute(
            "MATCH (d:Dataset)-[:HAS_PATH_POLICY]->(p:PathPolicy) "
            "RETURN d.key AS dataset_key, d.dataset_id AS dataset_id, p.version AS version, "
            "p.key AS policy_key, p.max_hops AS max_hops",
        ))
        if len(rows) != 1 or rows[0]["version"] != POLICY or rows[0]["max_hops"] not in SUPPORTED_MAX_HOPS:
            raise RuntimeError("store must have one supported DB-2 path policy")
        self._release = rows[0]
        if not self._release["dataset_id"]:
            raise RuntimeError("store metadata is missing its dataset ID")

    def dataset_id(self):
        return self._release["dataset_id"]

    def list_cases(self):
        return list(self._db.execute(
            "MATCH (:Dataset {key:$dataset})-[:HAS_CASE]->(c:Conversation) "
            "RETURN c.case_id AS case_id, c.title AS title, c.correct AS correct ORDER BY case_id",
            {"dataset": self._release["dataset_key"]},
        ))

    def get_case(self, case_id):
        deadline = monotonic() + REQUEST_TIMEOUT
        rows = list(self._db.execute(
            "MATCH (:Dataset {key:$dataset})-[:HAS_CASE]->(c:Conversation {case_id:$case}) "
            "MATCH (c)-[:HAS_TRACE]->(t:TraceRun) "
            "RETURN c.key AS key, t.key AS trace, c.case_id AS case_id, c.title AS title, "
            "c.correct AS correct, c.actual_answer AS actual_answer, "
            "c.expected_answer AS expected_answer, t.eta AS eta",
            {"dataset": self._release["dataset_key"], "case": case_id},
        ))
        if not rows:
            return None
        if len(rows) != 1:
            raise RuntimeError("case has multiple trace runs")
        result = rows[0]
        trace = result.pop("trace")
        result["turns"] = [_span_fields(row) for row in self._db.execute(
            "MATCH (:Conversation {key:$case})-[r:HAS_TURN]->(t:Turn) "
            "RETURN t.turn_id AS turn_id, t.role AS role, t.text AS text, t.start AS start, t.end AS end "
            "ORDER BY r.ordinal", {"case": result.pop("key")},
        )]
        for row in self._db.execute(
            "MATCH (:TraceRun {key:$trace})-[:HAS_FACT]->(f:Fact) "
            "RETURN f.role AS role, f.turn_id AS turn_id, f.text AS text, "
            "f.answer_token_id AS answer_token_id, f.start AS start, f.end AS end",
            {"trace": trace},
        ):
            result[row.pop("role") + "_fact"] = _span_fields(row)
        result["paths"] = []
        for fact, path in live_paths(self._db, trace, self._release["max_hops"], deadline=deadline):
            verify_path(self._db, trace, self._release["policy_key"], fact, path)
            if path is not None:
                result["paths"].append(self._path_detail(fact["role"], path))
        result["evidence"] = self._evidence(trace)
        return result

    def _path_detail(self, role, path):
        nodes = {row.pop("key"): row for row in self._db.execute(
            "UNWIND $keys AS key MATCH (n:TraceNode {key:key}) "
            "RETURN n.key AS key, n.source_node_id AS node_id, n.kind AS kind, n.position AS position, "
            "n.feature_id AS feature_id, n.layer AS layer, n.feature_index AS feature_index, "
            "n.token_id AS token_id", {"keys": list(path.keys)},
        )}
        pairs = [{"src": src, "dst": dst} for src, dst in zip(path.keys, path.keys[1:])]
        edges = {}
        for row in self._db.execute(
            "UNWIND $pairs AS pair MATCH (s:TraceNode {key:pair.src})-[r:ATTR]->(d:TraceNode {key:pair.dst}) "
            "RETURN s.key AS src, d.key AS dst, s.source_node_id AS source_id, "
            "d.source_node_id AS target_id, r.weight AS weight", {"pairs": pairs},
        ):
            edges[row.pop("src"), row.pop("dst")] = row
        if len(nodes) != len(path.keys) or len(edges) != len(pairs):
            raise RuntimeError("stored path is missing nodes or edges")
        return {"fact": role, "nodes": [nodes[key] for key in path.keys],
                "edges": [edges[pair["src"], pair["dst"]] for pair in pairs]}

    def _evidence(self, trace):
        evidence = []
        for row in self._db.execute(
            "MATCH (:TraceRun {key:$trace})-[:HAS_EVIDENCE]->(i:Intervention) "
            "RETURN i.evidence_id AS evidence_id, i.case_id AS case_id, i.turn_id AS turn_id, "
            "i.method AS method, i.before_old AS before_old, i.before_new AS before_new, "
            "i.after_old AS after_old, i.after_new AS after_new, i.delta AS delta, "
            "i.log_ref AS log_ref, i.conclusion AS conclusion ORDER BY evidence_id", {"trace": trace},
        ):
            for phase in ("before", "after"):
                row[phase] = {role: row.pop(f"{phase}_{role}") for role in ("old", "new")}
            evidence.append(row)
        return evidence

    def related_cases(self, case_id, feature_id):
        params = {"dataset": self._release["dataset_key"], "policy": self._release["policy_key"],
                  "case": case_id, "feature": feature_id}
        known = list(self._db.execute(
            "MATCH (:Dataset {key:$dataset})-[:HAS_CASE]->(:Conversation {case_id:$case}) "
            "MATCH (f:Feature {feature_id:$feature}) RETURN f.key AS key", params,
        ))
        if not known:
            return None
        return list(self._db.execute(RELATED_QUERY, params))


@contextmanager
def open_read_store(path: Path):
    try:
        if not path.exists():
            raise RuntimeError(f"store does not exist: {path}")
        with relate.connect(str(path), read_only=True) as db:
            yield ReadStore(db)
    except (OSError, relate.Error, relate.RelateError, relate.RelateNativeError) as exc:
        raise RuntimeError(f"cannot read Relate store at {path}") from exc


def verify_release_cases(path, dataset_id, case_ids, max_hops):
    for case_id in case_ids:
        # Backend opens a fresh read-only handle for each case request.
        with open_read_store(path) as store:
            if store.dataset_id() != dataset_id:
                raise RuntimeError("store dataset does not match the build")
            if store._release["max_hops"] != max_hops:
                raise RuntimeError("store path policy does not match the build")
            if store.get_case(case_id) is None:
                raise RuntimeError(f"case {case_id!r} is missing from the read store")
