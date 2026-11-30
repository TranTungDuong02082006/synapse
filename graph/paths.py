"""Exact bounded-depth attribution over live Relate adjacency."""
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

from .release import digest

POLICY = "exact_attr_v1"
DEFAULT_MAX_HOPS = 6
SUPPORTED_MAX_HOPS = (6, 8)
EDGE_BUDGET = 8192
REQUEST_TIMEOUT = 10.0
FRONTIER = Path(__file__).with_name("queries") / "frontier.cypher"
FRONTIER_QUERY = FRONTIER.read_text(encoding="utf-8")
LOADED_SOURCE_SHA256 = digest(Path(__file__).read_bytes())
# Every finite binary64 edge cost is an integer multiple of 2**-1074.
_COST_SCALE = 1 << 1074


@dataclass(frozen=True)
class PathResult:
    cost: float
    ids: tuple[str, ...]
    keys: tuple[str, ...]


@dataclass(frozen=True)
class _Prefix:
    units: int
    ids: tuple[str, ...]
    key: str
    parent: "_Prefix | None" = None

    def as_result(self):
        keys = []
        prefix = self
        while prefix is not None:
            keys.append(prefix.key)
            prefix = prefix.parent
        return PathResult(self.units / _COST_SCALE, self.ids, tuple(reversed(keys)))


def frontier_batches(degrees, budget=EDGE_BUDGET):
    keys, count = [], 0
    for key, degree in degrees.items():
        if degree > budget:
            raise RuntimeError(f"node {key} has {degree} traversable edges, exceeding budget {budget}")
        if not degree:
            continue
        if count + degree > budget:
            yield keys, count
            keys, count = [], 0
        keys.append(key)
        count += degree
    if keys:
        yield keys, count


def fact_targets(db, trace_key):
    return list(db.execute(
        "MATCH (t:TraceRun {key:$trace})-[:HAS_FACT]->(f:Fact) "
        "MATCH (t)-[:TARGET]->(o:TraceNode) "
        "RETURN f.key AS key, f.role AS role, f.start AS start, f.end AS end, o.key AS target",
        {"trace": trace_key},
    ))


def _check_deadline(deadline):
    if monotonic() >= deadline:
        raise RuntimeError("attribution traversal deadline exceeded")


def rank_paths(db, trace_key, fact_span, target_key, max_hops, *, deadline=None):
    """Keep the best prefix at each node for each exact number of hops."""
    if type(max_hops) is not int or max_hops < 1:
        raise ValueError("max_hops must be a positive integer")
    if deadline is None:
        deadline = monotonic() + REQUEST_TIMEOUT
    _check_deadline(deadline)
    start, end = fact_span
    seeds = list(db.execute(
        "MATCH (t:TraceRun {key:$trace})-[:TARGET]->(o:TraceNode {key:$target}) "
        "MATCH (t)-[:HAS_NODE]->(n:TraceNode) "
        "WHERE n.trace_key = $trace AND n.kind = 'embedding' AND n.position >= $start AND n.position < $end "
        "RETURN n.key AS key, n.source_node_id AS local_id, n.traversable_outdegree AS degree",
        {"trace": trace_key, "target": target_key, "start": start, "end": end},
    ))
    _check_deadline(deadline)
    current = {row["key"]: _Prefix(0, (row["local_id"],), row["key"]) for row in seeds}
    degrees = {row["key"]: row["degree"] for row in seeds}
    edge_units = {}
    best = None
    for _ in range(max_hops):
        if not current:
            break
        following, next_degrees = {}, {}
        for keys, expected in frontier_batches(degrees):
            _check_deadline(deadline)
            rows = list(db.execute(FRONTIER_QUERY, {"keys": keys, "trace": trace_key}))
            _check_deadline(deadline)
            if len(rows) != expected:
                raise RuntimeError(f"frontier returned {len(rows)} edges, expected {expected}")
            for row in rows:
                prefix = current[row["src"]]
                key = row["dst"]
                cost = row["cost"]
                if cost not in edge_units:
                    numerator, denominator = cost.as_integer_ratio()
                    edge_units[cost] = numerator * (_COST_SCALE // denominator)
                units = prefix.units + edge_units[cost]
                ids = (*prefix.ids, row["local_id"])
                prior = following.get(key)
                if prior is None or (units, ids) < (prior.units, prior.ids):
                    following[key] = _Prefix(units, ids, key, prefix)
                    next_degrees[key] = row["degree"]
            _check_deadline(deadline)
        winner = following.pop(target_key, None)
        next_degrees.pop(target_key, None)
        # Ascending depth makes equal-cost paths with fewer hops win.
        if winner is not None and (best is None or winner.units < best.units):
            best = winner
        current, degrees = following, next_degrees
    result = best.as_result() if best is not None else None
    _check_deadline(deadline)
    return result


def live_paths(db, trace_key, max_hops, *, deadline=None):
    facts = {fact["role"]: fact for fact in fact_targets(db, trace_key)}
    if set(facts) != {"old", "new"}:
        raise RuntimeError("trace must have both old and new facts")
    for role in ("old", "new"):
        fact = facts[role]
        yield fact, rank_paths(db, trace_key, (fact["start"], fact["end"]), fact["target"],
                               max_hops, deadline=deadline)


def feature_keys(db, keys):
    return {row["key"] for row in db.execute(
        "UNWIND $keys AS key MATCH (n:TraceNode {key:key})-[:INSTANCE_OF]->(f:Feature) "
        "RETURN DISTINCT f.key AS key", {"keys": list(keys)},
    )}
