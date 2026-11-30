"""Build and verify the path membership materialized inside a private release."""
from pathlib import Path

from .paths import POLICY, feature_keys, live_paths
from .projection import Projection
from .release import canonical, digest

DDL = """
CREATE CONSTRAINT path_policy_key FOR (n:PathPolicy) REQUIRE n.key IS NODE KEY;
CREATE CONSTRAINT published_path_key FOR (n:PublishedPath) REQUIRE n.key IS NODE KEY;
"""
LOADED_SOURCE_SHA256 = digest(Path(__file__).read_bytes())


def project_paths(db, bundle, max_hops):
    from .contract import stable_key

    graph = Projection()
    dataset = stable_key("dataset", bundle.dataset.dataset_id)
    release = stable_key("path-release", digest(canonical(dict(bundle.file_hashes)).encode()), POLICY, max_hops)
    graph.node("PathPolicy", release, version=POLICY, max_hops=max_hops)
    graph.link("Dataset", dataset, "HAS_PATH_POLICY", "PathPolicy", release)
    for ids in bundle.cases.values():
        trace = ids.trace_key
        for fact, path in live_paths(db, trace, max_hops):
            if path is None:
                continue
            key = graph.node("PublishedPath", stable_key("path", release, trace, fact["key"]),
                             trace_key=trace, fact_key=fact["key"], role=fact["role"], cost=path.cost,
                             policy_key=release)
            graph.link("TraceRun", trace, "HAS_PATH", "PublishedPath", key)
            for ordinal, step in enumerate(path.keys):
                graph.link("PublishedPath", key, "STEP", "TraceNode", step, ordinal=ordinal)
            for feature in sorted(feature_keys(db, path.keys)):
                graph.link("PublishedPath", key, "USES_FEATURE", "Feature", feature)
    return graph


def verify_path(db, trace, policy_key, fact, live):
    params = {"trace": trace, "policy": policy_key, "fact": fact["key"]}
    published = list(db.execute(
        "MATCH (t:TraceRun {key:$trace})-[:HAS_PATH]->(p:PublishedPath {policy_key:$policy, fact_key:$fact}) "
        "RETURN p.key AS key, p.cost AS cost", params,
    ))
    if live is None and not published:
        return
    if live is None or len(published) != 1 or published[0]["cost"] != live.cost:
        raise RuntimeError("live path cost or reachability differs from published path")
    params = {"path": published[0]["key"]}
    steps = [(row["ordinal"], row["key"]) for row in db.execute(
        "MATCH (:PublishedPath {key:$path})-[s:STEP]->(n:TraceNode) "
        "RETURN n.key AS key, s.ordinal AS ordinal ORDER BY ordinal", params,
    )]
    features = [row["key"] for row in db.execute(
        "MATCH (:PublishedPath {key:$path})-[:USES_FEATURE]->(f:Feature) RETURN f.key AS key", params,
    )]
    if steps != list(enumerate(live.keys)) or sorted(features) != sorted(feature_keys(db, live.keys)):
        raise RuntimeError("live path steps or features differ from published path")


def verify_release_paths(store_path, bundle, max_hops):
    import relate

    with relate.connect(str(store_path), read_only=True) as db:
        policy = db.execute(
            "MATCH (:Dataset)-[:HAS_PATH_POLICY]->(p:PathPolicy) "
            "RETURN p.key AS key, p.max_hops AS max_hops, p.version AS version"
        ).single()
        if policy["max_hops"] != max_hops or policy["version"] != POLICY:
            raise RuntimeError("store path policy does not match the build")
        for ids in bundle.cases.values():
            trace = ids.trace_key
            for fact, live in live_paths(db, trace, max_hops):
                verify_path(db, trace, policy["key"], fact, live)
