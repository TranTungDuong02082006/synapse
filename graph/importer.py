"""Build and reconcile a private Synapse DB-1 projection in Relate 1.2.0."""
import argparse
import hashlib
import json
import platform
from collections import Counter, defaultdict
from functools import partial
from importlib.metadata import version
from pathlib import Path

import relate

from . import contract, path_publication, paths, projection, release
from . import store as read_store
from .projection import normalize_edges, project
from .release import canonical, digest, private_stage, save_sources

BATCH_SIZE = 512
SCHEMA = Path(__file__).with_name('schema.cypher')
LOADED_SOURCE_SHA256 = digest(Path(__file__).read_bytes())


def _commit_rows(db, cypher, rows, counter, description, before_commit=None):
    try:
        cursor = db.execute(cypher, {'rows': rows})
        count = cursor.single()['created']
        if count != len(rows) or cursor.stats[counter] != len(rows):
            raise ValueError(f'{description}: expected {len(rows)} rows, created {count}')
        if before_commit:
            before_commit()
        db.commit()
    except BaseException:
        db.rollback()
        raise


def write_relationships(db, group, rows, before_commit=None):
    source, relationship, target = group
    cypher = (f'UNWIND $rows AS row MATCH (s:{source} {{key:row.src}}) '
              f'MATCH (d:{target} {{key:row.dst}}) CREATE (s)-[r:{relationship}]->(d) '
              'SET r = row.props RETURN count(r) AS created')
    _commit_rows(db, cypher, rows, 'relationships_created', relationship, before_commit)


def _write_nodes(db, graph):
    for labels, rows in graph.nodes.items():
        query = f'UNWIND $rows AS row CREATE (n:{labels}) SET n = row RETURN count(n) AS created'
        for start in range(0, len(rows), BATCH_SIZE):
            _commit_rows(db, query, rows[start:start + BATCH_SIZE], 'nodes_created', labels)


def _write_edges(db, graph, checkpoint):
    for group, rows in graph.relationships.items():
        for start in range(0, len(rows), BATCH_SIZE):
            hook = partial(checkpoint, 'mid_edge_batch') if group[1] == 'ATTR' and start == 0 else None
            write_relationships(db, group, rows[start:start + BATCH_SIZE], hook)


def write_store(path, graph, ddl, checkpoint, derive=None):
    with relate.connect(str(path)) as db:
        db.autocommit = False
        try:
            for statement in ddl.split(';'):
                if statement.strip():
                    db.execute(statement)
            db.commit()
        except BaseException:
            db.rollback()
            raise
        _write_nodes(db, graph)
        checkpoint('after_nodes')
        _write_edges(db, graph, checkpoint)
        if derive is not None:
            derived = derive(db)
            _write_nodes(db, derived)
            _write_edges(db, derived, checkpoint)
            return derived


def _properties(values):
    # Cypher represents a null property by its absence.
    return {key: value for key, value in values.items() if value is not None}


def _record_hash(record):
    return hashlib.sha256(canonical(record).encode()).digest()


def _fingerprint(hashes):
    # Each per-record digest has fixed length. Preserve duplicates and ignore engine order/IDs.
    return digest(b''.join(sorted(hashes)))


def source_fingerprint(graph):
    hashes = []
    for labels, rows in graph.nodes.items():
        for props in rows:
            hashes.append(_record_hash(['node', sorted(labels.split(':')), _properties(props)]))
    for (_, relation, _), rows in graph.relationships.items():
        for row in rows:
            hashes.append(_record_hash(['edge', row['src'], relation, row['dst'], _properties(row['props'])]))
    return _fingerprint(hashes)


def source_relationships(bundle):
    """Enumerate directed relationship identities from source records independently of write rows.

    HAS_TURN carries the producer's list order. ATTR carries the exact signed binary64 weight.
    The final tuple field is unused on structural relationships.
    """
    from .contract import stable_key

    dataset_key = stable_key('dataset', bundle.dataset.dataset_id)
    for feature_key in bundle.feature_keys.values():
        yield feature_key, 'IN_DICTIONARY', bundle.dictionary_key, None
    for case in bundle.dataset.cases:
        ids = bundle.cases[case.case_id]
        trace = ids.trace_key
        yield dataset_key, 'HAS_CASE', ids.case_key, None
        yield ids.case_key, 'HAS_TRACE', trace, None
        yield trace, 'TARGET', ids.node_keys[case.logit_node_id], None
        yield trace, 'USES_MODEL', bundle.model_key, None
        yield trace, 'USES_TOKENIZER', bundle.tokenizer_key, None
        yield trace, 'USES_TRANSCODER', bundle.dictionary_key, None
        for ordinal, turn in enumerate(case.turns):
            yield ids.case_key, 'HAS_TURN', ids.turn_keys[turn.turn_id], ordinal
        for role, fact in [('old', case.old_fact), ('new', case.new_fact)]:
            fact_key = stable_key('fact', trace, role)
            yield trace, 'HAS_FACT', fact_key, None
            yield fact_key, 'IN_TURN', ids.turn_keys[fact.turn_id], None
        for node in case.nodes:
            node_key = ids.node_keys[node.node_id]
            yield trace, 'HAS_NODE', node_key, None
            if node.kind == 'feature':
                yield node_key, 'INSTANCE_OF', bundle.feature_keys[node.feature_id], None
        for evidence in case.evidence:
            key = ids.evidence_keys[evidence.evidence_id]
            yield trace, 'HAS_EVIDENCE', key, None
            yield key, 'TARGETS_TURN', ids.turn_keys[evidence.turn_id], None
        for edge in case.edges:
            yield ids.node_keys[edge.source_id], 'ATTR', ids.node_keys[edge.target_id], edge.weight.hex()


def verify_store(path, expected_fingerprint, *, bundle=None, derived=None):
    """Reopen read-only and reconcile every stored label, property, endpoint and edge."""
    hashes = []
    node_labels, relationships = Counter(), Counter()
    traces = defaultdict(Counter)
    node_trace = {}
    negatives = correct = 0
    remaining = Counter(source_relationships(bundle)) if bundle is not None else None
    if derived is not None and remaining is not None:
        remaining.update(
            (row['src'], relation, row['dst'], row['props'].get('ordinal'))
            for (_, relation, _), rows in derived.relationships.items() for row in rows
        )
    with relate.connect(str(path), read_only=True) as db:
        for row in db.execute('MATCH (n) RETURN labels(n) AS labels, properties(n) AS props'):
            labels, props = row['labels'], row['props']
            hashes.append(_record_hash(['node', sorted(labels), props]))
            node_labels.update(labels)
            if 'Conversation' in labels:
                correct += int(props['correct'])
            if 'TraceNode' in labels:
                trace = props['trace_key']
                node_trace[props['key']] = trace
                traces[trace]['TraceNode'] += 1
                traces[trace][props['kind']] += 1
            if 'TraceRun' in labels:
                traces[props['key']]['TraceRun'] += 1
        query = 'MATCH (a)-[r]->(b) RETURN a.key AS src, type(r) AS rel, b.key AS dst, properties(r) AS props'
        for row in db.execute(query):
            src, rel, dst, props = (row[key] for key in ('src', 'rel', 'dst', 'props'))
            hashes.append(_record_hash(['edge', src, rel, dst, props]))
            relationships[rel] += 1
            if remaining is not None:
                detail = props.get('ordinal') if rel in ('HAS_TURN', 'STEP') else None
                if rel == 'ATTR':
                    weight = props.get('weight')
                    detail = weight.hex() if isinstance(weight, float) else None
                identity = src, rel, dst, detail
                if remaining[identity] == 0:
                    raise ValueError(f'{rel}: unexpected source relationship in store: {identity}')
                remaining[identity] -= 1
                if remaining[identity] == 0:
                    del remaining[identity]
            if rel == 'ATTR':
                if node_trace[src] != node_trace[dst]:
                    raise ValueError('ATTR crosses trace boundary')
                traces[node_trace[src]]['ATTR'] += 1
                negatives += int(props['weight'] < 0)
                traces[node_trace[src]]['negative_attr'] += int(props['weight'] < 0)
            elif src in traces:
                traces[src][rel] += 1
        if remaining:
            src, rel, dst, detail = next(iter(remaining))
            raise ValueError(f'{rel}: missing source relationship in store: {(src, dst, detail)}')
        fingerprint = _fingerprint(hashes)
        if fingerprint != expected_fingerprint:
            raise ValueError(f'logical fingerprint mismatch: {fingerprint} != {expected_fingerprint}')
        profile = None
        if node_trace:
            key = next(iter(node_trace))
            lookup = db.execute('PROFILE MATCH (n:TraceNode {key:$key}) RETURN n.key AS key', {'key': key})
            if lookup.single()['key'] != key:
                raise ValueError('trace node lookup returned the wrong key')
            profile = lookup.consume().plan
    counts = dict(nodes=dict(node_labels), relationships=dict(relationships), negative_attr=negatives,
                  correct_cases=correct, traces={key: dict(value) for key, value in traces.items()})
    return fingerprint, counts, profile


def verify_source_counts(bundle, counts):
    """Independently reconcile the source by trace, including cases without evidence or edges."""
    cases = bundle.dataset.cases
    for case in cases:
        trace = bundle.cases[case.case_id].trace_key
        actual = counts['traces'].get(trace, {})
        expected = {
            'TraceNode': len(case.nodes), 'ATTR': len(case.edges), 'HAS_EVIDENCE': len(case.evidence),
            'TraceRun': 1, 'HAS_NODE': len(case.nodes), 'HAS_FACT': 2, 'TARGET': 1,
            'negative_attr': sum(edge.weight < 0 for edge in case.edges),
            **Counter(node.kind for node in case.nodes),
        }
        for kind, want in expected.items():
            if actual.get(kind, 0) != want:
                raise ValueError(f"case {case.case_id} {kind}: source {want}, store {actual.get(kind, 0)}")
    expected = dict(Dataset=1, Model=1, Tokenizer=1, Transcoder=1,
                    Conversation=len(cases), TraceRun=len(cases), Fact=2 * len(cases),
                    Turn=sum(len(c.turns) for c in cases), Feature=len(bundle.feature_keys),
                    TraceNode=sum(len(c.nodes) for c in cases), Intervention=sum(len(c.evidence) for c in cases))
    for label, want in expected.items():
        actual = counts['nodes'].get(label, 0)
        if actual != want:
            raise ValueError(f'{label}: source {want}, store {actual}')
        counts['nodes'][label] = actual


def build_recipe(schema, engine, profile, max_hops=None):
    graph_sources = {
        Path(__file__): LOADED_SOURCE_SHA256,
        Path(contract.__file__): contract.LOADED_SOURCE_SHA256,
        Path(projection.__file__): projection.LOADED_SOURCE_SHA256,
        Path(release.__file__): release.LOADED_SOURCE_SHA256,
    }
    if max_hops is not None:
        graph_sources.update({
            Path(paths.__file__): paths.LOADED_SOURCE_SHA256,
            Path(path_publication.__file__): path_publication.LOADED_SOURCE_SHA256,
            Path(read_store.__file__): read_store.LOADED_SOURCE_SHA256,
            paths.FRONTIER: digest(paths.FRONTIER_QUERY.encode()),
        })
    contract_file = contract.PRODUCER_SOURCE_FILE
    contract_hash = contract.PRODUCER_SOURCE_SHA256
    for path, loaded in graph_sources.items():
        if digest(path.read_bytes()) != loaded:
            raise RuntimeError(f'loaded source differs from {path}; start a fresh importer process')
    producer_source = contract_file.read_bytes()
    if digest(producer_source) != contract_hash:
        raise RuntimeError(f'loaded source differs from {contract_file}; start a fresh importer process')
    contract.verify_producer_source(producer_source)
    producer_root = contract_file.parent.parent
    lock = producer_root / 'uv.lock'
    dataset_schema = producer_root / 'contracts/dataset-v1.schema.json'
    recipe = dict(engine_version=engine, python_version=platform.python_version(), profile=profile,
                schema_sha256=digest(schema), normalization_scope='retained_export_v1',
                algorithm_version='db1_projection_v1', planned_max_hops=6,
                producer_handoff_revision='60fe37b' if contract_hash == contract.REVIEWED_PRODUCER_SHA256 else None,
                producer_contract_sha256=contract_hash,
                producer_schema_sha256=digest(dataset_schema.read_bytes()) if dataset_schema.is_file() else None,
                producer_lock_sha256=digest(lock.read_bytes()) if lock.is_file() else None,
                importer_sources={path.name: loaded for path, loaded in graph_sources.items()})
    if max_hops is not None:
        recipe.pop('planned_max_hops')
        recipe.update(algorithm_version=paths.POLICY, max_hops=max_hops,
                      frontier_edge_budget=paths.EDGE_BUDGET)
    return recipe


def build_staging(bundle_dir, releases_dir, *, profile='measured', max_hops=None, checkpoint=lambda phase: None,
                  reuse_db2=False):
    """Return a verified private staging directory. The builder never promotes it."""
    engine = version('relate-db')
    if engine != '1.2.0':
        raise RuntimeError(f'DB-1 requires relate-db==1.2.0, found {engine}')
    if max_hops is not None and (type(max_hops) is not int or max_hops not in paths.SUPPORTED_MAX_HOPS):
        raise ValueError(f'DB-2 max_hops must be one of {paths.SUPPORTED_MAX_HOPS}')
    schema = SCHEMA.read_bytes()
    if max_hops is not None:
        schema += path_publication.DDL.encode()
    recipe = build_recipe(schema, engine, profile, max_hops)
    recipe_sha256 = digest(canonical(recipe).encode())
    bundle_dir = Path(bundle_dir)
    bundle = contract.validate_bundle(bundle_dir / 'dataset-v1.json', bundle_dir / 'SHA256SUMS', profile=profile)
    checkpoint('after_validation')
    manifest_sha256 = digest(bundle.manifest_bytes)
    if reuse_db2 and max_hops is not None:
        for cached in sorted(Path(releases_dir).glob('.staging/db1-*/manifest.json'), reverse=True):
            try:
                meta = json.loads(cached.read_text(encoding='utf-8'))
                if not isinstance(meta, dict):
                    continue
                if (meta.get('status'), meta.get('recipe_sha256'), meta.get('checksum_manifest_sha256')) != (
                    'verified_staging', recipe_sha256, manifest_sha256
                ):
                    continue
                with read_store.open_read_store(cached.parent / 'atlas.rl') as db:
                    if db.dataset_id() == bundle.dataset.dataset_id:
                        return cached.parent
            except (OSError, ValueError, RuntimeError):
                continue
    with private_stage(releases_dir, bundle) as stage:
        save_sources(stage, bundle)
        graph = project(bundle)
        store = stage / 'atlas.rl'
        derive = None if max_hops is None else lambda db: path_publication.project_paths(db, bundle, max_hops)
        derived = write_store(store, graph, schema.decode(), checkpoint, derive)
        if derived is not None:
            for label, rows in derived.nodes.items():
                graph.nodes[label].extend(rows)
            for group, rows in derived.relationships.items():
                graph.relationships[group].extend(rows)
        expected = source_fingerprint(graph)
        fingerprint, counts, lookup = verify_store(store, expected, bundle=bundle, derived=derived)
        verify_source_counts(bundle, counts)
        if derived is not None:
            read_store.verify_release_cases(store, bundle.dataset.dataset_id, bundle.cases, max_hops)
        checkpoint('after_verification')
        manifest = dict(status='verified_staging', build_id=stage.name, dataset_id=bundle.dataset.dataset_id,
                        dataset_sha256=bundle.dataset_sha256, file_hashes=dict(bundle.file_hashes),
                        checksum_manifest_sha256=manifest_sha256, recipe=recipe,
                        recipe_sha256=recipe_sha256, counts=counts,
                        fingerprint=fingerprint, trace_node_lookup_profile=lookup)
        (stage / 'manifest.json').write_text(json.dumps(manifest, sort_keys=True, indent=2) + '\n',
                                             encoding='utf-8')
        checkpoint('before_publication')
        return stage


def main():
    parser = argparse.ArgumentParser(description='Build a verified private Relate staging store')
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--releases', type=Path, required=True)
    parser.add_argument('--db2', dest='max_hops', type=int, choices=paths.SUPPORTED_MAX_HOPS, nargs='?',
                        const=paths.DEFAULT_MAX_HOPS, help='materialize DB-2 paths with the selected hop limit')
    args = parser.parse_args()
    print(build_staging(args.bundle, args.releases, max_hops=args.max_hops))


if __name__ == '__main__':
    main()
