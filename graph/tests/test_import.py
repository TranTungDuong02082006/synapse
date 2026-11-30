"""DB-1 acceptance through the same staged builder used by the offline CLI."""
import math
from types import SimpleNamespace

import pytest


def edge(source, target, weight):
    return SimpleNamespace(source_id=source, target_id=target, weight=weight)


def test_normalization_includes_signed_off_span_and_zero_parents():
    from graph.importer import normalize_edges

    rows, outdegree = normalize_edges([
        edge('on', 'f', 2), edge('off', 'f', -6), edge('z', 'f', 0),
        edge('z', 'isolated', 0), edge('f', 'target', -1),
    ])
    attrs = {(src, dst): props for src, dst, props in rows}
    assert attrs['on', 'f']['path_cost'] == pytest.approx(-math.log(0.25))
    assert attrs['off', 'f']['weight'] == -6
    assert attrs['off', 'f']['abs_weight'] == 6
    assert attrs['off', 'f']['normalized_weight'] == 0.75
    for target in ('f', 'isolated'):
        assert attrs['z', target]['normalized_weight'] == 0
        assert attrs['z', target]['path_cost'] is None
    assert dict(outdegree) == {'on': 1, 'off': 1, 'f': 1}


@pytest.mark.parametrize('weights', [[1e308, 1e308], [5e-324, 1e308], [float('nan')]])
def test_normalization_rejects_unrepresentable_binary64(weights):
    from graph.importer import normalize_edges

    with pytest.raises(ValueError, match='target'):
        normalize_edges([edge(str(i), 'target', w) for i, w in enumerate(weights)])

import hashlib
import json
import os
from multiprocessing import get_context
from pathlib import Path

import relate

HANDOFF = Path(os.environ.get('SYNAPSE_BACKEND_HANDOFF', 'backend'))
PILOT = HANDOFF / 'artifacts/pilot'


def fixture_bundle(tmp_path):
    bundle = tmp_path / 'input'
    bundle.mkdir()
    raw = (HANDOFF / 'contracts/dataset-v1.example.json').read_bytes()
    (bundle / 'dataset-v1.json').write_bytes(raw)
    (bundle / 'SHA256SUMS').write_text(f'{hashlib.sha256(raw).hexdigest()}  dataset-v1.json\n')
    return bundle


def build(bundle, releases, **options):
    from graph.importer import build_staging
    return build_staging(bundle, releases, **options)


def read_manifest(stage):
    return json.loads((stage / 'manifest.json').read_text())


def row(db, query):
    return db.execute(query).fetchone()


def test_fixture_projection_and_staged_source_snapshot(tmp_path):
    bundle = fixture_bundle(tmp_path)
    original = (bundle / 'dataset-v1.json').read_bytes()

    def replace_input(stage):
        if stage == 'after_validation':
            (bundle / 'dataset-v1.json').write_bytes(b'changed after validation')

    releases = tmp_path / 'releases'
    stage = build(bundle, releases, profile='fixture', checkpoint=replace_input)
    assert stage.parent == releases / '.staging'
    assert not (releases / 'CURRENT').exists()
    assert (stage / 'source/dataset-v1.json').read_bytes() == original
    manifest = read_manifest(stage)
    assert manifest['status'] == 'verified_staging'
    assert manifest['file_hashes']['dataset-v1.json'] == hashlib.sha256(original).hexdigest()
    assert manifest['counts']['nodes']['TraceNode'] == 6
    assert manifest['counts']['relationships']['ATTR'] == 4
    assert manifest['counts']['nodes']['Feature'] == 1
    with relate.connect(str(stage / 'atlas.rl'), read_only=True) as db:
        assert row(db, 'MATCH (s:TraceNode)-[:ATTR]->(d:TraceNode) WHERE s.trace_key <> d.trace_key RETURN count(*) AS n')['n'] == 0
        assert row(db, 'MATCH (:FeatNode)-[:INSTANCE_OF]->(f:Feature) RETURN count(*) AS n')['n'] == 2
        assert row(db, 'MATCH (i:Intervention)-[:TARGETS_TURN]->(:Turn) RETURN i.log_ref AS log, i.delta AS delta') == {'log': 'fixture-only', 'delta': 2}
        assert row(db, 'MATCH (:TraceRun)-[:TARGET]->(:LogitNode) RETURN count(*) AS n')['n'] == 2
        assert row(db, 'MATCH (f:Fact)-[:IN_TURN]->(:Turn) RETURN count(*) AS n')['n'] == 4
        assert row(db, 'MATCH (n:EmbNode) RETURN n.traversable_outdegree AS degree')['degree'] == 1


@pytest.fixture
def active_release(tmp_path):
    bundle = fixture_bundle(tmp_path)
    releases = tmp_path / 'releases'
    stage = build(bundle, releases, profile='fixture')
    old = releases / 'previous'
    stage.rename(old)
    (releases / 'CURRENT').write_text('previous\n')
    return bundle, releases, old


@pytest.mark.parametrize('injection', ['after_nodes', 'mid_edge_batch', 'after_verification', 'before_publication'])
def test_failed_build_preserves_prior_store(active_release, injection):
    bundle, releases, old = active_release
    old_manifest = (old / 'manifest.json').read_bytes()
    old_digest = hashlib.sha256((old / 'atlas.rl').read_bytes()).hexdigest()

    def fail(phase):
        if phase == injection:
            raise RuntimeError(injection)

    with pytest.raises(RuntimeError, match=injection):
        build(bundle, releases, profile='fixture', checkpoint=fail)
    assert (releases / 'CURRENT').read_text() == 'previous\n'
    assert (old / 'manifest.json').read_bytes() == old_manifest
    assert hashlib.sha256((old / 'atlas.rl').read_bytes()).hexdigest() == old_digest
    with relate.connect(str(old / 'atlas.rl'), read_only=True) as db:
        assert row(db, 'MATCH (:TraceNode)-[:ATTR]->(:TraceNode) RETURN count(*) AS n')['n'] == 4
    assert not list((releases / '.staging').iterdir())


def test_conflicting_published_dataset_id(active_release):
    bundle, releases, old = active_release
    path = bundle / 'dataset-v1.json'
    raw = path.read_bytes() + b'\n'
    path.write_bytes(raw)
    (bundle / 'SHA256SUMS').write_text(f'{hashlib.sha256(raw).hexdigest()}  dataset-v1.json\n')
    with pytest.raises(ValueError, match='conflict'):
        build(bundle, releases, profile='fixture')
    assert (releases / 'CURRENT').read_text() == 'previous\n'


def test_active_pointer_must_resolve_within_releases(active_release):
    bundle, releases, old = active_release
    (releases / 'CURRENT').write_text('../outside\n')
    with pytest.raises(ValueError, match='CURRENT'):
        build(bundle, releases, profile='fixture')


def locked_builder(bundle, releases, acquired, allow_exit):
    def hold(phase):
        if phase == 'after_nodes':
            acquired.set()
            if not allow_exit.wait(15):
                raise RuntimeError('timed out holding writer')
    build(bundle, releases, profile='fixture', checkpoint=hold)


def test_concurrent_builder_is_excluded(tmp_path):
    bundle = fixture_bundle(tmp_path)
    releases = tmp_path / 'releases'
    ctx = get_context('spawn')
    acquired, allow_exit = ctx.Event(), ctx.Event()
    child = ctx.Process(target=locked_builder, args=(bundle, releases, acquired, allow_exit))
    child.start()
    try:
        assert acquired.wait(15)
        with pytest.raises(RuntimeError, match='builder'):
            build(bundle, releases, profile='fixture')
    finally:
        allow_exit.set()
        child.join(15)
    assert child.exitcode == 0
    assert len(list((releases / '.staging').iterdir())) == 1


def test_twice_measured_pilot(tmp_path):
    releases = tmp_path / 'releases'
    first, second = (build(PILOT, releases) for _ in range(2))
    assert first != second
    a, b = map(read_manifest, (first, second))
    assert a['fingerprint'] == b['fingerprint']
    assert a['counts'] == b['counts']
    assert a['recipe_sha256'] == b['recipe_sha256']
    assert a['counts']['nodes']['TraceNode'] == 420
    assert a['counts']['nodes']['Feature'] == 213
    assert a['counts']['nodes'].get('Intervention', 0) == 0
    assert a['counts']['relationships']['ATTR'] == 24304
    assert a['counts']['negative_attr'] == 9786
    assert a['counts']['correct_cases'] == 1
    assert len(a['counts']['traces']) == 1
    for filename in ('SHA256SUMS', 'dataset-v1.json', 'measurements.json'):
        assert (first / 'source' / filename).read_bytes() == (PILOT / filename).read_bytes()


def test_missing_endpoint_rolls_back_whole_batch():
    from graph.importer import write_relationships
    with relate.connect(':memory:') as db:
        db.execute("CREATE (:TraceNode {key: 'a'}), (:TraceNode {key: 'b'})")
        db.autocommit = False
        with pytest.raises(ValueError, match='ATTR'):
            write_relationships(db, ('TraceNode', 'ATTR', 'TraceNode'), [
                {'src': 'a', 'dst': 'b', 'props': {}},
                {'src': 'a', 'dst': 'absent', 'props': {}},
            ])
        assert row(db, 'MATCH ()-[:ATTR]->() RETURN count(*) AS n')['n'] == 0


def test_read_only_verification_detects_signed_weight_drift(tmp_path):
    from graph.importer import verify_store
    bundle = fixture_bundle(tmp_path)
    stage = build(bundle, tmp_path / 'releases', profile='fixture')
    manifest = read_manifest(stage)
    with relate.connect(str(stage / 'atlas.rl')) as writer:
        writer.execute('MATCH ()-[e:ATTR]->() SET e.weight = -e.weight')
    with pytest.raises(ValueError, match='fingerprint'):
        verify_store(stage / 'atlas.rl', manifest['fingerprint'])


def test_release_manifest_carries_reproducible_provenance(tmp_path):
    from graph.importer import SCHEMA
    from synapse_backend import contracts
    stage = build(fixture_bundle(tmp_path), tmp_path / 'releases', profile='fixture')
    manifest = read_manifest(stage)
    recipe = manifest['recipe']
    assert recipe['engine_version'] == '1.2.0'
    assert recipe['schema_sha256'] == hashlib.sha256(SCHEMA.read_bytes()).hexdigest()
    assert recipe['producer_contract_sha256'] == hashlib.sha256(Path(contracts.__file__).read_bytes()).hexdigest()
    assert recipe['producer_handoff_revision'] == '60fe37b'
    assert recipe['producer_lock_sha256'] == hashlib.sha256((HANDOFF / 'uv.lock').read_bytes()).hexdigest()
    assert recipe['normalization_scope'] == 'retained_export_v1'
    assert recipe['planned_max_hops'] == 6
    assert manifest['counts']['nodes']['Intervention'] == 1


def test_source_reconciliation_detects_evidence_moved_to_the_other_trace():
    from graph.importer import verify_source_counts
    from synapse_backend.contracts import Dataset
    ds = Dataset.model_validate_json((HANDOFF / 'contracts/dataset-v1.example.json').read_bytes())
    keys = {case.case_id: SimpleNamespace(trace_key=case.case_id) for case in ds.cases}
    counts = {'nodes': {'TraceNode': 6, 'Feature': 1, 'Intervention': 1},
              'relationships': {'ATTR': 4}, 'correct_cases': 1, 'negative_attr': 0, 'traces': {
                  'update-0': {'TraceNode': 3, 'ATTR': 2, 'HAS_EVIDENCE': 0},
                  'update-1': {'TraceNode': 3, 'ATTR': 2, 'HAS_EVIDENCE': 1}}}
    with pytest.raises(ValueError, match='update-0'):
        verify_source_counts(SimpleNamespace(dataset=ds, cases=keys, feature_keys={'f': 'feature'}), counts)


@pytest.mark.parametrize('relationship,damage', [
    ('INSTANCE_OF', 'delete'), ('INSTANCE_OF', 'wrong_source'), ('HAS_TURN', 'wrong_owner'),
    ('HAS_TURN', 'wrong_ordinal'), ('TARGETS_TURN', 'wrong_turn'), ('ATTR', 'wrong_dst'),
    ('ATTR', 'wrong_weight'),
])
def test_source_relationships_detect_projection_drift(tmp_path, monkeypatch, relationship, damage):
    from graph import importer

    project_original = importer.project

    def faulty_projection(bundle):
        graph = project_original(bundle)
        rows = next(rows for group, rows in graph.relationships.items() if group[1] == relationship)
        ids = bundle.cases['update-0']
        if damage == 'delete':
            rows.clear()
        elif damage == 'wrong_source':
            rows[0]['src'] = ids.node_keys['embedding']
        elif damage == 'wrong_owner':
            rows[0]['src'] = bundle.cases['update-1'].case_key
        elif damage == 'wrong_ordinal':
            rows[0]['props']['ordinal'] = 2
        elif damage == 'wrong_turn':
            rows[0]['dst'] = ids.turn_keys['t1']
        elif damage == 'wrong_dst':
            rows[0]['dst'] = ids.node_keys['logit']
        elif damage == 'wrong_weight':
            rows[0]['props']['weight'] /= 2
        return graph

    monkeypatch.setattr(importer, 'project', faulty_projection)
    releases = tmp_path / 'releases'
    with pytest.raises(ValueError, match=relationship):
        build(fixture_bundle(tmp_path), releases, profile='fixture')
    assert not list((releases / '.staging').iterdir())


def test_measured_builder_rejects_checksummed_fixture_before_staging(tmp_path):
    releases = tmp_path / 'releases'
    with pytest.raises(ValueError, match='source'):
        build(fixture_bundle(tmp_path), releases)
    assert not releases.exists()


def test_cached_imports_reject_edited_sources_in_disposable_process(tmp_path):
    import shutil
    import subprocess
    import sys
    import textwrap

    sandbox = tmp_path / 'checkout'
    graph_root = Path(__file__).resolve().parents[1]
    shutil.copytree(graph_root, sandbox / 'graph', ignore=shutil.ignore_patterns('__pycache__', 'tests'))
    shutil.copytree(HANDOFF / 'synapse_backend', sandbox / 'synapse_backend',
                    ignore=shutil.ignore_patterns('__pycache__'))
    bundle = fixture_bundle(tmp_path)
    script = textwrap.dedent('''
        import sys
        from pathlib import Path
        from graph.importer import build_staging

        bundle, releases = map(Path, sys.argv[1:])
        sources = [Path('graph/contract.py'), Path('synapse_backend/contracts.py')]
        for source in sources:
            original = source.read_bytes()
            def edit_then_fail(phase):
                if phase == 'after_validation':
                    source.write_bytes(original + b'\\n# changed after module import\\n')
                    raise LookupError('injected')
            try:
                build_staging(bundle, releases, profile='fixture', checkpoint=edit_then_fail)
            except LookupError:
                pass
            assert source.read_bytes() != original
            try:
                build_staging(bundle, releases, profile='fixture')
            except RuntimeError as exc:
                assert 'source' in str(exc) and source.name in str(exc), exc
            else:
                raise AssertionError(f'cached implementation accepted changed source: {source}')
            source.write_bytes(original)
        assert not releases.exists()
        import hashlib
        import json
        schema = Path('graph/schema.cypher')
        ddl = schema.read_bytes()
        def edit_ddl(phase):
            if phase == 'after_validation':
                schema.write_bytes(b'MALFORMED CYPHER')
        stage = build_staging(bundle, releases, profile='fixture', checkpoint=edit_ddl)
        recipe = json.loads((stage / 'manifest.json').read_text())['recipe']
        assert recipe['schema_sha256'] == hashlib.sha256(ddl).hexdigest()
    ''')
    subprocess.run([sys.executable, '-c', script, str(bundle), str(tmp_path / 'releases')],
                   check=True, cwd=sandbox)


@pytest.mark.parametrize('edit', ['after_import', 'before_import', 'changed_model_field', 'relaxed_model_config'])
def test_preloaded_producer_cannot_certify_different_validator_bytes(tmp_path, edit):
    import shutil
    import subprocess
    import sys
    import textwrap

    sandbox = tmp_path / 'checkout'
    shutil.copytree(Path(__file__).resolve().parents[1], sandbox / 'graph',
                    ignore=shutil.ignore_patterns('__pycache__', 'tests'))
    shutil.copytree(HANDOFF / 'synapse_backend', sandbox / 'synapse_backend',
                    ignore=shutil.ignore_patterns('__pycache__'))
    bundle = fixture_bundle(tmp_path)
    script = textwrap.dedent('''
        import sys
        from pathlib import Path
        edit, bundle, releases = sys.argv[1:]
        bundle, releases = Path(bundle), Path(releases)
        raw = (bundle / 'dataset-v1.json').read_bytes()
        source = Path('synapse_backend/contracts.py')
        original = source.read_text()
        changed = original.replace('def unique_case_ids(self):',
            'def unique_case_ids(self):\\n        raise ValueError("changed dataset validator")')
        if edit == 'changed_model_field':
            changed = original.replace('    seed: int', '    seed: str')
        if edit == 'relaxed_model_config':
            changed = original.replace('strict=True', 'strict=False')
        if edit != 'after_import':
            source.write_text(changed)
        from synapse_backend import contracts as application
        model = application.Dataset
        source.write_text(changed if edit == 'after_import' else original)
        try:
            from graph.importer import build_staging
            build_staging(bundle, releases, profile='fixture')
        except RuntimeError as exc:
            assert 'preloaded producer' in str(exc), exc
        else:
            raise AssertionError('cached producer accepted despite conflicting source or runtime')
        assert not releases.exists()
        assert application.Dataset is model
        if edit == 'after_import':
            assert model.model_validate_json(raw).dataset_id == 'test-fixture'
    ''')
    subprocess.run([sys.executable, '-c', script, edit, str(bundle), str(tmp_path / 'releases')],
                   check=True, cwd=sandbox)
