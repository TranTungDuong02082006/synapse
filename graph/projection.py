"""Build a private Synapse DB-1 projection from a verified v1 producer bundle."""
import math
from collections import Counter, defaultdict
from pathlib import Path

from .release import canonical, digest

LOADED_SOURCE_SHA256 = digest(Path(__file__).read_bytes())


def normalize_edges(edges):
    """Return signed ATTR rows and positive-mass outdegrees for a single trace."""
    by_target = defaultdict(list)
    for edge in edges:
        by_target[edge.target_id].append((edge.source_id, float(edge.weight)))
    rows = []
    outdegree = Counter()
    for target, parents in by_target.items():
        parents.sort()
        try:
            total = math.fsum(abs(weight) for _, weight in parents)
        except OverflowError as exc:
            raise ValueError(f"{target}: incoming absolute weight overflows") from exc
        if not math.isfinite(total):
            raise ValueError(f"{target}: nonfinite incoming absolute weight")
        masses = []
        for source, weight in parents:
            magnitude = abs(weight)
            mass = magnitude / total if total else 0.0
            if magnitude and not mass:
                raise ValueError(f"{target}: normalized weight underflows")
            cost = -math.log(mass) if mass else None
            rows.append((source, target, dict(weight=weight, abs_weight=magnitude,
                                              normalized_weight=mass, path_cost=cost)))
            masses.append(mass)
            if mass:
                outdegree[source] += 1
        if total and not math.isclose(math.fsum(masses), 1.0, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"{target}: normalized incoming mass differs from one")
    return rows, outdegree


class Projection:
    """Typed write groups shared by the writer and source reconciliation."""
    def __init__(self):
        self.nodes = defaultdict(list)
        self.relationships = defaultdict(list)

    def node(self, labels, key, **properties):
        if not key:
            raise ValueError(f'{labels}: missing key')
        self.nodes[labels].append(dict(key=key, **properties))
        return key

    def link(self, source_label, source, name, target_label, target, **properties):
        self.relationships[source_label, name, target_label].append(
            dict(src=source, dst=target, props=properties)
        )


SUBTYPE = dict(embedding='EmbNode', feature='FeatNode', error='ErrNode', logit='LogitNode')


def project(bundle):
    from .contract import stable_key

    ds = bundle.dataset
    graph = Projection()
    config = canonical(ds.tracing)
    config_sha = digest(config.encode())
    dataset_key = graph.node('Dataset', stable_key('dataset', ds.dataset_id),
                             dataset_id=ds.dataset_id, source=ds.source, schema_version=ds.schema_version,
                             dataset_sha256=bundle.dataset_sha256, seed=ds.seed,
                             tracing_json=config, tracing_sha256=config_sha)
    graph.node('Model', bundle.model_key, **ds.model.model_dump())
    graph.node('Tokenizer', bundle.tokenizer_key, **ds.tokenizer.model_dump())
    graph.node('Transcoder', bundle.dictionary_key, variant=bundle.dictionary_variant,
               model_key=bundle.model_key, **ds.transcoder.model_dump())
    seen_features = set()
    for case_index, case in enumerate(ds.cases):
        ids = bundle.cases[case.case_id]
        trace = ids.trace_key
        graph.node('Conversation', ids.case_key, case_id=case.case_id, correct=case.correct,
                   title=case.title, expected_answer=case.expected_answer, actual_answer=case.actual_answer)
        graph.link('Dataset', dataset_key, 'HAS_CASE', 'Conversation', ids.case_key)
        graph.node('TraceRun', trace, case_id=case.case_id, eta=case.eta, logit_node_id=case.logit_node_id,
                   input_token_ids=case.input_token_ids, tracing_sha256=config_sha,
                   source_locator=f'dataset-v1.json#/cases/{case_index}', normalization_scope='retained_export_v1')
        graph.link('Conversation', ids.case_key, 'HAS_TRACE', 'TraceRun', trace)
        graph.link('TraceRun', trace, 'USES_MODEL', 'Model', bundle.model_key)
        graph.link('TraceRun', trace, 'USES_TOKENIZER', 'Tokenizer', bundle.tokenizer_key)
        graph.link('TraceRun', trace, 'USES_TRANSCODER', 'Transcoder', bundle.dictionary_key)
        graph.link('TraceRun', trace, 'TARGET', 'TraceNode', ids.node_keys[case.logit_node_id])
        for ordinal, turn in enumerate(case.turns):
            key = graph.node('Turn', ids.turn_keys[turn.turn_id], turn_id=turn.turn_id, role=turn.role,
                             text=turn.text, start=turn.span.start, end=turn.span.end)
            graph.link('Conversation', ids.case_key, 'HAS_TURN', 'Turn', key, ordinal=ordinal)
        for role, fact in [('old', case.old_fact), ('new', case.new_fact)]:
            turn_key = ids.turn_keys[fact.turn_id]
            key = graph.node('Fact', stable_key('fact', trace, role), role=role, text=fact.text,
                             turn_id=fact.turn_id, turn_key=turn_key, answer_token_id=fact.answer_token_id,
                             start=fact.span.start, end=fact.span.end)
            graph.link('TraceRun', trace, 'HAS_FACT', 'Fact', key)
            graph.link('Fact', key, 'IN_TURN', 'Turn', turn_key)
        rows, degrees = normalize_edges(case.edges)
        for node in case.nodes:
            key = ids.node_keys[node.node_id]
            graph.node(f'TraceNode:{SUBTYPE[node.kind]}', key, source_node_id=node.node_id, trace_key=trace,
                       traversable_outdegree=degrees[node.node_id], **node.model_dump(exclude={'node_id'}))
            graph.link('TraceRun', trace, 'HAS_NODE', 'TraceNode', key)
            if node.kind == 'feature':
                feature_key = bundle.feature_keys[node.feature_id]
                if feature_key not in seen_features:
                    seen_features.add(feature_key)
                    graph.node('Feature', feature_key, feature_id=node.feature_id, layer=node.layer,
                               feature_index=node.feature_index, dictionary_key=bundle.dictionary_key)
                    graph.link('Feature', feature_key, 'IN_DICTIONARY', 'Transcoder', bundle.dictionary_key)
                graph.link('TraceNode', key, 'INSTANCE_OF', 'Feature', feature_key)
        for source, target, attrs in rows:
            graph.link('TraceNode', ids.node_keys[source], 'ATTR', 'TraceNode', ids.node_keys[target], **attrs)
        for evidence in case.evidence:
            locator = ids.evidence_locators.get(evidence.evidence_id)
            key = graph.node('Intervention', ids.evidence_keys[evidence.evidence_id],
                             **evidence.model_dump(exclude={'before', 'after'}),
                             before_old=evidence.before.old, before_new=evidence.before.new,
                             after_old=evidence.after.old, after_new=evidence.after.new,
                             log_file=locator.filename if locator else None,
                             log_sha256=locator.sha256 if locator else None,
                             log_record_index=locator.record_index if locator else None)
            graph.link('TraceRun', trace, 'HAS_EVIDENCE', 'Intervention', key)
            graph.link('Intervention', key, 'TARGETS_TURN', 'Turn', ids.turn_keys[evidence.turn_id])
    return graph
