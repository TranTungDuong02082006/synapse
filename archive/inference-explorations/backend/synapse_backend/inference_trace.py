"""Export both service logits from one Circuit Tracer graph."""

from collections import defaultdict
from copy import copy
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from statistics import mean
from typing import NamedTuple

from .inference_contracts import Candidate, InferenceTrace, TraceEdge, TraceNode, TracePath, TraceSource, TraceTarget
from .shipping_cases import SERVICES
from .verify_inference_bundle import validate_trace


@dataclass(frozen=True)
class AttributionSlice:
    input_tokens: list[int]
    logit_tokens: list[int]
    n_layers: int
    features: list[tuple[int, int, int]]
    retained_nodes: set[int]
    # Each edge is (source column, destination row, signed weight).
    edges: list[tuple[int, int, float]]
    activations: list[float] | None = None


@dataclass(frozen=True)
class ExportedTrace:
    trace: InferenceTrace
    candidates: list[Candidate]
    site_activations: dict[str, float] = field(default_factory=dict)


class Route(NamedTuple):
    score: float
    nodes: tuple[str, ...]


def route_order(route):
    return (-abs(route.score), len(route.nodes), route.nodes)


def best_routes(starts, order, adjacency):
    routes = defaultdict(dict)
    for node_id in starts:
        routes[node_id][True] = Route(1.0, (node_id,))
    for node_id in order:
        for route in routes.get(node_id, {}).values():
            for neighbor, normalized_weight in adjacency.get(node_id, ()):
                score = route.score * normalized_weight
                if score == 0:
                    continue
                path = Route(score, (*route.nodes, neighbor))
                sign = score > 0
                previous = routes[neighbor].get(sign)
                if previous is None or route_order(path) < route_order(previous):
                    routes[neighbor][sign] = path
    return routes


def signed_paths(nodes, edges, sources, targets, eligible_nodes):
    """Keep the strongest routes of each sign, including routes via each hook site."""
    predecessors = {node.node_id: [] for node in nodes}
    incoming_strength = defaultdict(float)
    for edge in edges:
        predecessors[edge.target_id].append(edge.source_id)
        incoming_strength[edge.target_id] += abs(edge.weight)
    try:
        order = list(TopologicalSorter(predecessors).static_order())
    except CycleError as error:
        raise ValueError("Retained attribution graph contains a cycle") from error
    outgoing, incoming = defaultdict(list), defaultdict(list)
    for edge in edges:
        if edge.weight:
            weight = edge.weight / incoming_strength[edge.target_id]
            outgoing[edge.source_id].append((edge.target_id, weight))
            incoming[edge.target_id].append((edge.source_id, weight))

    tails = {target.node_id: best_routes([target.node_id], reversed(order), incoming) for target in targets}
    paths = []
    for source in sources:
        starts = [node.node_id for node in nodes
                  if node.kind == "embedding" and source.start <= node.position < source.end]
        heads = best_routes(starts, order, outgoing)
        for target in targets:
            retained = {route.nodes: route for route in heads.get(target.node_id, {}).values()}
            for node_id in eligible_nodes:
                best = {}
                for head in heads.get(node_id, {}).values():
                    for tail in tails[target.node_id].get(node_id, {}).values():
                        score = head.score * tail.score
                        if score:
                            path = Route(score, head.nodes + tail.nodes[-2::-1])
                            sign = score > 0
                            if sign not in best or route_order(path) < route_order(best[sign]):
                                best[sign] = path
                for route in best.values():
                    retained.setdefault(route.nodes, route)
            for route in sorted(retained.values(), key=route_order):
                paths.append(TracePath(
                    path_id=f"path-{len(paths) + 1}", source_role=source.source_role,
                    target_service=target.service, node_ids=list(route.nodes), signed_score=route.score,
                ))
    return paths


def export_attribution_slice(graph, probe, sources, *, sites=None):
    tokens = probe["prefix_token_ids"]
    service_to_token = probe["target_token_ids"]
    if graph.input_tokens != tokens:
        raise ValueError("Tracer changed the locked probe prefix")
    if set(service_to_token) != set(SERVICES) or len(set(service_to_token.values())) != 2:
        raise ValueError("Probe must identify distinct Ground and Express tokens")
    if len(graph.logit_tokens) != 2 or set(graph.logit_tokens) != set(service_to_token.values()):
        raise ValueError("Tracer returned different targets than the locked probe")
    if not tokens or graph.n_layers < 1 or probe["prediction_index"] != len(tokens) - 1:
        raise ValueError("Invalid trace layout or prediction position")

    size = len(tokens)
    embedding_start = len(graph.features) + graph.n_layers * size
    logit_start = embedding_start + size
    logit_ids = {token: logit_start + offset for offset, token in enumerate(graph.logit_tokens)}
    targets = [TraceTarget(service=service, token_id=service_to_token[service],
                           node_id=f"n{logit_ids[service_to_token[service]]}") for service in SERVICES]
    spans = [TraceSource.model_validate(source) for source in sources]
    approval_end = next((source.end - 1 for source in spans if source.source_role == "approval"), None)
    decision_position = probe["prediction_index"]
    positions = {approval_end: "approval_end", decision_position: "decision_prefix"}
    if sites is not None:
        if (set(sites) not in ({"status_token", "prefill_end"}, {"status_token", "prefill_end", "recap_service"},
                              {"status_token", "prefill_end", "decision_prefix"})
                or len(set(sites.values())) != len(sites)):
            raise ValueError("Experimental trace requires distinct positions")
        positions = {position: name for name, position in sites.items()}
    candidates, nodes, eligible = {}, [], []
    site_activations = {}
    for index in sorted(graph.retained_nodes | set(logit_ids.values())):
        node_id = f"n{index}"
        if not 0 <= index < logit_start + 2:
            raise ValueError("Retained attribution node is outside the graph")
        if index < len(graph.features):
            layer, position, feature = graph.features[index]
            if not (0 <= layer < graph.n_layers and 0 <= position < size):
                raise ValueError("Attribution feature is outside the model input")
            site = positions.get(position, "decision_prefix")
            candidate_id = f"{site}-l{layer}-f{feature}"
            candidates[candidate_id] = Candidate(candidate_id=candidate_id, layer=layer, feature_index=feature, site=site)
            nodes.append(TraceNode(node_id=node_id, kind="feature", position=position, candidate_id=candidate_id))
            if position in positions:
                eligible.append(node_id)
                if sites is not None and graph.activations is not None:
                    site_activations[candidate_id] = graph.activations[index]
        elif index < embedding_start:
            nodes.append(TraceNode(node_id=node_id, kind="error", position=(index - len(graph.features)) % size))
        elif index < logit_start:
            nodes.append(TraceNode(node_id=node_id, kind="embedding", position=index - embedding_start))
        else:
            nodes.append(TraceNode(node_id=node_id, kind="logit", position=decision_position))
    edges = [TraceEdge(source_id=f"n{source}", target_id=f"n{target}", weight=weight)
             for source, target, weight in sorted(graph.edges) if weight != 0]
    if any(source not in graph.retained_nodes or target not in graph.retained_nodes
           for source, target, weight in graph.edges if weight != 0):
        raise ValueError("Attribution edge references an unretained node")
    trace = InferenceTrace(
        prefix_token_ids=tokens, prediction_index=decision_position, sources=spans,
        nodes=nodes, edges=edges, targets=targets, paths=signed_paths(nodes, edges, spans, targets, eligible),
    )
    validate_trace(trace, candidates)
    return ExportedTrace(trace, list(candidates.values()), site_activations)


def pruned_attribution_slice(graph, probe, *, node_threshold, edge_threshold, sites, single_target=False):
    from circuit_tracer.graph import prune_graph

    tokens = graph.input_tokens.tolist()
    target_ids = [target.vocab_idx for target in graph.logit_targets]
    expected = set(probe["target_token_ids"].values())
    if (tokens != probe["prefix_token_ids"] or len(target_ids) != (1 if single_target else 2)
            or len(set(target_ids)) != len(target_ids) or not set(target_ids) <= expected):
        raise ValueError("Tracer changed the locked probe tokens or service targets")
    features = graph.active_features[graph.selected_features].tolist()
    n_layers = graph.cfg.n_layers
    dimension = len(features) + len(tokens) * (n_layers + 1) + len(target_ids)
    matrix = graph.adjacency_matrix
    if matrix.shape != (dimension, dimension) or not matrix.isfinite().all().item():
        raise ValueError("Unexpected or non-finite attribution matrix")
    if single_target:
        graph = copy(graph)
        graph.logit_probabilities = graph.logit_probabilities.new_ones(1)
    result = prune_graph(graph, node_threshold=node_threshold, edge_threshold=edge_threshold)
    node_mask = result.node_mask
    rows, columns = (result.edge_mask & node_mask[:, None] & node_mask[None, :]
                     & (matrix != 0)).nonzero(as_tuple=True)
    return AttributionSlice(
        input_tokens=tokens, logit_tokens=target_ids, n_layers=n_layers, features=features,
        retained_nodes=set(node_mask.nonzero().flatten().tolist()),
        edges=list(zip(columns.tolist(), rows.tolist(), matrix[rows, columns].tolist(), strict=True)),
        activations=graph.activation_values[graph.selected_features].tolist() if sites is not None else None,
    )


def export_dual_logit_graph(graph, probe, sources, *, node_threshold=0.8, edge_threshold=0.98, sites=None):
    retained = pruned_attribution_slice(graph, probe, node_threshold=node_threshold,
                                       edge_threshold=edge_threshold, sites=sites)
    return export_attribution_slice(retained, probe, sources, sites=sites)


def merge_target_slices(slices, probe):
    """Align independent logit traces by the original model coordinates."""
    tokens = probe["prefix_token_ids"]
    targets = [probe["target_token_ids"][service] for service in SERVICES]
    if (len(slices) != 2 or any(item.input_tokens != tokens or item.n_layers != slices[0].n_layers for item in slices)
            or {tuple(item.logit_tokens) for item in slices} != {(token,) for token in targets}):
        raise ValueError("Independent attribution must cover each locked logit once")
    activation = {tuple(feature): value for item in slices
                  for feature, value in zip(item.features, item.activations, strict=True)}
    features = sorted(activation)
    indices = {feature: index for index, feature in enumerate(features)}
    n_layers = slices[0].n_layers
    hidden = len(tokens) * (n_layers + 1)
    retained, weights = set(), defaultdict(list)
    for item in slices:
        remap = [indices[tuple(feature)] for feature in item.features]
        remap.extend(range(len(features), len(features) + hidden))
        remap.append(len(features) + hidden + targets.index(item.logit_tokens[0]))
        retained.update(remap[index] for index in item.retained_nodes)
        for source, target, weight in item.edges:
            weights[remap[source], remap[target]].append(weight)
    edges = [(source, target, mean(values)) for (source, target), values in weights.items()]
    return AttributionSlice(tokens, targets, n_layers, features, retained, edges, [activation[key] for key in features])


def export_independent_logit_graphs(graphs, probe, sources, *, node_threshold, edge_threshold, sites):
    slices = [pruned_attribution_slice(graph, probe, node_threshold=node_threshold, edge_threshold=edge_threshold,
                                       sites=sites, single_target=True) for graph in graphs]
    return export_attribution_slice(merge_target_slices(slices, probe), probe, sources, sites=sites)
