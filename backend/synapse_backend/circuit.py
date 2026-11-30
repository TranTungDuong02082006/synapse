"""Select a readable, directed view of a measured attribution circuit."""

from collections import defaultdict, deque
import json
from typing import Literal, NamedTuple
import zlib

from .contracts import Edge, Node

CircuitDensity = Literal["standard", "expanded"]


class CircuitLimits(NamedTuple):
    nodes: int
    edges: int
    target_inputs: int
    node_inputs: int
    upstream_rounds: int


CIRCUIT_LIMITS = {
    "standard": CircuitLimits(nodes=64, edges=128, target_inputs=9, node_inputs=4, upstream_rounds=3),
    "expanded": CircuitLimits(nodes=120, edges=280, target_inputs=14, node_inputs=6, upstream_rounds=4),
}


def select_circuit(nodes: list[Node], edges: list[Edge], target: str, turns, label, *,
                   focus=None, paths=(), anchor_spans=(), density: CircuitDensity = "standard", describe=None):
    limits = CIRCUIT_LIMITS["standard"]
    by_id = {node.node_id: node for node in nodes}
    if target not in by_id or (focus is not None and focus not in by_id):
        return None
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for edge in edges:
        if edge.weight and edge.source_id in by_id and edge.target_id in by_id:
            incoming[edge.target_id].append(edge)
            outgoing[edge.source_id].append(edge)

    def strongest(items):
        return sorted(items, key=lambda edge: (-abs(edge.weight), edge.source_id, edge.target_id))

    route_to_target = {target: None}
    queue = deque([target])
    while queue:
        for edge in strongest(incoming[queue.popleft()]):
            if edge.source_id not in route_to_target:
                route_to_target[edge.source_id] = edge
                queue.append(edge.source_id)
    if focus is not None and focus not in route_to_target:
        return None

    turn_index = {}
    for node in nodes:
        if node.position is None or node.kind == "logit":
            continue
        for index, turn in enumerate(turns):
            if turn["span"]["start"] <= node.position < turn["span"]["end"]:
                turn_index[node.node_id] = index
                break

    shown = {target: None}
    chosen = {}
    junction_id = None

    def include(edge):
        key = (edge.source_id, edge.target_id)
        if key in chosen:
            return True
        unseen = set(key) - shown.keys()
        if len(chosen) >= limits.edges or len(shown) + len(unseen) > limits.nodes:
            return False
        chosen[key] = edge
        for node_id in key:
            shown[node_id] = None
        return True

    def connect(node_id):
        route = []
        while edge := route_to_target[node_id]:
            route.append(edge)
            node_id = edge.target_id
        if len(shown) + len({e.source_id for e in route} - shown.keys()) > limits.nodes:
            return False
        if len(chosen) + sum((e.source_id, e.target_id) not in chosen for e in route) > limits.edges:
            return False
        return all(include(edge) for edge in reversed(route))

    if focus is not None and not connect(focus):
        if density == "standard":
            return None
        limits = CIRCUIT_LIMITS[density]
        if not connect(focus):
            return None

    if focus is None:
        # Prefer a measured feature where embedding nodes from two turns converge.
        anchor = turn_index
        if anchor_spans:
            anchor = {
                node.node_id: index
                for index, span in enumerate(anchor_spans)
                for node in nodes
                if node.position is not None and span["start"] <= node.position < span["end"]
            }
        best = None
        for edge in strongest(incoming[target]):
            feature = edge.source_id
            if by_id[feature].kind != "feature":
                continue
            sources = {}
            for source in strongest(incoming[feature]):
                index = anchor.get(source.source_id)
                if index is not None and by_id[source.source_id].kind == "embedding":
                    sources.setdefault(index, source)
            if len(sources) < 2:
                continue
            first, second = list(sources.values())[:2]
            score = abs(edge.weight) * min(abs(first.weight), abs(second.weight))
            if best is None or score > best[0]:
                best = (score, edge, first, second)
        if best:
            junction_id = best[1].source_id
            for edge in best[1:]:
                include(edge)

    def populate():
        if focus is not None:
            for edge in strongest(incoming[focus])[:limits.target_inputs]:
                include(edge)
            for edge in strongest(outgoing[focus])[:limits.target_inputs]:
                if edge.target_id in route_to_target and connect(edge.target_id):
                    include(edge)
        for path in paths:
            for edge in reversed(path):
                if edge.target_id not in shown or not include(edge):
                    break
        for edge in strongest(incoming[target])[:limits.target_inputs]:
            include(edge)
        explored = {target}
        for _ in range(limits.upstream_rounds):
            frontier = [node_id for node_id in shown if node_id not in explored]
            if not frontier or len(chosen) >= limits.edges:
                break
            for node_id in frontier:
                explored.add(node_id)
                for edge in strongest(incoming[node_id])[:limits.node_inputs]:
                    include(edge)
        for node_id in list(shown):
            for edge in strongest(outgoing[node_id]):
                if edge.target_id in shown:
                    include(edge)

    populate()
    if density == "expanded" and limits == CIRCUIT_LIMITS["standard"]:
        limits = CIRCUIT_LIMITS[density]
        populate()

    result_nodes = []
    for node_id in shown:
        node = by_id[node_id]
        result_nodes.append({
            "id": node_id, "kind": node.kind, "label": label(node),
            "layer": node.layer, "position": node.position, "feature_id": node.feature_id,
            "turn_index": turn_index.get(node_id),
            "incoming_count": len(incoming[node_id]), "outgoing_count": len(outgoing[node_id]),
            **(describe(node) if describe else {}),
        })
    result_edges = [
        {"id": f"circuit-edge:{edge.source_id}:{edge.target_id}", **edge.model_dump()}
        for edge in chosen.values()
    ]
    return {"target_id": target, "focus_id": focus, "junction_id": junction_id, "density": density,
            "nodes": result_nodes, "edges": result_edges,
            "total_nodes": len(nodes), "total_edges": len(edges)}


def edge_evidence(circuit, edge):
    nodes = {node["id"]: node for node in circuit["nodes"]}
    source = nodes[edge["source_id"]]
    target = nodes[edge["target_id"]]
    return {
        "id": edge["id"], "kind": "edge", "label": f'{source["label"]} → {target["label"]}',
        "detail": f'Local signed weight {edge["weight"]:+.5g}.',
        "source": source,
        "target": target,
        "weight": edge["weight"],
    }


def pack_circuit(nodes, edges, target, turns, label, describe=None):
    """Keep the last live graph available for navigation without holding model tensors."""
    return zlib.compress(json.dumps({
        "nodes": [node.model_dump() for node in nodes],
        "edges": [edge.model_dump() for edge in edges],
        "target": target,
        "turns": [{"span": turn["span"]} for turn in turns],
        "labels": {node.node_id: label(node) for node in nodes},
        "descriptions": {node.node_id: describe(node) for node in nodes} if describe else {},
    }, separators=(",", ":"), allow_nan=False).encode())


def expand_circuit(data, focus, density: CircuitDensity = "standard"):
    content = json.loads(zlib.decompress(data))
    nodes = [Node.model_validate(node) for node in content["nodes"]]
    edges = [Edge.model_validate(edge) for edge in content["edges"]]
    return select_circuit(nodes, edges, content["target"], content["turns"],
                          lambda node: content["labels"][node.node_id], focus=focus, density=density,
                          describe=lambda node: content.get("descriptions", {}).get(node.node_id, {}))
