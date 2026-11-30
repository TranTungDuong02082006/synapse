"""Reference ranking from source JSON, without Relate or importer helpers."""
from collections import defaultdict
from fractions import Fraction
from math import fsum, log


def source_winner(case, role, max_hops, *, exhaustive=False):
    incoming = defaultdict(list)
    outgoing = defaultdict(list)
    for edge in case["edges"]:
        incoming[edge["target_id"]].append(abs(edge["weight"]))
        if edge["weight"]:
            outgoing[edge["source_id"]].append(edge)

    span = case[f"{role}_fact"]["span"]
    costs = {
        (src, edge["target_id"]): Fraction(-log(abs(edge["weight"]) / fsum(incoming[edge["target_id"]])))
        for src, edges in outgoing.items() for edge in edges
    }
    paths = [(Fraction(0), (n["node_id"],)) for n in case["nodes"]
             if n["kind"] == "embedding" and span["start"] <= n["position"] < span["end"]]
    winners = []
    for depth in range(1, max_hops + 1):
        expanded = []
        for cost, ids in paths:
            for edge in outgoing[ids[-1]]:
                target = edge["target_id"]
                candidate = cost + costs[ids[-1], target]
                expanded.append((candidate, (*ids, target)))
        if exhaustive:
            paths = expanded
        else:
            best = {}
            for candidate in sorted(expanded):
                best.setdefault(candidate[1][-1], candidate)
            paths = list(best.values())
        winners.extend((cost, depth, ids) for cost, ids in paths if ids[-1] == case["logit_node_id"])
    winner = min(winners, default=None)
    return (float(winner[0]), *winner[1:]) if winner is not None else None
