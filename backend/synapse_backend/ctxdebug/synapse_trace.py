"""Synapse diagnoser: per-turn reliance read from a transcoder attribution graph.

For one conversation we trace the next-token logits of the old and new answer with circuit-tracer and
Gemma Scope 2 transcoders. The graph's adjacency matrix holds A[target, source], the contribution of a
source node (token embedding, transcoder feature or reconstruction error) to a target's pre-activation.
Row-normalising by sum |A| turns each row into "share of this node explained by each source". Chaining
those shares gives the influence of every node on a chosen readout, here logit_new - logit_old.

Turn reliance sums that influence over the nodes that sit inside a turn's tokens.
"""
from __future__ import annotations

import time

import torch

from .common import TRANSCODER  # noqa: F401


def load_replacement(path: str, device: str, dtype: str = "bfloat16", transcoder: str = TRANSCODER):
    from circuit_tracer import ReplacementModel

    return ReplacementModel.from_pretrained(path, transcoder, backend="nnsight", dtype=getattr(torch, dtype),
                                            device=torch.device(device), lazy_encoder=False, lazy_decoder=False)


def signed_influence(adjacency: torch.Tensor, readout: torch.Tensor, steps: int = 80) -> torch.Tensor:
    """Influence of each node on `readout` (a weight vector over logit nodes), chaining row-normalised edges."""
    matrix = adjacency.float()
    shares = matrix / matrix.abs().sum(dim=1, keepdim=True).clamp_min(1e-12)
    influence = readout.clone()
    for _ in range(steps):
        updated = readout + influence @ shares
        if torch.allclose(updated, influence, atol=1e-7, rtol=0):
            break
        influence = updated
    return influence


def trace_turns(replacement, input_ids: list[int], new_id: int, old_id: int, spans, count: int,
                max_feature_nodes: int = 256, device: str = "mps", top_k: int = 8) -> dict:
    from circuit_tracer import attribute

    started = time.time()
    graph = attribute(input_ids, replacement, attribution_targets=torch.tensor([new_id, old_id], device=device),
                      batch_size=8, max_feature_nodes=max_feature_nodes)
    size, layers = len(input_ids), graph.cfg.n_layers
    features = graph.active_features[graph.selected_features].cpu()  # rows: layer, position, feature
    n_feat = features.shape[0]
    error_start = n_feat
    embedding_start = error_start + layers * size
    logit_start = embedding_start + size
    matrix = graph.adjacency_matrix.float().cpu()
    if matrix.shape[0] != logit_start + 2:
        raise RuntimeError(f"unexpected adjacency size {tuple(matrix.shape)} for {n_feat} features, {size} tokens")
    targets = [t.vocab_idx for t in graph.logit_targets]
    readout = torch.zeros(matrix.shape[0])
    readout[logit_start + targets.index(new_id)] = 1.0
    readout[logit_start + targets.index(old_id)] = -1.0
    influence = signed_influence(matrix, readout)

    feature_pos = features[:, 1].long()
    embed = influence[embedding_start:logit_start]
    err = influence[error_start:embedding_start].view(layers, size).sum(0)
    feat = torch.zeros(size).index_add_(0, feature_pos, influence[:n_feat])

    def per_turn(values, signed=True):
        return [float(values[a:b].sum() if signed else values[a:b].abs().sum()) for a, b in spans[:count]]

    # Share of the readout explained by reconstruction error (lower = the graph explains more of the model).
    absolute = matrix.abs()
    eta = float((absolute[:, error_start:embedding_start].sum(1) @ influence.abs()) / (absolute.sum(1) @ influence.abs()).clamp_min(1e-12))
    # The features that carry each turn's influence: the mechanism Relate aggregates across conversations.
    feature_influence = influence[:n_feat]
    top_features = []
    for a, b in spans[:count]:
        inside = ((feature_pos >= a) & (feature_pos < b)).nonzero().flatten()
        ranked = inside[feature_influence[inside].abs().argsort(descending=True)[:top_k]]
        top_features.append([{"layer": int(features[i, 0]), "feature": int(features[i, 2]), "position": int(features[i, 1]),
                              "influence": float(feature_influence[i])} for i in ranked.tolist()])
    return {
        "top_features": top_features,
        "scores": {"synapse_embed": per_turn(embed), "synapse_embed_abs": per_turn(embed, False),
                   "synapse_feature": per_turn(feat), "synapse_feature_abs": per_turn(feat, False),
                   "synapse_total": [a + b for a, b in zip(per_turn(embed), per_turn(feat))]},
        "n_features": n_feat, "tokens": size, "error_share": eta, "seconds": time.time() - started,
    }
