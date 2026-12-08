"""Per-turn scores for "how much does this turn support the answer the model gave?".

Every diagnoser returns one float per turn (higher = more responsible). The oracle is the
counterfactual: replace the turn with a placeholder and see how far the answer margin falls.
"""
from __future__ import annotations

import random
import re

import torch

from .lm import ChatLM
from .tasks import Conversation


def support_sign(chosen: str) -> int:
    return 1 if chosen == "new" else -1


def oracle_effects(lm: ChatLM, conv: Conversation, new_id: int, old_id: int, chosen: str, m_full: float) -> list[float]:
    """effect_i = sign * (m_full - m_without_turn_i). Large positive: turn i drives the chosen answer."""
    sign = support_sign(chosen)
    effects = []
    for i in range(len(conv.turns) - 1):  # the final question is not a candidate
        ids = lm.render(lm.ablate(conv.turns, i)).input_ids
        effects.append(sign * (m_full - lm.margin(ids, new_id, old_id)))
    return effects


def group_effects(lm: ChatLM, conv: Conversation, groups, new_id: int, old_id: int, chosen: str, m_full: float) -> dict:
    """Ablate a whole group at once so redundant carriers of the same fact cannot hide each other."""
    sign, out = support_sign(chosen), {}
    for name in ("old_source", "correction", "other"):
        members = [i for i, g in enumerate(groups) if g == name]
        if not members:
            out[name] = 0.0
            continue
        turns = conv.turns
        for i in members:
            turns = lm.ablate(turns, i)
        out[name] = sign * (m_full - lm.margin(lm.render(turns).input_ids, new_id, old_id))
    return out


def span_sums(values: torch.Tensor, spans, count: int) -> list[float]:
    return [float(values[a:b].sum()) for a, b in spans[:count]]


def random_scores(n: int, seed: str) -> list[float]:
    rng = random.Random(seed)
    return [rng.random() for _ in range(n)]


def recency_scores(n: int) -> list[float]:
    return [float(i) for i in range(n)]


def lexical_scores(conv: Conversation, chosen: str) -> list[float]:
    value = conv.new if chosen == "new" else conv.old
    pattern = re.compile(rf"\b{re.escape(value)}\b", re.IGNORECASE)
    return [float(len(pattern.findall(t.text))) for t in conv.turns[:-1]]


@torch.no_grad()
def attention_scores(lm: ChatLM, rendered, count: int) -> list[float]:
    out = lm.model(input_ids=rendered.input_ids, output_attentions=True)
    mass = torch.stack([a[0, :, -1, :].float().mean(0) for a in out.attentions]).mean(0).cpu()  # [n]
    return span_sums(mass, rendered.spans, count)


def gradient_scores(lm: ChatLM, rendered, new_id: int, old_id: int, chosen: str, count: int):
    """Gradient x input of the signed margin, summed per turn (signed and absolute)."""
    emb = lm.model.get_input_embeddings()(rendered.input_ids).detach().float().requires_grad_(True)
    logits = lm.model(inputs_embeds=emb.to(lm.dtype)).logits[0, -1].float()
    (support_sign(chosen) * (logits[new_id] - logits[old_id])).backward()
    attribution = (emb.grad * emb).sum(-1)[0].detach().cpu()
    signed = span_sums(attribution, rendered.spans, count)
    absolute = span_sums(attribution.abs(), rendered.spans, count)
    return signed, absolute
