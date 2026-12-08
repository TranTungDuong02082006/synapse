"""Helpers that need neither torch nor a model, so tests and the report run in the default environment."""
from __future__ import annotations

import itertools
import re

TRANSCODER = "mwhanna/gemma-scope-2-1b-it/transcoder_all/width_16k_l0_small"


def classify(reply: str, old: str, new: str) -> str:
    """'new' | 'old' | 'other', by whole-word match on the first line of the reply."""
    first = reply.strip().splitlines()[0] if reply.strip() else ""
    norm = re.sub(r"[^a-z0-9 ]", "", first.lower())
    has_new = re.search(rf"\b{re.escape(new.lower())}\b", norm) is not None
    has_old = re.search(rf"\b{re.escape(old.lower())}\b", norm) is not None
    if has_new and not has_old:
        return "new"
    if has_old and not has_new:
        return "old"
    return "other"


def top_turns(scores, k):
    """Indices of the k highest scores; returns a list of equally-likely alternatives when ties straddle k."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    cut = scores[order[k - 1]]
    sure = [i for i in order if scores[i] > cut]
    tied = [i for i in order if scores[i] == cut]
    need = k - len(sure)
    if need == len(tied):
        return [tuple(sorted(sure + tied))]
    return [tuple(sorted(sure + list(c))) for c in itertools.combinations(tied, need)]


def delete_turns(turns, indices):
    """Really remove turns. A user turn leaves with the reply that answered it; an assistant turn with its prompt.
    The final question is never removed, and the result still alternates user/assistant."""
    drop, last = set(), len(turns) - 1
    for i in indices:
        if i >= last:
            continue
        drop.update({i, i + 1} if turns[i].role == "user" else {i - 1, i})
    drop.discard(last)
    return [t for i, t in enumerate(turns) if i not in drop]
