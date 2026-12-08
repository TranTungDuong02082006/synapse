"""Does a mechanism signature learned in Relate from one set of families carry over to unseen families?

From the tuning families, Relate tells us which transcoder features sit in old-value turns of stale
conversations more often than in updated ones. Each held-out conversation is scored by the summed weight of
the features in its own old-value turns; the score is compared with chance and with simple structural
predictors (how many turns separate the correction from the question, whether a recap repeated the old
value). The answer margin is not a fair comparison here: it is the outcome itself.

    python -m graph.ctxdebug_signature backend/artifacts/ctxdebug data/graphs/ctxdebug/ctxdebug-v1.rl
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

from .relate import query


def auroc(positive, negative):
    if not positive or not negative:
        return None
    wins = sum((a > b) + 0.5 * (a == b) for a in positive for b in negative)
    return wins / (len(positive) * len(negative))


def _features(path, split):
    """Old-value-turn features per conversation, chosen without looking at the outcome.

    `pull` is the raw direction (negative = pushes toward the OLD value) and does not depend on what the
    model finally answered. The label-flipped `support` would leak the outcome into the score."""
    rows = query(path, """
        MATCH (c:Conv {split: $s})-[:HAS_TURN]->(t:Turn {grp: 'old_source'})-[u:USES]->(f:Feature)
        WHERE u.pull < 0 RETURN c.id, c.chosen, f.key""", s=split)
    by_conv, label = {}, {}
    for cid, chosen, key in rows:
        by_conv.setdefault(cid, set()).add(key)
        label[cid] = chosen
    for cid, chosen in query(path, "MATCH (c:Conv {split: $s}) RETURN c.id, c.chosen", s=split):
        label[cid] = chosen
        by_conv.setdefault(cid, set())
    return by_conv, label


def signature(path, train="discovery"):
    features, label = _features(path, train)
    n = {k: sum(1 for v in label.values() if v == k) for k in ("old", "new")}
    counts = {"old": {}, "new": {}}
    for cid, feats in features.items():
        for f in feats:
            counts[label[cid]][f] = counts[label[cid]].get(f, 0) + 1
    weights = {}
    for f in set(counts["old"]) | set(counts["new"]):
        stale = (counts["old"].get(f, 0) + 1) / (n["old"] + 2)
        updated = (counts["new"].get(f, 0) + 1) / (n["new"] + 2)
        weights[f] = math.log(stale / updated)
    return weights, n


def evaluate(path, meta, test="holdout", permutations=2000, seed=0):
    weights, n_train = signature(path, "discovery")
    features, label = _features(path, test)
    scores = {cid: sum(weights.get(f, 0.0) for f in feats) for cid, feats in features.items()}
    stale = [c for c, v in label.items() if v == "old"]
    updated = [c for c, v in label.items() if v == "new"]
    observed = auroc([scores[c] for c in stale], [scores[c] for c in updated])
    rng = random.Random(seed)
    ids, flags = list(label), [label[c] == "old" for c in label]
    hits = 0
    for _ in range(permutations):
        rng.shuffle(flags)
        pos = [scores[c] for c, f in zip(ids, flags) if f]
        neg = [scores[c] for c, f in zip(ids, flags) if not f]
        hits += auroc(pos, neg) >= observed
    boots = []
    for _ in range(500):
        pos = [scores[rng.choice(stale)] for _ in stale]
        neg = [scores[rng.choice(updated)] for _ in updated]
        boots.append(auroc(pos, neg))
    boots.sort()
    structural = {}
    for key in ("n_after", "n_before", "recap_before", "ack_mentions_old", "correction_ack_mentions_new"):
        values = {c: float(meta[c][key]) for c in label if c in meta}
        a = auroc([values[c] for c in stale if c in values], [values[c] for c in updated if c in values])
        structural[key] = None if a is None else max(a, 1 - a)  # best orientation: generous to the baseline
    return {"train_families": "discovery", "test_families": test, "stale": len(stale), "updated": len(updated),
            "features_with_weight": len(weights), "auroc": observed, "ci": [boots[12], boots[487]],
            "permutation_p": (hits + 1) / (permutations + 1), "structural_best_auroc": structural,
            "note": "Structural predictors are scored in their best direction, which favours them."}


def main():
    artifact, path = Path(sys.argv[1]), Path(sys.argv[2])
    bundle = json.loads((artifact / "bundle.json").read_text())
    meta = {c["id"]: c["meta"] for c in bundle["conversations"]}
    result = evaluate(path, meta)
    print(json.dumps(result, indent=1))
    (artifact / "signature.json").write_text(json.dumps(result, indent=1))
    import hashlib
    names = ("bundle.json", "results.json", "signature.json")
    (artifact / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((artifact / n).read_bytes()).hexdigest()}  {n}\n" for n in names))


if __name__ == "__main__":
    main()
