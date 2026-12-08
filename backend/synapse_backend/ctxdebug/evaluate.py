"""Step 3: how well does each diagnoser recover the oracle's most responsible turn?"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

MIN_EFFECT = 1.0  # logits: below this the counterfactual itself is too weak to be a ground truth


def load_rows(run, traced_only=False):
    """diagnosis.jsonl merged with synapse.jsonl. Synapse reads logit_new - logit_old, so its signed
    variants are flipped when the model chose the old answer: every score then means 'supports the chosen answer'."""
    run = Path(run)
    rows = [json.loads(l) for l in (run / "diagnosis.jsonl").read_text().splitlines()]
    traced = {}
    if (run / "synapse.jsonl").exists():
        for line in (run / "synapse.jsonl").read_text().splitlines():
            record = json.loads(line)
            traced[record["case_id"]] = record
    for row in rows:
        record = traced.get(row["case_id"])
        if record:
            flip = -1.0 if row["chosen"] == "old" else 1.0
            for name, values in record["scores"].items():
                row["scores"][name] = [v if name.endswith("_abs") else flip * v for v in values]
            row["error_share"] = record["error_share"]
    return [r for r in rows if "error_share" in r] if traced_only else rows


def top1(scores, oracle) -> float:
    """Credit for picking the oracle's top turn; ties share credit equally."""
    best = max(scores)
    tied = [i for i, s in enumerate(scores) if s == best]
    return (1 / len(tied)) if oracle.index(max(oracle)) in tied else 0.0


def rank_of(scores, target) -> int:
    return 1 + sum(1 for s in scores if s > scores[target]) + 0.5 * (sum(1 for s in scores if s == scores[target]) - 1)


def evaluate(rows, split, chosen=None):
    sel = [r for r in rows if r["split"] == split and max(r["oracle"]) >= MIN_EFFECT
           and (chosen is None or r["chosen"] == chosen)]
    table = {}
    for name in sel[0]["scores"] if sel else []:
        hits = [top1(r["scores"][name], r["oracle"]) for r in sel]
        mrr = [1 / rank_of(r["scores"][name], r["oracle"].index(max(r["oracle"]))) for r in sel]
        rng = random.Random(0)
        boots = sorted(sum(rng.choice(hits) for _ in hits) / len(hits) for _ in range(1000))
        table[name] = (sum(hits) / len(hits), boots[25], boots[975], sum(mrr) / len(mrr))
    return len(sel), table


def group_top1(row, name) -> float:
    names = ("old_source", "correction", "other")
    score = {g: sum(max(s, 0.0) for s, gg in zip(row["scores"][name], row["groups"]) if gg == g) for g in names}
    best = max(score.values())
    tied = [g for g in names if score[g] == best]
    oracle = max(names, key=lambda g: row["group_oracle"][g])
    return (1 / len(tied)) if oracle in tied else 0.0


def evaluate_groups(rows, split, chosen=None):
    sel = [r for r in rows if r["split"] == split and max(r["group_oracle"].values()) >= MIN_EFFECT
           and (chosen is None or r["chosen"] == chosen)]
    table = {}
    for name in sel[0]["scores"] if sel else []:
        hits = [group_top1(r, name) for r in sel]
        rng = random.Random(0)
        boots = sorted(sum(rng.choice(hits) for _ in hits) / len(hits) for _ in range(1000))
        table[name] = (sum(hits) / len(hits), boots[25], boots[975], 0.0)
    return len(sel), table


def _ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks, i = [0.0] * len(values), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2
        i = j + 1
    return ranks


def spearman(a, b):
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va, vb = sum((x - ma) ** 2 for x in ra), sum((y - mb) ** 2 for y in rb)
    return 0.0 if va == 0 or vb == 0 else cov / (va * vb) ** 0.5


def correlation_table(rows, split, chosen=None):
    """Mean per-case rank correlation between a method's turn scores and the counterfactual effects."""
    sel = [r for r in rows if r["split"] == split and (chosen is None or r["chosen"] == chosen)]
    table = {}
    for name in sel[0]["scores"] if sel else []:
        values = [spearman(r["scores"][name], r["oracle"]) for r in sel]
        rng = random.Random(0)
        boots = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(1000))
        table[name] = (sum(values) / len(values), boots[25], boots[975])
    return len(sel), table


def main(run, traced_only=False):
    rows = load_rows(run, traced_only)
    for split in ("discovery", "holdout"):
        for chosen in (None, "old"):
            n, table = evaluate(rows, split, chosen)
            label = "all" if chosen is None else "stale-answer failures"
            print(f"\n[{split}] {label}: n={n} (oracle effect >= {MIN_EFFECT})")
            for name, (acc, lo, hi, mrr) in sorted(table.items(), key=lambda kv: -kv[1][0]):
                print(f"  {name:18s} top1 {acc:.2f} [{lo:.2f},{hi:.2f}]  MRR {mrr:.2f}")
    for split in ("discovery", "holdout"):
        for chosen in (None, "old"):
            n, table = evaluate_groups(rows, split, chosen)
            label = "all" if chosen is None else "stale-answer failures"
            print(f"\n[{split}] GROUP-level source {label}: n={n}")
            for name, (acc, lo, hi, _) in sorted(table.items(), key=lambda kv: -kv[1][0]):
                print(f"  {name:18s} top1 {acc:.2f} [{lo:.2f},{hi:.2f}]")
    for split in ("discovery", "holdout"):
        for chosen in (None, "old"):
            n, table = correlation_table(rows, split, chosen)
            label = "all" if chosen is None else "stale-answer failures"
            print(f"\n[{split}] mean per-case Spearman with counterfactual effects, {label}: n={n}")
            for name, (m, lo, hi) in sorted(table.items(), key=lambda kv: -kv[1][0]):
                print(f"  {name:18s} rho {m:+.2f} [{lo:+.2f},{hi:+.2f}]")
    kinds = {}
    for r in rows:
        if max(r["oracle"]) >= MIN_EFFECT:
            k = r["kinds"][r["oracle"].index(max(r["oracle"]))]
            kinds[(r["chosen"], k)] = kinds.get((r["chosen"], k), 0) + 1
    print("\noracle driver by turn kind:", dict(sorted(kinds.items())))


if __name__ == "__main__":
    main(sys.argv[1], "--traced-only" in sys.argv)
