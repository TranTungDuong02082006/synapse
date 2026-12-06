"""Step 5: turn a finished run into the numbers the product shows (results.json).

Everything here is computed from the run files, never typed in. The Synapse variant is fixed up front
(`HEADLINE`, chosen on the first 40 conversations per family of discovery families); conversations with
index >= FRESH_FROM were generated afterwards and are reported separately as the confirmatory subset.
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .evaluate import MIN_EFFECT, load_rows, spearman, top1

HEADLINE = "synapse_feature"
FRESH_FROM = 40
METHODS = ("synapse_feature", "synapse_total", "lexical", "grad_x_input_abs", "attention", "grad_x_input", "random", "recency")
LABELS = {"synapse_feature": "Synapse (attribution graph)", "synapse_total": "Synapse (graph, all nodes)",
          "lexical": "Word match", "grad_x_input_abs": "Gradient × input (magnitude)", "grad_x_input": "Gradient × input (signed)",
          "attention": "Attention", "random": "Random", "recency": "Most recent turn"}


def index_of(case_id: str) -> int:
    return int(case_id.rsplit("-", 1)[1])


def boot(values, rng, n=1000):
    if not values:
        return None
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(n))
    return [sum(values) / len(values), means[int(0.025 * n)], means[int(0.975 * n)]]


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [p, (c - h) / d, (c + h) / d]


def diagnosis_table(rows, rng):
    table = {}
    for name in METHODS:
        if not rows or name not in rows[0]["scores"]:
            continue
        rho = [spearman(r["scores"][name], r["oracle"]) for r in rows]
        strong = [r for r in rows if max(r["oracle"]) >= MIN_EFFECT]
        hits = [top1(r["scores"][name], r["oracle"]) for r in strong]
        table[name] = {"label": LABELS[name], "rho": boot(rho, rng), "top1": boot(hits, rng), "n_rho": len(rho), "n_top1": len(hits)}
    return table


def paired_gap(rows, rng, a=HEADLINE):
    """Per-case rho of the headline method minus each baseline, with a bootstrap interval."""
    out = {}
    for name in ("lexical", "grad_x_input_abs", "attention", "grad_x_input"):
        gaps = [spearman(r["scores"][a], r["oracle"]) - spearman(r["scores"][name], r["oracle"]) for r in rows]
        out[name] = boot(gaps, rng)
    return out


def family_consistency(rows):
    """In how many families does the headline method beat every baseline on mean rho?"""
    wins, total = 0, 0
    for fam in sorted({r["family"] for r in rows}):
        sel = [r for r in rows if r["family"] == fam]
        if len(sel) < 3:
            continue
        mean = {n: sum(spearman(r["scores"][n], r["oracle"]) for r in sel) / len(sel)
                for n in ("synapse_feature", "lexical", "grad_x_input_abs", "attention", "grad_x_input")}
        total += 1
        wins += mean["synapse_feature"] > max(v for k, v in mean.items() if k != "synapse_feature")
    return {"families_won": wins, "families": total}


def repair_table(repair_rows, split_of, fresh_only=False):
    out = {}
    for split in ("discovery", "holdout"):
        sel = [r for r in repair_rows if split_of[r["case_id"]] == split and (not fresh_only or index_of(r["case_id"]) >= FRESH_FROM)]
        if not sel:
            continue
        totals = defaultdict(float)
        for r in sel:
            for k, v in r["results"].items():
                totals[k] += (v == "new") if isinstance(v, str) else v
        out[split] = {"n": len(sel), "policies": {k: wilson(v, len(sel)) for k, v in sorted(totals.items())}}
    return out


def build(run, seed=41, model="google/gemma-3-1b-it"):
    run = Path(run)
    rng = random.Random(0)
    behavior = [json.loads(l) for l in (run / "behavior.jsonl").read_text().splitlines()]
    rows = load_rows(run, traced_only=True)
    split_of = {r["case_id"]: r["split"] for r in behavior}
    repair_rows = [json.loads(l) for l in (run / "repair.jsonl").read_text().splitlines()] if (run / "repair.jsonl").exists() else []

    def usable(r):
        return r["no_correction"]["label"] == "old" and r["fresh"]["label"] == "new" and r["full"]["label"] in ("new", "old")

    behavior_summary = {}
    for split in ("discovery", "holdout"):
        sel = [r for r in behavior if r["split"] == split]
        good = [r for r in sel if usable(r)]
        behavior_summary[split] = {
            "conversations": len(sel), "readable": len(good),
            "stale": sum(r["full"]["label"] == "old" for r in good),
            "updated": sum(r["full"]["label"] == "new" for r in good),
            "twin_correct": [sum(r["no_correction"]["label"] == "old" for r in sel), sum(r["fresh"]["label"] == "new" for r in sel)]}
    per_family = Counter()
    stale_family = Counter()
    for r in behavior:
        if usable(r):
            per_family[r["family"]] += 1
            stale_family[r["family"]] += r["full"]["label"] == "old"

    diagnosis = {}
    for subset, pick in (("all", lambda r: True), ("stale", lambda r: r["chosen"] == "old")):
        for scope, scope_pick in (("all_cases", lambda r: True), ("fresh", lambda r: index_of(r["case_id"]) >= FRESH_FROM)):
            for split in ("discovery", "holdout"):
                sel = [r for r in rows if r["split"] == split and pick(r) and scope_pick(r)]
                if sel:
                    diagnosis[f"{split}/{subset}/{scope}"] = {
                        "n": len(sel), "methods": diagnosis_table(sel, rng),
                        "gap_vs_headline": paired_gap(sel, rng), "consistency": family_consistency(sel)}
    return {
        "study": {"id": run.name, "model": model, "seed": seed, "headline_method": HEADLINE, "fresh_from_index": FRESH_FROM,
                  "transcoder": "gemma-scope-2-1b-it width_16k_l0_small", "dtype": "bfloat16", "device": "Apple MPS",
                  "min_oracle_effect": MIN_EFFECT, "traced": len(rows)},
        "behavior": behavior_summary,
        "families": {f: {"readable": per_family[f], "stale": stale_family[f]} for f in sorted(per_family)},
        "diagnosis": diagnosis,
        "repair": {"all_cases": repair_table(repair_rows, split_of), "fresh": repair_table(repair_rows, split_of, True)},
        "labels": LABELS,
    }


if __name__ == "__main__":
    out = build(sys.argv[1])
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
    print("wrote", sys.argv[2])
