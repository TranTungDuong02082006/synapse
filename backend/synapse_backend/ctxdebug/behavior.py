"""Step 1: how does the model behave on every case and its two twins?

    python -m synapse_backend.ctxdebug.behavior --model data/models/gemma-3-1b-it --out data/ctxdebug/runs/g1b
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from .common import classify
from .lm import ChatLM
from .tasks import build_suite, twin_fresh, twin_no_correction


def run(lm: ChatLM, cases, split, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], 0
    started = time.time()
    for n, case in enumerate(cases):
        new_id, old_id = lm.first_token(case.new), lm.first_token(case.old)
        if new_id == old_id:
            skipped += 1
            continue
        row = {"case_id": case.case_id, "family": case.family, "split": split[case.case_id], "old": case.old,
               "new": case.new, "meta": case.meta}
        for name, conv, expect in (("full", case, "new"), ("no_correction", twin_no_correction(case), "old"),
                                   ("fresh", twin_fresh(case), "new")):
            rendered = lm.render(conv.turns)
            reply = lm.generate(rendered.input_ids)
            row[name] = {"reply": reply, "label": classify(reply, case.old, case.new), "expected": expect,
                         "margin": lm.margin(rendered.input_ids, new_id, old_id), "tokens": int(rendered.input_ids.shape[1])}
        rows.append(row)
        if n % 25 == 0:
            print(f"{n}/{len(cases)} {time.time() - started:.0f}s", flush=True)
    (out / "behavior.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return rows, skipped


def summarize(rows):
    for scope in ("discovery", "holdout"):
        sel = [r for r in rows if r["split"] == scope]
        print(f"\n[{scope}] n={len(sel)}")
        for name in ("full", "no_correction", "fresh"):
            c = Counter(r[name]["label"] for r in sel)
            ok = sum(1 for r in sel if r[name]["label"] == r[name]["expected"])
            print(f"  {name:14s} correct {ok}/{len(sel)}  {dict(c)}")
        usable = [r for r in sel if r["no_correction"]["label"] == "old" and r["fresh"]["label"] == "new"]
        c = Counter(r["full"]["label"] for r in usable)
        print(f"  twins both right: {len(usable)}  -> full: {dict(c)}")
    fam = Counter()
    for r in rows:
        if r["no_correction"]["label"] == "old" and r["fresh"]["label"] == "new":
            fam[(r["family"], r["full"]["label"])] += 1
    print("\nper family (twins right):")
    for f in sorted({k[0] for k in fam}):
        print(f"  {f:18s}", {lab: fam[(f, lab)] for lab in ("new", "old", "other")})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per-family", type=int, default=40)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--device")
    p.add_argument("--dtype", default="bfloat16")
    a = p.parse_args()
    cases, split = build_suite(a.per_family, a.seed)
    lm = ChatLM(a.model, a.device, a.dtype)
    rows, skipped = run(lm, cases, split, Path(a.out))
    print(f"skipped (colliding first token): {skipped}")
    summarize(rows)


if __name__ == "__main__":
    main()
