"""Step 4: does a diagnosis help fix a stale answer?

The setting mirrors the product: a user flags a reply that used the old value. The app knows the wrong
value (from the reply) and the right one (from the user). It may then edit the conversation and ask again.

Policies, all edit-only (the model and its weights are untouched):
  generic_note        append "use the most recent information" to the question
  restate_correction  repeat the correction text right before the question
  delete_topK:<d>     delete the K turns diagnoser <d> says drive the wrong answer (and optionally restate)
  delete_*(labels)    delete turns chosen with the generator's labels: ceilings, not claims
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .evaluate import load_rows
from .common import classify, delete_turns, top_turns
from .lm import ChatLM
from .tasks import FAMILIES, Turn, build_case


def asks_again(lm: ChatLM, turns, old: str, new: str) -> str:
    return classify(lm.generate(lm.render(tuple(turns)).input_ids), old, new)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--diagnosers", default="random,lexical,attention,grad_x_input_abs")
    p.add_argument("--traced-only", action="store_true")
    p.add_argument("--device")
    a = p.parse_args()
    run = Path(a.run)
    rows = load_rows(run, traced_only=a.traced_only)
    failures = [r for r in rows if r["chosen"] == "old"]
    fams, lm = {f.name: f for f in FAMILIES}, ChatLM(a.model, a.device)
    names = a.diagnosers.split(",")
    out = []
    for row in failures:
        conv = build_case(fams[row["family"]], int(row["case_id"].rsplit("-", 1)[1]), a.seed)
        scores = row["scores"]
        # a diagnoser scores "support for the chosen (old) answer", so its top turns are the stale drivers
        results = {}
        turns = list(conv.turns)
        question = turns[-1]
        correction = next(t for t in turns if t.kind == "correction")

        def with_question(text):
            return turns[:-1] + [Turn(question.role, text, question.kind)]

        results["baseline"] = asks_again(lm, turns, conv.old, conv.new)
        results["generic_note"] = asks_again(lm, with_question("Use the most recent information. " + question.text), conv.old, conv.new)
        results["restate_correction"] = asks_again(lm, with_question(correction.text + " " + question.text), conv.old, conv.new)
        old_members = [i for i, g in enumerate(row["groups"]) if g == "old_source"]
        results["delete_old_source(labels)"] = asks_again(lm, delete_turns(turns, old_members), conv.old, conv.new)
        results["delete_distractors(labels)"] = asks_again(
            lm, delete_turns(turns, [i for i, g in enumerate(row["groups"]) if g == "other"]), conv.old, conv.new)
        for name in names + [n for n in scores if n.startswith("synapse")]:
            if name not in scores:
                continue
            for k in (1, 2):
                alts = top_turns(scores[name], k)
                fixed = 0.0
                both = 0.0
                for alt in alts:
                    edited = delete_turns(turns, alt)
                    fixed += asks_again(lm, edited, conv.old, conv.new) == "new"
                    restated = edited[:-1] + [Turn(question.role, correction.text + " " + question.text, question.kind)]
                    both += asks_again(lm, restated, conv.old, conv.new) == "new"
                results[f"delete_top{k}:{name}"] = fixed / len(alts)
                results[f"restate+delete_top{k}:{name}"] = both / len(alts)
        out.append({"case_id": row["case_id"], "family": row["family"], "split": row["split"], "results": results})
    (run / "repair.jsonl").write_text("\n".join(json.dumps(r) for r in out) + "\n")
    summarize(out)


def summarize(out):
    for split in ("discovery", "holdout"):
        sel = [r for r in out if r["split"] == split]
        if not sel:
            continue
        totals = defaultdict(float)
        for r in sel:
            for k, v in r["results"].items():
                totals[k] += (v == "new") if isinstance(v, str) else v
        print(f"\n[{split}] repair rate on {len(sel)} stale failures")
        for k, v in sorted(totals.items(), key=lambda kv: -kv[1]):
            print(f"  {k:36s} {v / len(sel):.2f}")


if __name__ == "__main__":
    main()
