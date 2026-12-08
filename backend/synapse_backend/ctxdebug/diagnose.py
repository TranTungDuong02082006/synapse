"""Step 2: score every turn with the oracle and every diagnoser on cases the model can read.

    python -m synapse_backend.ctxdebug.diagnose --model ... --behavior RUN/behavior.jsonl --out RUN
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .diagnosers import (group_effects, attention_scores, gradient_scores, lexical_scores, oracle_effects, random_scores,
                         recency_scores)
from .lm import ChatLM
from .tasks import build_case, FAMILIES, turn_groups


def usable(row) -> bool:
    return (row["no_correction"]["label"] == "old" and row["fresh"]["label"] == "new"
            and row["full"]["label"] in ("new", "old"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--limit", type=int)
    p.add_argument("--device")
    a = p.parse_args()
    run = Path(a.run)
    rows = [json.loads(l) for l in (run / "behavior.jsonl").read_text().splitlines()]
    rows = [r for r in rows if usable(r)][: a.limit]
    fams = {f.name: f for f in FAMILIES}
    lm = ChatLM(a.model, a.device)
    out, started = [], time.time()
    for n, row in enumerate(rows):
        index = int(row["case_id"].rsplit("-", 1)[1])
        conv = build_case(fams[row["family"]], index, a.seed)
        assert (conv.old, conv.new) == (row["old"], row["new"])
        chosen, count = row["full"]["label"], len(conv.turns) - 1
        new_id, old_id = lm.first_token(conv.new), lm.first_token(conv.old)
        rendered = lm.render(conv.turns)
        m_full = lm.margin(rendered.input_ids, new_id, old_id)
        signed, absolute = gradient_scores(lm, rendered, new_id, old_id, chosen, count)
        groups = turn_groups(conv)
        out.append({
            "groups": groups, "group_oracle": group_effects(lm, conv, groups, new_id, old_id, chosen, m_full),
            "case_id": conv.case_id, "family": conv.family, "split": row["split"], "chosen": chosen,
            "kinds": [t.kind for t in conv.turns[:-1]], "m_full": m_full,
            "oracle": oracle_effects(lm, conv, new_id, old_id, chosen, m_full),
            "scores": {"random": random_scores(count, conv.case_id), "recency": recency_scores(count),
                       "lexical": lexical_scores(conv, chosen), "attention": attention_scores(lm, rendered, count),
                       "grad_x_input": signed, "grad_x_input_abs": absolute},
        })
        if n % 25 == 0:
            print(f"{n}/{len(rows)} {time.time() - started:.0f}s", flush=True)
    (run / "diagnosis.jsonl").write_text("\n".join(json.dumps(r) for r in out) + "\n")


if __name__ == "__main__":
    main()
