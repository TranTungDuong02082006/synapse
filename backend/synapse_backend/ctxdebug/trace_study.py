"""Step 2b: attribution-graph reliance for the cases in diagnosis.jsonl (resumable, stale failures first)."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from .lm import ChatLM, pick_device
from .synapse_trace import load_replacement, trace_turns
from .tasks import FAMILIES, build_case


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--limit", type=int)
    p.add_argument("--max-features", type=int, default=256)
    p.add_argument("--device")
    a = p.parse_args()
    run, device = Path(a.run), pick_device(a.device)
    rows = [json.loads(l) for l in (run / "diagnosis.jsonl").read_text().splitlines()]
    order = sorted(rows, key=lambda r: (r["chosen"] != "old", random.Random(r["case_id"]).random()))
    target = run / "synapse.jsonl"
    done = {json.loads(l)["case_id"] for l in target.read_text().splitlines()} if target.exists() else set()
    todo = [r for r in order if r["case_id"] not in done][: a.limit]
    lm = ChatLM(a.model, device)
    replacement = load_replacement(a.model, device)
    fams, started = {f.name: f for f in FAMILIES}, time.time()
    with target.open("a") as out:
        for n, row in enumerate(todo):
            conv = build_case(fams[row["family"]], int(row["case_id"].rsplit("-", 1)[1]), a.seed)
            rendered = lm.render(conv.turns)
            new_id, old_id = lm.first_token(conv.new), lm.first_token(conv.old)
            result = trace_turns(replacement, rendered.input_ids[0].tolist(), new_id, old_id, rendered.spans,
                                 len(conv.turns) - 1, a.max_features, device)
            out.write(json.dumps({"case_id": row["case_id"], **result}) + "\n")
            out.flush()
            if device == "mps":
                torch.mps.empty_cache()
            print(f"{n + 1}/{len(todo)} {row['case_id']} {result['seconds']:.0f}s elapsed {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
