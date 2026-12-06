"""Step 6: package a finished run as a release bundle: bundle.json + results.json + SHA256SUMS.

The bundle is everything the demo needs, so judges never need a model or a GPU:
conversations, the model's replies, per-turn scores from each diagnoser, the counterfactual effects,
the transcoder features behind each turn and the outcome of every repair edit that was tried.

    python -m synapse_backend.ctxdebug.export_bundle data/ctxdebug/runs/g1b-v2 backend/artifacts/ctxdebug
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from .evaluate import load_rows
from .report import HEADLINE, build as build_results
from .common import TRANSCODER
from .tasks import FAMILIES, build_case, turn_groups

SHOWN = ("synapse_feature", "lexical", "attention", "grad_x_input_abs")


def _lines(path):
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def export(run, out, seed=41, model="google/gemma-3-1b-it"):
    run, out = Path(run), Path(out)
    behavior = {r["case_id"]: r for r in _lines(run / "behavior.jsonl")}
    rows = {r["case_id"]: r for r in load_rows(run, traced_only=True)}
    traced = {r["case_id"]: r for r in _lines(run / "synapse.jsonl")}
    repair = {r["case_id"]: r["results"] for r in _lines(run / "repair.jsonl")}
    families = {f.name: f for f in FAMILIES}
    conversations = []
    for case_id, row in rows.items():
        conv = build_case(families[row["family"]], int(case_id.rsplit("-", 1)[1]), seed)
        flip = -1.0 if row["chosen"] == "old" else 1.0
        groups = turn_groups(conv)
        features = traced[case_id]["top_features"]
        turns = []
        for idx, turn in enumerate(conv.turns):
            entry = {"idx": idx, "role": turn.role, "kind": turn.kind, "group": groups[idx] if idx < len(groups) else "question",
                     "text": turn.text}
            if idx < len(groups):
                entry["oracle"] = round(row["oracle"][idx], 4)
                entry["scores"] = {name: round(row["scores"][name][idx], 6) for name in SHOWN}
                entry["features"] = [{"layer": f["layer"], "feature": f["feature"], "support": round(flip * f["influence"], 6)}
                                     for f in features[idx]]
            turns.append(entry)
        b = behavior[case_id]
        conversations.append({
            "id": case_id, "family": row["family"], "split": row["split"], "chosen": row["chosen"], "old": conv.old, "new": conv.new,
            "noun": conv.noun, "margin": round(row["m_full"], 3), "error_share": round(row["error_share"], 4),
            "replies": {"full": b["full"]["reply"], "no_correction": b["no_correction"]["reply"], "fresh": b["fresh"]["reply"]},
            "meta": b["meta"], "turns": turns,
            "repairs": {k: (v == "new") if isinstance(v, str) else round(v, 3) for k, v in repair.get(case_id, {}).items()}})
    conversations.sort(key=lambda c: c["id"])
    results = build_results(run, seed, model)
    out.mkdir(parents=True, exist_ok=True)
    bundle = {"schema": "ctxdebug-v1", "study": {**results["study"], "transcoder_name": TRANSCODER, "headline": HEADLINE},
              "conversations": conversations}
    (out / "bundle.json").write_text(json.dumps(bundle, separators=(",", ":")))
    (out / "results.json").write_text(json.dumps(results, indent=1))
    sums = "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in ("bundle.json", "results.json"))
    (out / "SHA256SUMS").write_text(sums)
    return len(conversations)


if __name__ == "__main__":
    print("exported", export(sys.argv[1], sys.argv[2]), "conversations")
