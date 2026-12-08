"""Print the README's results table from results.json (and signature.json) so prose never drifts from data.

    python -m synapse_backend.ctxdebug.readme_table backend/artifacts/ctxdebug
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .report import LABELS


def ci(v, f=lambda x: f"{x:+.2f}"):
    return f"{f(v[0])} [{f(v[1])}, {f(v[2])}]"


def pct(x):
    return f"{x * 100:.0f}%"


def main(folder):
    folder = Path(folder)
    r = json.loads((folder / "results.json").read_text())
    out = []
    b = r["behavior"]
    readable = sum(b[s]["readable"] for s in b)
    stale = sum(b[s]["stale"] for s in b)
    out.append(f"Gemma 3 1B IT, {sum(b[s]['conversations'] for s in b)} conversations, {readable} readable, "
               f"**{stale} answered with the superseded value ({pct(stale / readable)})**.\n")
    for key, title in (("holdout/stale/all_cases", "Held-out families"), ("holdout/stale/fresh", "Held-out, confirmatory subset"),
                       ("discovery/stale/all_cases", "Tuning families")):
        g = r["diagnosis"].get(key)
        if not g:
            continue
        out.append(f"**Diagnosis, {title}, stale answers (n={g['n']})**: rank correlation with removal effects\n")
        out.append("| Method | Correlation [95% interval] | Top-1 turn agreement |\n| --- | --- | --- |")
        for name, m in g["methods"].items():
            mark = "**" if name == r["study"]["headline_method"] else ""
            out.append(f"| {mark}{m['label']}{mark} | {mark}{ci(m['rho'])}{mark} | {pct(m['top1'][0])} |")
        out.append("")
    for split, title in (("holdout", "Held-out families"), ("discovery", "Tuning families")):
        p = r["repair"]["all_cases"].get(split)
        if not p:
            continue
        out.append(f"**Repairs, {title} (n={p['n']} stale answers)**\n\n| Edit | Fixed [95% interval] |\n| --- | --- |")
        for k, label in {"restate_correction": "Repeat the correction before the question", "generic_note": "Generic “use the latest information” note",
                         "delete_top1:synapse_feature": "Delete the turn Synapse blames", "delete_old_source(labels)": "Delete every old-value turn (uses labels)"}.items():
            if k in p["policies"]:
                out.append(f"| {label} | {ci(p['policies'][k], pct)} |")
        out.append("")
    sig = folder / "signature.json"
    if sig.is_file():
        s = json.loads(sig.read_text())
        best = max(v for v in s["structural_best_auroc"].values() if v is not None)
        out.append(f"**Relate signature test**: learned on tuning families, scored on held-out families, AUROC {s['auroc']:.2f} "
                   f"[{s['ci'][0]:.2f}, {s['ci'][1]:.2f}], permutation p = {s['permutation_p']:.4f}; best structural predictor {best:.2f}.")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])
