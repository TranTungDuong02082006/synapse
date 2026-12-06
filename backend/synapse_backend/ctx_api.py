"""HTTP API for the context debugger. Case data, scores, features, similar failures and repair outcomes all
come from the Relate store; the headline study numbers come from the release bundle's results.json."""
from __future__ import annotations

import json
import logging
import os
import re
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query

LOGGER = logging.getLogger("synapse.ctx")
ID = re.compile(r"[A-Za-z0-9_.:-]{1,80}")
REPO = Path(__file__).resolve().parents[2]

# Edits worth showing, in reading order. Anything else the study tried stays in the store.
REPAIRS = (
    ("restate_correction", "Repeat the correction right before the question"),
    ("generic_note", "Add a note: use the most recent information"),
    ("delete_top1:synapse_feature", "Delete the turn Synapse says drives the old answer"),
    ("delete_old_source(labels)", "Delete every turn that mentions the old value"),
)
SCORE_LABELS = {"synapse": "Synapse", "attention": "Attention", "gradient": "Gradient × input", "lexical": "Word match"}


def bundle_dir() -> Path:
    return Path(os.environ.get("SYNAPSE_CTX_BUNDLE") or REPO / "backend" / "artifacts" / "ctxdebug")


def store_path() -> Path:
    path = os.environ.get("SYNAPSE_CTX_STORE") or str(REPO / "data" / "graphs" / "ctxdebug" / "ctxdebug-v1.rl")
    return Path(path)


@lru_cache(maxsize=4)
def _results(path: str) -> dict:
    return json.loads((Path(path) / "results.json").read_text())


def results() -> dict:
    return _results(str(bundle_dir()))


def normalise(values):
    top = max((abs(v) for v in values), default=0.0) or 1.0
    return [v / top for v in values]


def verdict(case: dict, study: dict) -> dict:
    """Plain-language reading of one case, built only from its stored scores and removal effects."""
    turns = [t for t in case["turns"] if t["group"] != "question"]
    support = [max(t["scores"]["synapse"], 0.0) for t in turns]
    total = sum(support) or 1.0
    share = {g: sum(s for s, t in zip(support, turns) if t["group"] == g) / total for g in ("old_source", "correction", "other")}
    lead = max(turns, key=lambda t: t["scores"]["synapse"])
    tested = max(turns, key=lambda t: t["oracle"])
    stale = case["chosen"] == "old"
    answer = "old" if stale else "new"
    correction = next((t for t in turns if t["kind"] == "correction"), None)
    lines = []
    if stale:
        lines.append(f"The assistant replied “{case['reply']}”, the value the user had already replaced with “{case['new']}”.")
    else:
        lines.append(f"The assistant replied “{case['reply']}”, which follows the correction.")
    lines.append(f"Synapse puts {share['old_source']:.0%} of the supporting reliance on turns that carry the old value and "
                 f"{share['correction']:.0%} on the correction. Its strongest turn is {lead['idx'] + 1} ({lead['kind'].replace('_', ' ')}).")
    if tested["oracle"] > 0:
        agree = tested["idx"] == lead["idx"]
        lines.append(f"Removal test: taking out turn {tested['idx'] + 1} weakens the {answer} answer most ({tested['oracle']:.1f} logits). "
                     + ("That is the turn Synapse points to." if agree else "That is a different turn from the one Synapse points to."))
    else:
        lines.append("Removal test: no single turn clearly props up this answer.")
    if stale and correction is not None:
        effect = correction["oracle"]
        if effect < -0.5:
            lines.append(f"Taking out the correction (turn {correction['idx'] + 1}) would make the old answer {abs(effect):.1f} logits stronger. "
                         "The correction is pulling the right way but is not strong enough.")
        else:
            lines.append(f"Taking out the correction (turn {correction['idx'] + 1}) barely changes the answer, so the model is not using it.")
    return {"stale": stale, "share": share, "lead_turn": lead["idx"], "tested_turn": tested["idx"], "agrees": tested["idx"] == lead["idx"], "text": lines}


def install_ctx_routes(app: FastAPI) -> None:
    def graph():
        from graph import ctxdebug_store

        path = store_path()
        if not path.is_file():
            raise HTTPException(503, "The study store is not built. Run `make demo`.")
        return ctxdebug_store, path

    def guard(call):
        try:
            return call()
        except HTTPException:
            raise
        except Exception:  # noqa: BLE001 - surface a stable 503, keep the cause in the log
            LOGGER.warning("ctx store unavailable", exc_info=True)
            raise HTTPException(503, "The study store is unavailable.") from None

    @app.get("/api/ctx/health")
    def health():
        def run():
            store, path = graph()
            return {"status": "ready", **store.study_info(path)}
        return guard(run)

    @app.get("/api/ctx/summary")
    def summary():
        def run():
            data = dict(results())
            data["repair_labels"] = dict(REPAIRS)
            signature = bundle_dir() / "signature.json"
            if signature.is_file():
                data["signature"] = json.loads(signature.read_text())
            return data
        return guard(run)

    @app.get("/api/ctx/cases")
    def cases(split: str | None = Query(None, pattern="^(discovery|holdout)$"),
              outcome: str | None = Query(None, pattern="^(stale|updated)$"),
              family: str | None = Query(None, pattern=ID.pattern), limit: int = Query(40, ge=1, le=200), offset: int = Query(0, ge=0)):
        def run():
            store, path = graph()
            return store.list_cases(path, split, outcome, family, limit, offset)
        return guard(run)

    @app.get("/api/ctx/cases/{case_id}")
    def case(case_id: str):
        if not ID.fullmatch(case_id):
            raise HTTPException(400, "The supplied ID is invalid.")

        def run():
            store, path = graph()
            detail = store.case_detail(path, case_id)
            if detail is None:
                raise HTTPException(404, "The case does not exist.")
            scored = [t for t in detail["turns"] if t["group"] != "question"]
            norms = {name: normalise([t["scores"][name] for t in scored]) for name in SCORE_LABELS}
            norms["oracle"] = normalise([t["oracle"] for t in scored])
            for i, t in enumerate(scored):
                t["norm"] = {name: values[i] for name, values in norms.items()}
            detail["verdict"] = verdict(detail, results()["study"])
            detail["repair_options"] = [{"policy": key, "label": label, "fixed": detail["repairs"].get(key)} for key, label in REPAIRS]
            detail["similar"], detail["similar_repairs"] = ([], [])
            if detail["chosen"] == "old":
                neighbours, outcomes = store.neighbour_repairs(path, case_id)
                detail["similar"] = neighbours
                keep = dict(REPAIRS)
                detail["similar_repairs"] = [{**o, "label": keep[o["policy"]]} for o in outcomes if o["policy"] in keep]
            detail["repairs"] = {k: v for k, v in detail["repairs"].items() if k in dict(REPAIRS)}
            return detail
        return guard(run)

    @app.get("/api/ctx/mechanism")
    def mechanism(split: str | None = Query(None, pattern="^(discovery|holdout)$"), limit: int = Query(12, ge=1, le=50)):
        def run():
            store, path = graph()
            rows, counts = store.stale_signature(path, split, limit)
            return {"features": rows, "conversations": counts}
        return guard(run)
