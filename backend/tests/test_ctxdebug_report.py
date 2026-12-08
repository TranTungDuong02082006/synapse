import json

from synapse_backend.ctxdebug.evaluate import load_rows
from synapse_backend.ctxdebug.report import FRESH_FROM, HEADLINE, build

METHODS = ("random", "recency", "lexical", "attention", "grad_x_input", "grad_x_input_abs")


def label(reply):
    return {"reply": reply, "label": reply, "expected": "new", "margin": 1.0, "tokens": 10}


def write_run(tmp_path):
    behavior, diagnosis, synapse, repair = [], [], [], []
    for i, (family, split, chosen) in enumerate([("a", "discovery", "old"), ("a", "discovery", "new"), ("b", "holdout", "old"),
                                                 ("b", "holdout", "new"), ("b", "holdout", "old")]):
        cid = f"{family}-{i + FRESH_FROM - 1:03d}"  # indices straddle the fresh boundary
        behavior.append({"case_id": cid, "family": family, "split": split, "old": "x", "new": "y", "meta": {},
                         "full": label(chosen), "no_correction": {**label("old"), "expected": "old"}, "fresh": label("new")})
        oracle = [5.0, 1.0, 0.0] if chosen == "old" else [0.0, 1.0, 5.0]
        diagnosis.append({"case_id": cid, "family": family, "split": split, "chosen": chosen, "kinds": ["fact", "x", "correction"],
                          "groups": ["old_source", "other", "correction"], "m_full": -2.0, "oracle": oracle,
                          "group_oracle": {"old_source": 5.0, "correction": 0.0, "other": 0.0},
                          "scores": {m: list(oracle) if m == "lexical" else [0.3, 0.2, 0.1] for m in METHODS}})
        synapse.append({"case_id": cid, "top_features": [[], [], []], "error_share": 0.2, "n_features": 3, "tokens": 9, "seconds": 1.0,
                        "scores": {"synapse_feature": list(oracle), "synapse_total": list(oracle), "synapse_embed": [0, 0, 0],
                                   "synapse_embed_abs": [0, 0, 0], "synapse_feature_abs": [0, 0, 0]}})
        if chosen == "old":
            repair.append({"case_id": cid, "family": family, "split": split,
                           "results": {"baseline": "old", "restate_correction": "new", "generic_note": "old"}})
    run = tmp_path / "run"
    run.mkdir()
    for name, rows in (("behavior", behavior), ("diagnosis", diagnosis), ("synapse", synapse), ("repair", repair)):
        (run / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return run


def test_signs_are_flipped_so_every_score_means_support_for_the_chosen_answer(tmp_path):
    rows = {r["case_id"]: r for r in load_rows(write_run(tmp_path), traced_only=True)}
    stale = next(r for r in rows.values() if r["chosen"] == "old")
    updated = next(r for r in rows.values() if r["chosen"] == "new")
    assert stale["scores"]["synapse_feature"] == [-5.0, -1.0, -0.0]  # read from (new - old), flipped for an old answer
    assert updated["scores"]["synapse_feature"] == [0.0, 1.0, 5.0]
    assert stale["error_share"] == 0.2


def test_report_counts_and_headline(tmp_path):
    result = build(write_run(tmp_path))
    assert result["study"]["headline_method"] == HEADLINE
    assert result["behavior"]["discovery"]["stale"] == 1 and result["behavior"]["holdout"]["stale"] == 2
    assert result["behavior"]["holdout"]["readable"] == 3
    assert "holdout/stale/all_cases" in result["diagnosis"]
    # the confirmatory subset only holds conversations numbered FRESH_FROM or higher
    fresh = result["diagnosis"].get("holdout/stale/fresh")
    assert fresh is None or fresh["n"] <= 2
    repairs = result["repair"]["all_cases"]["discovery"]["policies"]
    assert repairs["restate_correction"][0] == 1.0 and repairs["generic_note"][0] == 0.0
