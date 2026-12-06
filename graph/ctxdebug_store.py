"""Relate store for the context-debugging study.

Nodes   Study, Conv (one conversation), Turn, Feature (a transcoder feature), Policy (a repair edit)
Edges   Conv-HAS_TURN->Turn         Turn-USES->Feature (support: for the answer the model gave; pull: toward the corrected value,
                                     independent of the outcome, so it is safe to compare stale with updated)
        Conv-ORACLE->Turn           the turn whose removal moves the answer most (the counterfactual truth)
        Conv-DIAGNOSES->Turn        a method's top-ranked turns (method, rank, score)
        Conv-TRIED->Policy          a repair edit and whether it produced the corrected answer

The cross-conversation questions Synapse answers live in `queries`: which features recur in stale answers,
which known failures a new failure resembles through shared features, and what repaired those neighbours.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from .relate import literal, query, run

DIAGNOSE_TOP = 3


def _batches(script, rows, body, size=400):
    for start in range(0, len(rows), size):
        script.append(f"UNWIND {literal(rows[start:start + size])} AS row {body}")


def build_script(study: dict, convs: list[dict]) -> str:
    """`convs` items: {conv fields, turns:[{idx,role,kind,group,text,features:[{layer,feature,support}]}],
    oracle:int|None, diagnoses:{method:[(turn_idx, score)...]}, tried:{policy: bool}}"""
    script = [
        "CREATE INDEX conv_id FOR (c:Conv) ON (c.id)",
        "CREATE INDEX turn_key FOR (t:Turn) ON (t.key)",
        "CREATE INDEX feature_key FOR (f:Feature) ON (f.key)",
        "CREATE INDEX policy_name FOR (p:Policy) ON (p.name)",
        f"CREATE (:Study {literal(study)})",
    ]
    conv_rows, turn_rows, oracle_rows, diag_rows, tried_rows, use_rows = [], [], [], [], [], []
    features, policies = {}, set()
    for conv in convs:
        conv_rows.append({"id": conv["id"], "family": conv["family"], "split": conv["split"], "chosen": conv["chosen"],
                          "old": conv["old"], "new": conv["new"], "margin": conv["margin"], "traced": conv["traced"],
                          "reply": conv.get("reply", "")})
        for turn in conv["turns"]:
            key = f"{conv['id']}#{turn['idx']}"
            scores = turn.get("scores", {})
            turn_rows.append({"conv": conv["id"], "key": key, "idx": turn["idx"], "role": turn["role"],
                              "kind": turn["kind"], "grp": turn["group"], "text": turn["text"],
                              "oracle": turn.get("oracle", 0.0), "s_synapse": scores.get("synapse_feature", 0.0),
                              "s_lexical": scores.get("lexical", 0.0), "s_attention": scores.get("attention", 0.0),
                              "s_grad": scores.get("grad_x_input_abs", 0.0)})
            for rank, feat in enumerate(turn.get("features", [])):
                fkey = f"L{feat['layer']}F{feat['feature']}"
                features[fkey] = {"key": fkey, "layer": feat["layer"], "index": feat["feature"]}
                use_rows.append({"turn": key, "feature": fkey, "support": feat["support"],
                                 "pull": feat["support"] if conv["chosen"] == "new" else -feat["support"], "rank": rank})
        if conv.get("oracle") is not None:
            oracle_rows.append({"conv": conv["id"], "turn": f"{conv['id']}#{conv['oracle']}"})
        for method, ranked in conv.get("diagnoses", {}).items():
            for rank, (idx, score) in enumerate(ranked[:DIAGNOSE_TOP]):
                diag_rows.append({"conv": conv["id"], "turn": f"{conv['id']}#{idx}", "method": method, "rank": rank, "score": score})
        for policy, fixed in conv.get("tried", {}).items():
            policies.add(policy)
            tried_rows.append({"conv": conv["id"], "policy": policy, "fixed": fixed})
    _batches(script, conv_rows, "CREATE (:Conv {id: row.id, family: row.family, split: row.split, chosen: row.chosen, "
                                "old: row.old, new: row.new, margin: row.margin, traced: row.traced, reply: row.reply})")
    _batches(script, turn_rows, "MATCH (c:Conv {id: row.conv}) CREATE (c)-[:HAS_TURN]->(:Turn {key: row.key, idx: row.idx, "
                                "role: row.role, kind: row.kind, grp: row.grp, text: row.text, oracle: row.oracle, "
                                "s_synapse: row.s_synapse, s_lexical: row.s_lexical, s_attention: row.s_attention, s_grad: row.s_grad})")
    _batches(script, list(features.values()), "CREATE (:Feature {key: row.key, layer: row.layer, index: row.index})")
    _batches(script, use_rows, "MATCH (t:Turn {key: row.turn}), (f:Feature {key: row.feature}) "
                               "CREATE (t)-[:USES {support: row.support, pull: row.pull, rank: row.rank}]->(f)")
    _batches(script, oracle_rows, "MATCH (c:Conv {id: row.conv}), (t:Turn {key: row.turn}) CREATE (c)-[:ORACLE]->(t)")
    _batches(script, diag_rows, "MATCH (c:Conv {id: row.conv}), (t:Turn {key: row.turn}) "
                                "CREATE (c)-[:DIAGNOSES {method: row.method, rank: row.rank, score: row.score}]->(t)")
    _batches(script, [{"name": p} for p in sorted(policies)], "CREATE (:Policy {name: row.name})")
    _batches(script, tried_rows, "MATCH (c:Conv {id: row.conv}), (p:Policy {name: row.policy}) "
                                 "CREATE (c)-[:TRIED {fixed: row.fixed}]->(p)")
    return ";\n".join(script) + ";\n"


def ingest(study: dict, convs: list[dict], path: Path) -> str:
    path = Path(path)
    if path.suffix != ".rl":
        raise ValueError("Relate output must be a single-file .rl store")
    script = build_script(study, convs)
    digest = hashlib.sha256(script.encode()).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        staging = Path(folder) / "staged.rl"
        run(staging, script + f"MATCH (s:Study) SET s.digest = {literal(digest)};\n", read_only=False)
        if query(staging, "MATCH (c:Conv) RETURN count(c)") != [[len(convs)]]:
            raise RuntimeError("Relate store does not hold every conversation after import")
        if path.exists():
            path.unlink()
        os.replace(staging, path)
    return digest


# ----------------------------------------------------------------------------------------------
# Questions the graph answers

def stale_features(path, split="discovery", limit=20):
    """Features that support the old answer inside old-value turns, ranked by how many families show them."""
    return query(path, """
        MATCH (c:Conv {chosen: 'old', split: $split})-[:HAS_TURN]->(t:Turn {grp: 'old_source'})-[u:USES]->(f:Feature)
        WHERE u.pull < 0
        RETURN f.key AS feature, count(DISTINCT c.family) AS families, count(DISTINCT c.id) AS conversations
        ORDER BY families DESC, conversations DESC LIMIT $limit""", split=split, limit=limit)


def similar_failures(path, conv_id, limit=10):
    """Other stale-answer conversations that share supporting features with this one."""
    return query(path, """
        MATCH (c:Conv {id: $id})-[:HAS_TURN]->(:Turn)-[a:USES]->(f:Feature)<-[b:USES]-(:Turn)<-[:HAS_TURN]-(d:Conv {chosen: 'old'})
        WHERE d.id <> c.id AND a.pull < 0 AND b.pull < 0
        RETURN d.id AS neighbour, count(DISTINCT f) AS shared
        ORDER BY shared DESC LIMIT $limit""", id=conv_id, limit=limit)


def policy_outcomes(path, conv_ids):
    """How each repair policy fared on the given conversations."""
    return query(path, """
        MATCH (c:Conv)-[r:TRIED]->(p:Policy) WHERE c.id IN $ids
        RETURN p.name AS policy, sum(CASE WHEN r.fixed THEN 1 ELSE 0 END) AS fixed, count(r) AS tried
        ORDER BY fixed DESC""", ids=list(conv_ids))


# ----------------------------------------------------------------------------------------------
# Reads used by the API

def study_info(path):
    rows = query(path, "MATCH (s:Study) RETURN s.id, s.model, s.digest")
    counts = query(path, "MATCH (c:Conv) RETURN count(c), sum(CASE WHEN c.chosen = 'old' THEN 1 ELSE 0 END)")
    return {"id": rows[0][0], "model": rows[0][1], "digest": rows[0][2], "conversations": counts[0][0], "stale": counts[0][1]}


def list_cases(path, split=None, outcome=None, family=None, limit=60, offset=0):
    rows = query(path, """
        MATCH (c:Conv)
        WHERE ($split IS NULL OR c.split = $split) AND ($family IS NULL OR c.family = $family)
          AND ($chosen IS NULL OR c.chosen = $chosen)
        RETURN c.id, c.family, c.split, c.chosen, c.old, c.new, c.margin, c.reply
        ORDER BY c.chosen DESC, c.id SKIP $offset LIMIT $limit""",
                 split=split, family=family, chosen={"stale": "old", "updated": "new"}.get(outcome), limit=limit, offset=offset)
    keys = ("id", "family", "split", "chosen", "old", "new", "margin", "reply")
    return [dict(zip(keys, row)) for row in rows]


def case_detail(path, conv_id):
    head = query(path, "MATCH (c:Conv {id: $id}) RETURN c.id, c.family, c.split, c.chosen, c.old, c.new, c.margin, c.reply", id=conv_id)
    if not head:
        return None
    keys = ("id", "family", "split", "chosen", "old", "new", "margin", "reply")
    out = dict(zip(keys, head[0]))
    turns = query(path, """
        MATCH (:Conv {id: $id})-[:HAS_TURN]->(t:Turn)
        RETURN t.idx, t.role, t.kind, t.grp, t.text, t.oracle, t.s_synapse, t.s_lexical, t.s_attention, t.s_grad
        ORDER BY t.idx""", id=conv_id)
    feats = query(path, """
        MATCH (:Conv {id: $id})-[:HAS_TURN]->(t:Turn)-[u:USES]->(f:Feature)
        RETURN t.idx, f.key, f.layer, f.index, u.support, u.rank ORDER BY t.idx, u.rank""", id=conv_id)
    by_turn = {}
    for idx, key, layer, index, support, rank in feats:
        by_turn.setdefault(idx, []).append({"key": key, "layer": layer, "index": index, "support": support})
    out["turns"] = [{"idx": r[0], "role": r[1], "kind": r[2], "group": r[3], "text": r[4], "oracle": r[5],
                     "scores": {"synapse": r[6], "lexical": r[7], "attention": r[8], "gradient": r[9]},
                     "features": by_turn.get(r[0], [])} for r in turns]
    out["repairs"] = {p: bool(f) for p, f in query(path, "MATCH (:Conv {id: $id})-[r:TRIED]->(p:Policy) RETURN p.name, r.fixed", id=conv_id)}
    out["diagnoses"] = {}
    for method, rank, idx, score in query(path, """
            MATCH (:Conv {id: $id})-[d:DIAGNOSES]->(t:Turn) RETURN d.method, d.rank, t.idx, d.score ORDER BY d.method, d.rank""", id=conv_id):
        out["diagnoses"].setdefault(method, []).append({"turn": idx, "score": score})
    out["oracle_turn"] = (query(path, "MATCH (:Conv {id: $id})-[:ORACLE]->(t:Turn) RETURN t.idx", id=conv_id) or [[None]])[0][0]
    return out


def stale_signature(path, split=None, limit=15, min_conversations=3, min_families=2):
    """Features that carry the old answer in stale conversations far more often than in updated ones."""
    def counts(chosen):
        rows = query(path, """
            MATCH (c:Conv {chosen: $chosen})-[:HAS_TURN]->(t:Turn {grp: 'old_source'})-[u:USES]->(f:Feature)
            WHERE u.pull < 0 AND ($split IS NULL OR c.split = $split)
            RETURN f.key, f.layer, count(DISTINCT c.id), count(DISTINCT c.family)""", chosen=chosen, split=split)
        total = query(path, "MATCH (c:Conv {chosen: $chosen}) WHERE $split IS NULL OR c.split = $split RETURN count(c)",
                      chosen=chosen, split=split)[0][0]
        return {r[0]: r[1:] for r in rows}, total
    stale, n_stale = counts("old")
    updated, n_updated = counts("new")
    out = []
    for key, (layer, convs, families) in stale.items():
        if convs < min_conversations or families < min_families:
            continue
        rate_stale = convs / max(n_stale, 1)
        rate_updated = (updated.get(key, [0, 0, 0])[1] + 1) / (n_updated + 2)
        out.append({"feature": key, "layer": layer, "stale_conversations": convs, "families": families,
                    "stale_rate": rate_stale, "updated_rate": rate_updated, "lift": rate_stale / rate_updated})
    out.sort(key=lambda r: (-r["lift"], -r["stale_conversations"]))
    return out[:limit], {"stale": n_stale, "updated": n_updated}


def neighbour_repairs(path, conv_id, limit=8):
    """The most similar stale conversations (shared supporting features) and which edits repaired them."""
    near = similar_failures(path, conv_id, limit)
    if not near:
        return [], []
    ids = [n[0] for n in near]
    outcomes = policy_outcomes(path, ids)
    return ([{"id": n, "shared_features": s} for n, s in near],
            [{"policy": p, "fixed": f, "tried": t} for p, f, t in outcomes])
