#!/usr/bin/env python3
"""Smoke test for the context debugger API (/api/ctx/*). Standard library only.

  ctx_smoke.py --base http://127.0.0.1:8000

Checks that the store is ready, the study numbers are present, a stale case opens with scores, similar failures
and repair outcomes, and that bad input is refused. Exit code 0 means every check passed.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

failures: list[str] = []


def get(base: str, path: str):
    try:
        with urllib.request.urlopen(base.rstrip("/") + path, timeout=15) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, None


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    base = p.parse_args().base
    status, health = get(base, "/api/ctx/health")
    check("health is ready", status == 200 and health["status"] == "ready", str(status))
    check("store holds conversations and stale answers", bool(health) and health["conversations"] > 0 and health["stale"] > 0)

    status, summary = get(base, "/api/ctx/summary")
    check("summary has diagnosis and repair tables", status == 200 and summary["diagnosis"] and summary["repair"]["all_cases"])
    stale_key = "holdout/stale/all_cases"
    check("held-out stale diagnosis present", stale_key in summary["diagnosis"])

    status, cases = get(base, "/api/ctx/cases?outcome=stale&limit=5")
    check("stale cases listed", status == 200 and len(cases) > 0 and all(c["chosen"] == "old" for c in cases))
    status, updated = get(base, "/api/ctx/cases?outcome=updated&limit=3")
    check("updated cases listed", status == 200 and len(updated) > 0 and all(c["chosen"] == "new" for c in updated))

    cid = cases[0]["id"]
    status, case = get(base, f"/api/ctx/cases/{cid}")
    check("case opens", status == 200 and case["id"] == cid)
    turns = [t for t in case["turns"] if t["group"] != "question"]
    check("every turn has scores, a removal effect and a normalised value", all(
        set(t["scores"]) >= {"synapse", "attention", "gradient", "lexical"} and "oracle" in t and "norm" in t for t in turns))
    check("verdict explains the case", case["verdict"]["stale"] and len(case["verdict"]["text"]) >= 3)
    check("repair outcomes listed", len(case["repair_options"]) >= 3)
    if case["similar"]:
        status, other = get(base, f"/api/ctx/cases/{case['similar'][0]['id']}")
        check("a similar failure opens", status == 200 and other["chosen"] == "old")

    status, mechanism = get(base, "/api/ctx/mechanism?limit=5")
    check("mechanism atlas returns features", status == 200 and mechanism["features"])

    check("unknown case is 404", get(base, "/api/ctx/cases/does-not-exist")[0] == 404)
    check("malformed id is 400", get(base, "/api/ctx/cases/bad%20id")[0] == 400)
    check("bad filter is 422", get(base, "/api/ctx/cases?split=nope")[0] == 422)

    print(f"\n{'OK' if not failures else 'FAILED'}: {len(failures)} failing check(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
