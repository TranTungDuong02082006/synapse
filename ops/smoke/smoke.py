#!/usr/bin/env python3
"""Smoke test for the Synapse v1 HTTP contract. Works against the stub or the real API.

  smoke.py --base http://127.0.0.1:8080                       # store loaded: contract check
  smoke.py --base http://127.0.0.1:8080 --release             # also require the MVP data (fail+correct pair, shared feature)
  smoke.py --base http://127.0.0.1:8000 --api-only            # real backend alone: skip the web page check
  smoke.py --base http://127.0.0.1:8081 --expect-unavailable  # store missing: health and API return 503

Field names follow backend/contracts/http-v1.example.json on the ai-backend branch.

IDs are discovered from /api/v1/cases, so nothing is hard-coded to the fixture.
Exit code 0 means every check passed. Python standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from urllib.parse import quote

failures: list[str] = []
warnings: list[str] = []


def get(base: str, path: str) -> tuple[int, object, str]:
    req = urllib.request.Request(base.rstrip("/") + path, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            status, raw, ctype = resp.status, resp.read(), resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as err:
        status, raw, ctype = err.code, err.read(), err.headers.get("Content-Type", "")
    try:
        body = json.loads(raw) if "json" in ctype else raw.decode("utf-8", "replace")
    except ValueError:
        body = raw.decode("utf-8", "replace")
    return status, body, ctype


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def require(name: str, ok: bool, release: bool, detail: str = "") -> None:
    """A check that is a failure in --release mode and a warning otherwise."""
    if release or ok:
        return check(name, ok, detail)
    print(f"  WARN  {name}  (required for release)")
    warnings.append(name)


def is_error_shape(body: object) -> bool:
    return isinstance(body, dict) and isinstance(body.get("code"), str) and isinstance(body.get("message"), str)


def run_available(base: str, api_only: bool, release: bool) -> None:
    status, body, _ = get(base, "/healthz")
    check("GET /healthz -> 200 ready with dataset_id", status == 200 and isinstance(body, dict)
          and body.get("status") == "ready" and bool(body.get("dataset_id")), f"got {status}: {body}")
    if isinstance(body, dict):
        print(f"        dataset_id={body.get('dataset_id')} build={json.dumps(body.get('build'))}")

    if not api_only:
        status, body, _ = get(base, "/")
        check("GET / serves the web app (same origin)", status == 200 and isinstance(body, str) and "<html" in body.lower(), f"got {status}")

    status, cases, _ = get(base, "/api/v1/cases")
    check("GET /api/v1/cases -> 200 list", status == 200 and isinstance(cases, list), f"got {status}")
    if not isinstance(cases, list) or not cases:
        check("case list is non-empty", False, "cannot continue without cases")
        return
    check(
        "each case summary has case_id, title, correct",
        all(isinstance(c, dict) and {"case_id", "title", "correct"} <= c.keys() for c in cases),
    )
    ids = [c["case_id"] for c in cases]
    check("case IDs are unique", len(ids) == len(set(ids)))
    require("at least one failing and one correct case", {False, True} <= {c.get("correct") for c in cases}, release)

    feature_hits: list[tuple[str, str]] = []
    for cid in ids:
        status, case, _ = get(base, f"/api/v1/cases/{quote(cid, safe='')}")
        check(f"GET /api/v1/cases/{cid} -> 200", status == 200 and isinstance(case, dict), f"got {status}")
        if not isinstance(case, dict):
            continue
        required = {"case_id", "title", "correct", "actual_answer", "expected_answer",
                    "turns", "old_fact", "new_fact", "eta", "paths", "evidence"}
        missing = required - case.keys()
        check(f"  {cid} has required fields", not missing, f"missing {sorted(missing)}")
        eta = case.get("eta")
        check(f"  {cid} eta is null or a finite number", eta is None or (isinstance(eta, (int, float)) and eta == eta and abs(eta) != float("inf")))
        for path in case.get("paths", []):
            for node in path.get("nodes", []):
                if node.get("kind") == "feature" and node.get("feature_id"):
                    feature_hits.append((cid, node["feature_id"]))

    # Pick a feature that is on the paths of at least two cases, if there is one.
    by_feature: dict[str, set[str]] = {}
    for cid, fid in feature_hits:
        by_feature.setdefault(fid, set()).add(cid)
    shared = [(fid, cids) for fid, cids in by_feature.items() if len(cids) >= 2]
    require("at least one feature is shared across case paths", bool(shared), release)
    if shared:
        fid, cids = shared[0]
        cid = sorted(cids)[0]
        status, rel, _ = get(base, f"/api/v1/cases/{quote(cid, safe='')}/features/{quote(fid, safe='')}/related")
        check(f"GET related({cid}, {fid}) -> 200 list", status == 200 and isinstance(rel, list), f"got {status}")
        if isinstance(rel, list):
            rel_ids = [r.get("case_id") for r in rel]
            check("  related excludes the current case", cid not in rel_ids)
            check("  related lists each case once", len(rel_ids) == len(set(rel_ids)))
            check("  related is non-empty for a shared feature", bool(rel_ids))

    off_path = next(((cid, fid) for fid, cids in by_feature.items() for cid in ids if cid not in cids), None)
    if off_path:
        cid, fid = off_path
        status, related, _ = get(base, f"/api/v1/cases/{quote(cid, safe='')}/features/{quote(fid, safe='')}/related")
        check("known feature off the case paths -> 200 []", status == 200 and related == [], f"got {status}: {related}")

    for label, path, want in [
        ("malformed case_id -> 400", "/api/v1/cases/" + quote("Bad ID!", safe=""), 400),
        ("unknown case_id -> 404", "/api/v1/cases/does-not-exist-000", 404),
        ("malformed feature_id -> 400", f"/api/v1/cases/{quote(ids[0], safe='')}/features/{quote('not a feature', safe='')}/related", 400),
    ]:
        status, body, _ = get(base, path)
        check(f"{label} with {{code, message}}", status == want and is_error_shape(body), f"got {status}: {body}")


def run_unavailable(base: str) -> None:
    status, body, _ = get(base, "/healthz")
    check("GET /healthz -> 503 when store is missing", status == 503, f"got {status}: {body}")
    status, body, _ = get(base, "/api/v1/cases")
    check("GET /api/v1/cases -> 503 with {code, message}", status == 503 and is_error_shape(body), f"got {status}: {body}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--expect-unavailable", action="store_true")
    ap.add_argument("--api-only", action="store_true", help="skip the same-origin web page check")
    ap.add_argument("--release", action="store_true", help="treat MVP data requirements as failures")
    args = ap.parse_args()

    print(f"Smoke test against {args.base} ({'store missing' if args.expect_unavailable else 'store loaded'})")
    try:
        if args.expect_unavailable:
            run_unavailable(args.base)
        else:
            run_available(args.base, args.api_only, args.release)
    except urllib.error.URLError as err:
        print(f"  FAIL  cannot reach {args.base}: {err.reason}")
        return 2

    if failures:
        print(f"\n{len(failures)} check(s) failed.")
        return 1
    print(f"\nAll checks passed{f' ({len(warnings)} release warning(s))' if warnings else ''}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
