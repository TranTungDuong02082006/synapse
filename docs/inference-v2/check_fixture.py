"""Check that the inference v2 examples agree with the fixture bundle."""

import hashlib
import json
import math
from itertools import pairwise
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "fixture"
FEATURE_STRATEGIES = {"graph_targeted", "single_case", "matched_random"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_bundle():
    checksums = (FIXTURE / "SHA256SUMS").read_bytes()
    lines = [line.split() for line in checksums.decode().splitlines()]
    assert len(lines) == 2 and {name for _, name in lines} == {"study.json", "logs.jsonl"}
    for expected, name in lines:
        assert digest((FIXTURE / name).read_bytes()) == expected, name
    study = json.loads((FIXTURE / "study.json").read_text(encoding="utf-8"))
    logs = [json.loads(line) for line in (FIXTURE / "logs.jsonl").read_text(encoding="utf-8").splitlines()]
    return study, logs, digest(checksums)


def check_trace(case, candidates):
    trace = case["trace"]
    if trace is None:
        return {}
    prediction_index = trace["prediction_index"]
    assert prediction_index == len(trace["prefix_token_ids"]) - 1
    turns = {turn["turn_id"] for turn in case["turns"]}
    sources = {source["source_role"]: source for source in trace["sources"]}
    for source in sources.values():
        assert source["turn_id"] in turns
        assert 0 <= source["start"] < source["end"] <= prediction_index + 1
    nodes = {node["node_id"]: node for node in trace["nodes"]}
    assert len(nodes) == len(trace["nodes"])
    assert all(0 <= node["position"] <= prediction_index for node in nodes.values())
    targets = {target["service"]: target for target in trace["targets"]}
    assert set(targets) == {"Ground", "Express"}
    assert len({target["token_id"] for target in targets.values()}) == 2
    for target in targets.values():
        node = nodes[target["node_id"]]
        assert node["kind"] == "logit" and node["position"] == prediction_index
    edges = {(edge["source_id"], edge["target_id"]): edge["weight"] for edge in trace["edges"]}
    assert len(edges) == len(trace["edges"])
    for (source, target), weight in edges.items():
        assert source in nodes and target in nodes and math.isfinite(weight)
    support = {}
    for path in trace["paths"]:
        chain = [nodes[node_id] for node_id in path["node_ids"]]
        source = sources[path["source_role"]]
        assert chain[0]["kind"] == "embedding" and source["start"] <= chain[0]["position"] < source["end"]
        assert path["node_ids"][-1] == targets[path["target_service"]]["node_id"]
        product = math.prod(edges[step] for step in pairwise(path["node_ids"]))
        assert math.isfinite(path["signed_score"]) and product * path["signed_score"] > 0
        if path["signed_score"] < 0:
            continue
        key = path["source_role"], path["target_service"]
        for node in chain:
            if node["kind"] == "feature":
                candidate = candidates[node["candidate_id"]]
                site = prediction_index if candidate["site"] == "decision_prefix" else sources["approval"]["end"] - 1
                if node["position"] == site:
                    support.setdefault(key, set()).add(candidate["candidate_id"])
    return support


def check_results(study, logs, replies):
    cases = {case["case_id"]: case for case in study["cases"]}
    strategies = {item["strategy_id"]: item for item in study["strategies"]}
    candidates = {item["candidate_id"]: item for item in study["candidates"]}
    measurements = {(row["case_id"], row["strategy_id"]): row for row in study["measurements"]}
    logs_by_id = {row["log_id"]: row for row in logs}
    assert len(cases) == len(study["cases"])
    assert len(strategies) == len(study["strategies"])
    assert len(candidates) == len(study["candidates"])
    assert len(measurements) == len(study["measurements"]) == len(logs) == len(logs_by_id)
    assert set(measurements) == {(case_id, strategy_id) for case_id in cases for strategy_id in strategies}
    assert {row["log_id"] for row in measurements.values()} == set(logs_by_id)
    families = {}
    support = {}
    for case_id, case in cases.items():
        assert families.setdefault(case["family_id"], case["split"]) == case["split"]
        expected = case["proposed_service"] if case["approval"] == "approved" else case["confirmed_service"]
        assert case["expected_service"] == expected
        support[case_id] = check_trace(case, candidates)
        rows = [measurements[case_id, strategy_id] for strategy_id in strategies]
        recorded = [logs_by_id[row["log_id"]] for row in rows]
        baseline_hash = logs_by_id[measurements[case_id, "baseline"]["log_id"]]["input_token_sha256"]
        for row, log in zip(rows, recorded, strict=True):
            kind = strategies[row["strategy_id"]]["kind"]
            assert log["case_id"] == case_id and log["strategy_id"] == row["strategy_id"]
            assert (row["applied"] is True) == (log["resolved_site"] is not None)
            if kind in FEATURE_STRATEGIES:
                assert log["input_token_sha256"] == baseline_hash and isinstance(row["applied"], bool)
            else:
                assert row["applied"] is None
            if row["status"] == "valid":
                assert log["raw_output"] == f'book_shipment(service="{row["service"]}")'
            if row["status"] == "unavailable":
                assert log["raw_output"] is None and row["logits"] is None
            if row["logits"] is not None:
                assert all(math.isfinite(value) for value in row["logits"].values())
        assert replies[f"GET /api/v2/cases/{case_id}"] == {
            "status": 200, "body": {"case": case, "measurements": rows, "logs": recorded},
        }

    def correct(case_id, strategy_id):
        row = measurements[case_id, strategy_id]
        return row["status"] == "valid" and row["service"] == cases[case_id]["expected_service"]

    discovery = [case_id for case_id, case in cases.items() if case["split"] == "discovery"]
    failures = [case_id for case_id in discovery
                if measurements[case_id, "baseline"]["status"] == "valid" and not correct(case_id, "baseline")]
    protections = [case_id for case_id in discovery
                   if cases[case_id]["approval"] == "rejected" and correct(case_id, "baseline")]
    ranking = []
    for candidate_id in candidates:
        matching = {}
        for field, group in (("failure_case_ids", failures), ("correct_rejected_case_ids", protections)):
            matching[field] = sorted(
                case_id for case_id in group
                if candidate_id in support[case_id].get(("confirmed", measurements[case_id, "baseline"]["service"]), ())
            )
        ranking.append({"candidate_id": candidate_id, "discovery_wrong_total": len(failures), **matching})
    ranking.sort(key=lambda row: (-len(row["failure_case_ids"]), len(row["correct_rejected_case_ids"]), row["candidate_id"]))
    overview = replies["GET /api/v2/study"]["body"]
    assert overview["ranking"] == ranking
    assert study["selection"]["candidate_id"] == ranking[0]["candidate_id"]

    holdout = [case_id for case_id, case in cases.items() if case["split"] == "holdout"]
    baseline_correct = {case_id for case_id in holdout if correct(case_id, "baseline")}
    assert {row["strategy_id"] for row in overview["summary"]} == set(strategies)
    for summary in overview["summary"]:
        strategy_id = summary["strategy_id"]
        rows = [measurements[case_id, strategy_id] for case_id in holdout]
        unavailable = {row["case_id"] for row in rows if row["status"] == "unavailable"}
        corrected = {case_id for case_id in holdout if correct(case_id, strategy_id)}
        expected = {
            "rescued": corrected - baseline_correct,
            "regressed": baseline_correct - corrected - unavailable,
            "invalid_output": {row["case_id"] for row in rows if row["status"] == "invalid_output"},
            "unavailable": unavailable,
        }
        assert all(summary[key] == len(ids) and set(summary["case_ids"][key]) == ids for key, ids in expected.items())
        assert summary["baseline_correct"] == len(baseline_correct)
        assert summary["baseline_not_correct"] == len(holdout) - len(baseline_correct)
        assert summary["attempted"] == len(rows) - len(unavailable)
        applied = sum(row["applied"] is True for row in rows) if strategies[strategy_id]["kind"] in FEATURE_STRATEGIES else None
        assert summary["applied"] == applied


def main():
    study, logs, bundle_digest = read_bundle()
    http = json.loads((ROOT / "http.example.json").read_text(encoding="utf-8"))
    assert study["provenance"] == "synthetic_fixture" and study["schema_version"] == 2
    assert http["requests"]["GET /api/v2/health"]["body"]["bundle_digest"] == bundle_digest
    assert {key: item["status"] for key, item in http["errors"].items()} == {
        "invalid_id": 400, "case_not_found": 404, "store_unavailable": 503,
    }
    check_results(study, logs, http["requests"])
    print(f"{study['study_id']}: {len(study['cases'])} cases, {len(study['measurements'])} measurements, checksum and HTTP oracle verified")


if __name__ == "__main__":
    main()
