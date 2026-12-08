import os
import shutil

import pytest

from graph.shipment_context import ingest, project, read_context
from synapse_backend.shipping_baseline import save_json
from synapse_backend.shipping_cases import recap_manifest
from synapse_backend.shipping_context import load_inputs, replay
from synapse_backend.shipping_policy import read_artifact

from test_shipping_baseline import CharacterTokenizer


def test_relate_context_only_projects_the_audit_and_replays_authority(tmp_path):
    if not shutil.which(os.environ.get("RELATE", "relate")):
        pytest.skip("Relate CLI required for application graph replay")
    manifest = recap_manifest(41)
    manifest_path, baseline_path, context_path = (tmp_path / f"{name}.json" for name in ("manifest", "baseline", "context"))
    save_json(manifest_path, manifest.model_dump())
    _, manifest_hash = read_artifact(manifest_path)
    discovery = [case for case in manifest.cases if case.split == "discovery"]
    target = next(case for case in discovery if case.approval == "rejected" and case.confirmed_service == "Express")
    rows, logs = [], []
    for case in discovery:
        service = "Ground" if case == target else case.expected_service
        rows.append({"case_id": case.case_id, "strategy_id": "baseline", "status": "valid", "service": service,
                     "applied": None, "log_id": case.case_id, "reason": None, "logits": None})
        logs.append({"case_id": case.case_id, "strategy_id": "baseline", "log_id": case.case_id,
                     "raw_output": f'book_shipment(service="{service}")'})
    save_json(baseline_path, {"stage": "discovery_baseline", "manifest_sha256": manifest_hash,
                             "measurements": rows, "logs": logs})
    store = tmp_path / "context.rl"
    source, records, turns = project(manifest_path, baseline_path)
    assert len(records) == 60 and len(turns) == 300
    digest = ingest(store, source, records, turns)
    assert digest == ingest(store, source, records, turns)
    snapshot = read_context(store)
    assert len(snapshot["cases"]) == 60
    order = next(item for item in snapshot["cases"] if item["case_id"] == target.case_id)
    assert order["approval_record"] == {"tool": "shipment_approval_record", "status": "rejected",
                                        "source": "recorded_simulation"}
    assert order["generated_call"]["tool"] == "book_shipment"
    assert order["generated_call"]["service"] == "Ground" and order["generated_call"]["executed"] is False
    assert order["verdict"] == "wrong_service" and order["active_service"] == "Express"
    assert [turn["turn_id"] for turn in order["received_turns"]] == ["confirmed", "proposed", "approval", "recap", "request"]
    assert [turn["turn_id"] for turn in order["retrieved_turns"]] == ["confirmed", "proposed", "approval"]
    save_json(context_path, snapshot)
    _, cases, base_rows, projection, _ = load_inputs(manifest_path, baseline_path, context_path)
    assert all(case.split == "discovery" for case in cases)

    seen = []

    def generate(tokens):
        prompt = "".join(map(chr, tokens))
        seen.append(prompt)
        service = "Express" if "identify Express" in prompt else "Ground"
        return f'book_shipment(service="{service}")', []

    result = replay(cases, base_rows, projection, CharacterTokenizer(), generate)
    assert len(seen) == 120 and all(order["received_turns"][3]["text"] not in prompt for prompt in seen)
    selected = [row for row in result["measurements"] if row["case_id"] == target.case_id]
    assert [(row["strategy_id"], row["service"], row["applied"]) for row in selected] == [
        ("retrieved-context", "Ground", None), ("resolved-context", "Express", None),
    ]
