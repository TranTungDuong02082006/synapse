"""Project shipment application telemetry into Relate and query it without model internals."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from synapse_backend.shipping_baseline import save_json
from synapse_backend.shipping_cases import ShipmentManifest, parse_shipment_call
from synapse_backend.shipping_policy import artifact_digest, baseline_rows, read_artifact

from .ingest import append_batches
from .relate import literal, query, run


AUTHORITY = {"confirmed", "proposed", "approval"}
AUDIT = """
MATCH (order:ShipmentOrder)-[:RECEIVED_CONTEXT]->(confirmed:ShipmentTurn {kind:'confirmed'}),
      (order)-[:RECEIVED_CONTEXT]->(proposed:ShipmentTurn {kind:'proposed'}),
      (order)-[:RECEIVED_TOOL_RESULT]->(approval:ShipmentToolResult)-[:DECIDES]->(proposed),
      (order)-[:MODEL_PROPOSED]->(call:ShipmentCall)
WITH order, approval, call,
     CASE WHEN approval.status = 'approved' THEN proposed.service ELSE confirmed.service END AS active
RETURN order.case_id, order.family_id, approval.tool, approval.status, active, call.tool, call.service,
       call.raw, call.status, call.executed
ORDER BY order.case_id
"""
TIMELINE = """
MATCH (order:ShipmentOrder)-[received:RECEIVED_CONTEXT]->(turn:ShipmentTurn)
RETURN order.case_id, turn.kind, turn.role, turn.text, received.sequence
ORDER BY order.case_id, received.sequence
"""


def project(manifest_path, baseline_path, *, split="discovery"):
    document, manifest_hash = read_artifact(manifest_path)
    baseline, baseline_hash = read_artifact(baseline_path)
    if split not in {"discovery", "holdout"} or (baseline.get("stage") != f"{split}_baseline"
                                                or baseline.get("manifest_sha256") != manifest_hash):
        raise ValueError(f"The application projection requires a matching {split} baseline")
    manifest = ShipmentManifest.model_validate(document)
    cases = [case for case in manifest.cases if case.split == split]
    rows = baseline_rows(cases, baseline)
    logs = {log["log_id"]: log for log in baseline["logs"]}
    if len(logs) != len(baseline["logs"]) or logs.keys() != {row["log_id"] for row in rows.values()}:
        raise ValueError(f"{split.title()} must have exactly one log per generated call")

    orders, turns = [], []
    for case in cases:
        row = rows[case.case_id]
        log = logs[row["log_id"]]
        if log["case_id"] != case.case_id or log["strategy_id"] != "baseline":
            raise ValueError("The application call must reference its own baseline log")
        raw = log["raw_output"]
        parsed = parse_shipment_call(raw) if raw is not None else None
        if parsed != row["service"]:
            raise ValueError("The observed service differs from the recorded call")
        orders.append({
            "case_id": case.case_id, "family_id": case.family_id, "approval": case.approval,
            "status": row["status"], "called_service": parsed, "raw": raw,
            "generated_tool": "book_shipment" if parsed else None,
            "approval_turn": case.case_id + "/approval", "proposed_turn": case.case_id + "/proposed",
        })
        for sequence, turn in enumerate(case.turns):
            service = {"confirmed": case.confirmed_service, "proposed": case.proposed_service}.get(turn.turn_id)
            turns.append({
                "key": case.case_id + "/" + turn.turn_id, "case_id": case.case_id, "kind": turn.turn_id,
                "role": turn.role, "text": turn.text, "service": service, "sequence": sequence,
            })
    return {"manifest_sha256": manifest_hash, "baseline_sha256": baseline_hash}, orders, turns


def ingest(path, source, orders, turns):
    if path.suffix != ".rl":
        raise ValueError("Use a .rl path for the application context store")
    digest = artifact_digest({"source": source, "orders": orders, "turns": turns})
    if path.exists():
        if metadata(path) != {**source, "context_digest": digest}:
            raise FileExistsError("Use a new store path for different application evidence")
        return digest
    statements = [
        "CREATE INDEX shipment_order_case FOR (o:ShipmentOrder) ON (o.case_id)",
        "CREATE INDEX shipment_turn_key FOR (t:ShipmentTurn) ON (t.key)",
        "CREATE (:ShipmentContextRevision " + literal({**source, "context_digest": digest}) + ")",
    ]
    append_batches(statements, orders, """
        CREATE (order:ShipmentOrder {case_id: row.case_id, family_id: row.family_id}),
               (order)-[:MODEL_PROPOSED]->(:ShipmentCall {tool: row.generated_tool,
                   service: row.called_service, raw: row.raw, status: row.status, executed: false})
    """)
    append_batches(statements, turns, """
        MATCH (order:ShipmentOrder {case_id: row.case_id})
        CREATE (order)-[:RECEIVED_CONTEXT {sequence: row.sequence}]->(:ShipmentTurn {
            key: row.key, kind: row.kind, role: row.role, text: row.text, service: row.service
        })
    """)
    append_batches(statements, orders, """
        MATCH (order:ShipmentOrder {case_id: row.case_id}),
              (approval:ShipmentTurn {key: row.approval_turn}), (proposal:ShipmentTurn {key: row.proposed_turn})
        CREATE (order)-[:RECEIVED_TOOL_RESULT]->(result:ShipmentToolResult {
            tool:'shipment_approval_record', status:row.approval
        })-[:PRESENTED_IN]->(approval), (result)-[:DECIDES]->(proposal)
    """)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / "shipping-context.rl"
        run(staged, ";\n".join(statements) + ";\n", read_only=False)
        if len(query(staged, AUDIT)) != len(orders) or len(query(staged, TIMELINE)) != len(turns):
            raise RuntimeError("The application context import lost observed events")
        try:
            os.link(staged, path)
        except FileExistsError:
            if metadata(path) != {**source, "context_digest": digest}:
                raise
    return digest


def metadata(path):
    fields = ("manifest_sha256", "baseline_sha256", "context_digest")
    rows = query(path, "MATCH (m:ShipmentContextRevision) RETURN m.manifest_sha256, m.baseline_sha256, m.context_digest")
    if len(rows) != 1:
        raise ValueError("Application context store requires one revision")
    return dict(zip(fields, rows[0], strict=True))


def read_context(path):
    cases = {}
    for case_id, family, tool, approval, active, proposed_tool, service, raw, status, executed in query(path, AUDIT):
        cases[case_id] = {
            "case_id": case_id, "family_id": family, "active_service": active,
            "approval_record": {"tool": tool, "status": approval, "source": "recorded_simulation"},
            "generated_call": {"tool": proposed_tool, "service": service, "status": status,
                               "raw": raw, "executed": executed},
            "verdict": ("correct" if service == active else "wrong_service") if status == "valid" else status,
            "received_turns": [], "retrieved_turns": [],
        }
    for case_id, kind, role, text, sequence in query(path, TIMELINE):
        turn = {"turn_id": kind, "role": role, "text": text}
        received = cases[case_id]["received_turns"]
        if sequence != len(received):
            raise ValueError("Application timeline is out of sequence")
        received.append(turn)
        if kind in AUTHORITY:
            cases[case_id]["retrieved_turns"].append(turn)
    return {**metadata(path), "stage": "relate_shipment_application_context", "cases": list(cases.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--manifest", type=Path, required=True)
    build.add_argument("--baseline", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    inspect = commands.add_parser("show")
    inspect.add_argument("--case-id", required=True)
    for command in (build, inspect):
        command.add_argument("--store", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "build":
            if args.output.exists():
                raise FileExistsError("Use a fresh context snapshot path")
            sources, orders, turns = project(args.manifest, args.baseline)
            ingest(args.store, sources, orders, turns)
            save_json(args.output, read_context(args.store))
        else:
            result = next((row for row in read_context(args.store)["cases"] if row["case_id"] == args.case_id), None)
            if result is None:
                raise ValueError("Shipment case is not in this application context store")
            print(json.dumps(result, indent=2))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
