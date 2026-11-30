from fastapi.testclient import TestClient

from synapse_backend.api import create_app
from synapse_backend.contracts import Edge, Node
from synapse_backend.live_worker import project_paths, render_context


class ExampleWorker:
    def prepare(self, payload):
        answer = payload.answer or "Friday"
        return answer, {"answer": answer, "tokens": [answer], "turns": [], "mode": "provided" if payload.answer else "generated"}

    def trace(self, prepared, index):
        if index != 0:
            raise ValueError("Select a valid answer token.")
        return {"target": prepared, "paths": [], "evidence": [
            {"id": "t0", "kind": "turn", "label": "Turn 1", "detail": "Recorded turn"},
            {"id": "e0", "kind": "edge", "label": "Edge", "detail": "Local weight 1.0"},
        ]}

    def explain(self, trace, evidence):
        return trace["target"] + ": " + evidence[0]["detail"]


CONTEXT = [{"role": "user", "content": "Delivery moved to Friday."}]


def test_live_prepare_trace_and_grounded_selection():
    with TestClient(create_app(analysis_worker=ExampleWorker())) as api:
        assert api.get("/api/v1/analysis/capabilities").json() == {"live": True}
        result = api.post("/api/v1/analysis", json={"messages": CONTEXT}).json()
        assert result["mode"] == "generated" and result["answer"] == "Friday"
        supplied = api.post("/api/v1/analysis", json={"messages": CONTEXT, "answer": "Monday"}).json()
        assert supplied["mode"] == "provided" and supplied["tokens"] == ["Monday"]
        base = "/api/v1/analysis/" + supplied["analysis_id"]
        assert api.post(base + "/explain", json={}).status_code == 409
        assert api.post(base + "/trace", json={"index": 1}).status_code == 422
        assert api.post(base + "/trace", json={"index": 0}).json()["target"] == "Monday"
        assert api.post(base + "/explain", json={}).json()["citations"] == ["t0"]
        assert api.post(base + "/explain", json={"evidence_id": "e0"}).json() == {
            "text": "Monday: Local weight 1.0", "citations": ["e0"]
        }
        assert api.post(base + "/explain", json={"evidence_id": "missing"}).status_code == 404
        assert api.post("/api/v1/analysis/missing/trace", json={"index": 0}).status_code == 404


def test_missing_worker_and_invalid_dialogue(monkeypatch):
    monkeypatch.delenv("SYNAPSE_LIVE_MODEL_DIR", raising=False)
    monkeypatch.delenv("SYNAPSE_LIVE_TRANSCODER", raising=False)
    with TestClient(create_app()) as api:
        assert api.get("/api/v1/analysis/capabilities").json() == {"live": False}
        assert api.post("/api/v1/analysis", json={"messages": CONTEXT}).status_code == 503
        assert api.post("/api/v1/analysis", json={"messages": CONTEXT * 2}).status_code == 422
        assert api.post("/api/v1/analysis", json={"messages": CONTEXT, "answer": " "}).status_code == 422


def test_exact_content_alignment_ignores_role_and_repeated_text():
    class Template:
        @staticmethod
        def apply_chat_template(messages, **_kwargs):
            return "".join(f"<start>{m['role']}\n{m['content']}<end>" for m in messages) + "<start>assistant\n"

    turns = [{"role": "user", "content": "user"}, {"role": "assistant", "content": "user"}]
    prompt, spans = render_context(Template(), turns)
    assert [prompt[a:b] for a, b in spans] == ["user", "user"]
    assert spans[0][0] == len("<start>user\n")
    assert spans[1][0] > spans[0][1]


def test_live_projection_preserves_direction_weight_and_turn_evidence():
    nodes = [
        Node(node_id="in", kind="embedding", position=0, token_id=4),
        Node(node_id="f", kind="feature", position=0, layer=2, feature_index=77),
        Node(node_id="out", kind="logit", position=1, token_id=8),
    ]
    edges = [Edge(source_id="in", target_id="f", weight=-2), Edge(source_id="f", target_id="out", weight=3)]
    paths, evidence = project_paths(nodes, edges, "out", [
        {"span": {"start": 0, "end": 1}, "content": "Changed to Friday"},
        {"span": {"start": 1, "end": 2}, "content": "When is delivery?"},
    ], str)
    assert [path["turn_index"] for path in paths] == [0]
    assert [node["kind"] for node in paths[0]["nodes"]] == ["embedding", "feature", "logit"]
    assert [edge["weight"] for edge in paths[0]["edges"]] == [-2, 3]
    assert evidence[0]["excerpt"] == "Changed to Friday"
