import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from synapse_backend import live_worker
from synapse_backend.analysis import Conversation
from synapse_backend.analysis_job import AnalysisCancelled
from synapse_backend.api import create_app
from synapse_backend.circuit import pack_circuit, select_circuit
from synapse_backend.contracts import Edge, Node
from synapse_backend.live_worker import LiveWorker, explanation_evidence, project_paths, render_context, turn_influence
from synapse_backend.trace_text import align_tokens, node_context


class ExampleWorker:
    def prepare(self, payload, on_text=None, check_cancelled=None):
        answer = payload.answer or "Friday"
        if on_text:
            on_text(answer[:3])
            on_text(answer[3:])
        return answer, {"answer": answer, "tokens": [answer], "turns": [], "mode": "provided" if payload.answer else "generated"}

    def trace(self, prepared, index, reference=None, check_cancelled=None):
        if index != 0:
            raise ValueError("Select a valid answer token.")
        return {"target": reference or prepared, "paths": [], "evidence": [
            {"id": "t0", "kind": "turn", "label": "Turn 1", "detail": "Recorded turn"},
            {"id": "e0", "kind": "edge", "label": "Edge", "detail": "Local weight 1.0"},
        ]}

    def explain(self, trace, evidence):
        return trace["target"] + ": " + evidence[0]["detail"]


class CircuitWorker(ExampleWorker):
    def trace(self, prepared, index):
        result = super().trace(prepared, index)
        nodes = [Node(node_id="old", kind="embedding", position=0, token_id=1),
                 Node(node_id="new", kind="embedding", position=1, token_id=2),
                 Node(node_id="feature", kind="feature", position=1, layer=1, feature_index=19),
                 Node(node_id="out", kind="logit", position=1, token_id=3)]
        edges = [Edge(source_id=source, target_id=target, weight=weight)
                 for source, target, weight in (("old", "feature", -2), ("new", "feature", 3), ("feature", "out", 1))]
        turns = [{"span": {"start": 0, "end": 1}, "content": "Monday"},
                 {"span": {"start": 1, "end": 2}, "content": "Friday"}]
        spans = {0: (0, 0, 6), 1: (1, 0, 6)}

        def label(node):
            return node.node_id

        def describe(node):
            return node_context(node, turns, spans, prepared)

        result["circuit"] = select_circuit(nodes, edges, "out", turns, label, describe=describe)
        result["_circuit_data"] = pack_circuit(nodes, edges, "out", turns, label, describe)
        return result

    def explain(self, trace, evidence):
        return f'{evidence[0]["target"]["id"]}: {", ".join(str(item["weight"]) for item in evidence)}'


CONTEXT = [{"role": "user", "content": "Delivery moved to Friday."}]


@pytest.mark.parametrize(("answer_length", "reached_limit"), [(100, False), (256, True)])
def test_chat_accepts_longer_context_and_replies(monkeypatch, answer_length, reached_limit):
    worker = LiveWorker.__new__(LiveWorker)
    ids = [1] * 500

    class Tokenizer:
        all_special_tokens = []

        def __call__(self, prompt, **kwargs):
            return SimpleNamespace(input_ids=ids, offset_mapping=[(i, i + 1) for i in range(len(ids))])

        def decode(self, tokens, **kwargs):
            return "x" * len(tokens)

        def encode(self, prompt, **kwargs):
            return ids + [2] * answer_length

    def generate(tokens, count, on_text=None, check_cancelled=None):
        assert tokens == ids and count == 256
        return [2] * answer_length

    worker.tokenizer = Tokenizer()
    worker.generate = generate
    monkeypatch.setattr(live_worker, "render_context", lambda *_: ("x" * len(ids), [(0, len(ids))]))
    request = Conversation(messages=CONTEXT)
    prepared, result = worker.prepare(request)
    assert len(prepared[0]) == 500
    assert len(result["tokens"]) == answer_length
    assert result["reply_limit_reached"] is reached_limit
    _, supplied = worker.prepare(Conversation(messages=CONTEXT, answer="Previously generated reply"))
    assert len(supplied["tokens"]) == answer_length
    assert supplied["reply_limit_reached"] is False
    ids.extend([1] * (4097 - len(ids)))
    with pytest.raises(ValueError, match="up to 4096 context tokens.*4097"):
        worker.prepare(request)


def test_trace_limit_includes_the_reply_prefix():
    worker = LiveWorker.__new__(LiveWorker)
    prepared = ([1] * 768, [2, 3], [], {})
    with pytest.raises(ValueError, match="up to 768 input tokens.*769"):
        worker.trace(prepared, 1)


def test_streamed_chat_returns_a_traceable_session():
    with TestClient(create_app(analysis_worker=ExampleWorker())) as api:
        with api.stream("POST", "/api/v1/analysis/chat", json={"messages": CONTEXT}) as response:
            assert response.headers["content-type"].startswith("application/x-ndjson")
            first, second, final = [json.loads(line) for line in response.iter_lines()]
        assert [first, second] == [{"text": "Fri"}, {"text": "day"}]
        prepared = final["result"]
        assert prepared["answer"] == "Friday"
        assert api.post(f'/api/v1/analysis/{prepared["analysis_id"]}/trace', json={"index": 0}).status_code == 200
        assert api.post("/api/v1/analysis/chat", json={"messages": CONTEXT, "answer": "Friday"}).status_code == 422


def test_streamed_chat_reports_unavailable_worker(monkeypatch):
    monkeypatch.delenv("SYNAPSE_LIVE_MODEL_DIR", raising=False)
    with TestClient(create_app()) as api:
        response = api.post("/api/v1/analysis/chat", json={"messages": CONTEXT})
        assert json.loads(response.text) == {"error": "Live analysis needs a connected model worker."}


def test_closing_chat_cancels_its_trace_without_releasing_the_running_batch():
    started, cancelled, finish = Event(), Event(), Event()
    old = {"X-Synapse-Chat": "a" * 32}
    new = {"X-Synapse-Chat": "b" * 32}
    conversation = {"messages": CONTEXT}
    base = "/api/v1/analysis"

    class Worker(ExampleWorker):
        def trace(self, prepared, index, reference=None, check_cancelled=None):
            started.set()
            try:
                for _ in range(500):
                    check_cancelled()
                    finish.wait(.01)
                pytest.fail("Trace did not receive cancellation")
            except AnalysisCancelled:
                cancelled.set()
                assert finish.wait(5)
                raise

    with TestClient(create_app(analysis_worker=Worker())) as api, ThreadPoolExecutor(2) as pool:
        prepared = api.post(base, headers=old, json=conversation).json()
        trace_url = f'{base}/{prepared["analysis_id"]}/trace'
        assert api.post(trace_url, headers=new, json={"index": 0}).status_code == 404
        in_flight = pool.submit(api.post, trace_url, headers=old, json={"index": 0})
        assert started.wait(5)
        try:
            unrelated = api.post(base + "/cancel", headers={"X-Synapse-Chat": "c" * 32})
            assert unrelated.json() == {"stopping": False} and not cancelled.is_set()
            closing = pool.submit(api.post, base + "/cancel", headers=old)
            assert cancelled.wait(5)
            assert api.post(base, headers=new, json=conversation).status_code == 429
            assert not closing.done()
        finally:
            finish.set()
        assert closing.result(timeout=5).json() == {"stopping": False}
        assert in_flight.result(timeout=5).status_code == 409
        assert api.post(trace_url, headers=old, json={"index": 0}).status_code == 409
        assert api.post(base, headers=new, json=conversation).status_code == 200


def test_closing_chat_during_generation_drops_the_partial_session():
    started = Event()
    old = {"X-Synapse-Chat": "d" * 32}
    new = {"X-Synapse-Chat": "e" * 32}
    base = "/api/v1/analysis"
    conversation = {"messages": CONTEXT}

    class Worker(ExampleWorker):
        def prepare(self, payload, on_text=None, check_cancelled=None):
            if on_text:
                on_text("A partial reply")
                started.set()
                for _ in range(500):
                    check_cancelled()
                    pause.wait(.01)
                pytest.fail("Generation did not receive cancellation")
            return super().prepare(payload)

    pause = Event()
    with TestClient(create_app(analysis_worker=Worker())) as api, ThreadPoolExecutor(1) as pool:
        chat = pool.submit(api.post, base + "/chat", headers=old, json=conversation)
        assert started.wait(5)
        assert api.post(base + "/cancel", headers=old).json() == {"stopping": False}
        assert [json.loads(line) for line in chat.result(timeout=5).iter_lines()] == [
            {"text": "A partial reply"}, {"error": "This chat has been closed."},
        ]
        assert api.post(base, headers=old, json=conversation).status_code == 409
        assert api.post(base, headers=new, json=conversation).status_code == 200


def test_variant_trace_uses_the_original_reply_tokens():
    with TestClient(create_app(analysis_worker=ExampleWorker())) as api:
        baseline = api.post("/api/v1/analysis", json={"messages": CONTEXT, "answer": "Monday"}).json()
        variant = api.post("/api/v1/analysis", json={"messages": CONTEXT, "answer": "Friday"}).json()
        trace = f'/api/v1/analysis/{variant["analysis_id"]}/trace'
        assert api.post(trace, json={"index": 0}).json()["target"] == "Friday"
        assert api.post(trace, json={"index": 0, "reference_id": baseline["analysis_id"]}).json()["target"] == "Monday"
        assert api.post(trace, json={"index": 0, "reference_id": "0" * 32}).status_code == 404


def test_capabilities_requires_an_available_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setenv("SYNAPSE_LIVE_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("SYNAPSE_LIVE_TRANSCODER", "owner/transcoder")
    with TestClient(create_app()) as api:
        assert api.get("/api/v1/analysis/capabilities").json() == {
            "live": False, "reason": "The configured model checkpoint is unavailable.",
        }


def test_turn_influence_follows_signed_paths_and_groups_repeated_features():
    nodes = [Node(node_id="first", kind="feature", layer=0, position=0, feature_index=10),
             Node(node_id="repeat", kind="feature", layer=0, position=1, feature_index=10),
             Node(node_id="later", kind="feature", layer=1, position=2, feature_index=20),
             Node(node_id="target", kind="logit", position=2, token_id=3)]
    edges = [Edge(source_id=source, target_id=target, weight=weight) for source, target, weight in (
        ("first", "later", 3), ("repeat", "later", -1), ("later", "target", -2),
    )]
    turns = [{"role": "user", "content": "Before", "span": {"start": 0, "end": 2}},
             {"role": "assistant", "content": "Okay", "span": {"start": 2, "end": 3}}]
    summary = turn_influence(nodes, edges, "target", turns)
    assert summary[0]["features"] == [{"layer": 0, "index": 10, "support": -.5}]
    assert summary[1]["features"] == [{"layer": 1, "index": 20, "support": -1}]


def test_branch_explanation_is_bound_to_the_current_trace():
    with TestClient(create_app(analysis_worker=CircuitWorker())) as api:
        prepared = api.post("/api/v1/analysis", json={"messages": CONTEXT}).json()
        base = "/api/v1/analysis/" + prepared["analysis_id"]
        trace = api.post(base + "/trace", json={"index": 0}).json()
        assert "_circuit_data" not in trace
        circuit = trace["circuit"]
        assert circuit["junction_id"] == "feature"
        branch = [edge["id"] for edge in circuit["edges"] if edge["target_id"] == "feature"]
        assert len(branch) == 2
        assert api.post(base + "/explain", json={"edge_ids": branch}).json() == {
            "text": "feature: 3.0, -2.0", "citations": branch,
        }
        assert api.post(base + "/explain", json={"edge_ids": [branch[0], "missing"]}).status_code == 404
        assert api.post(base + "/explain", json={"edge_ids": [branch[0], branch[0]]}).status_code == 422
        focused = api.get(base + "/circuit", params={"focus": "feature"})
        assert focused.status_code == 200 and focused.json()["focus_id"] == "feature"
        assert next(n for n in focused.json()["nodes"] if n["id"] == "feature")["anchor"]["text"] == "Friday"
        expanded = api.get(base + "/circuit", params={"density": "expanded"})
        assert expanded.status_code == 200 and expanded.json()["density"] == "expanded"
        assert expanded.json()["focus_id"] is None
        assert api.get(base + "/circuit", params={"focus": "missing"}).status_code == 404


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


def test_live_explainer_evidence_keeps_chat_text_and_direction_without_internal_numbers():
    turns = [{"content": "📦 42 Market Street", "span": {"start": 0, "end": 3}}]
    spans = align_tokens([(3, 5), (5, 8), (8, 22), (22, 23)], [(4, 22)])
    node = Node(node_id="word", kind="embedding", position=1, token_id=123)
    source = node_context(node, turns, spans, "Tuesday")
    assert source["anchor"]["text"] == " 42"
    assert source["anchor"]["start"] == 1
    item = {"kind": "edge", "source": {"kind": "embedding", **source},
            "target": {"kind": "logit", "token_text": " Tuesday", "token_id": 456}, "weight": -5.66}
    assert explanation_evidence(item) == {
        "source": {"input_text": "42", "nearby_chat_text": "📦 42 Market Street"},
        "target": {"reply_text": "Tuesday"}, "local_effect": "subtracts from target score",
    }


def test_live_explainer_sends_grounded_evidence_and_rejects_numbered_labels():
    class ExplainerTokenizer:
        all_special_tokens = []

        @staticmethod
        def apply_chat_template(turns, **_kwargs):
            return turns[0]["content"]

        @staticmethod
        def decode(value, **_kwargs):
            return value

    def generate(prompt, _limit, check_cancelled=None):
        assert "River Street" in prompt
        assert "subtracts from target score" in prompt
        assert "-5.66" not in prompt and "1711" not in prompt
        return "Feature 1711 lowers the score."

    worker = LiveWorker.__new__(LiveWorker)
    worker.tokenizer = ExplainerTokenizer()
    worker.generate = generate
    with pytest.raises(RuntimeError, match="readable explanation"):
        worker.explain({"target": "River"}, [{
            "kind": "edge", "source": {"kind": "feature", "anchor": {"phrase": "River Street"}, "feature_index": 1711},
            "target": {"kind": "logit", "token_text": "River"}, "weight": -5.66,
        }])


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


def test_live_projection_keeps_two_measured_branches_from_one_turn():
    nodes = [
        Node(node_id="left", kind="embedding", position=0, token_id=4),
        Node(node_id="right", kind="embedding", position=1, token_id=5),
        Node(node_id="shared", kind="feature", position=1, layer=2, feature_index=77),
        Node(node_id="out", kind="logit", position=2, token_id=8),
    ]
    edges = [
        Edge(source_id="left", target_id="shared", weight=2),
        Edge(source_id="right", target_id="shared", weight=-1),
        Edge(source_id="shared", target_id="out", weight=3),
    ]
    paths, evidence = project_paths(nodes, edges, "out", [
        {"span": {"start": 0, "end": 2}, "content": "Changed to Friday"},
    ], str)

    assert [path["turn_index"] for path in paths] == [0, 0]
    assert [[node["graph_node_id"] for node in path["nodes"]] for path in paths] == [
        ["left", "shared", "out"], ["right", "shared", "out"],
    ]
    assert [[edge["weight"] for edge in path["edges"]] for path in paths] == [[2, 3], [-1, 3]]
    assert sum(item["kind"] == "turn" for item in evidence) == 1
    ids = {item["id"] for item in evidence}
    assert all(item["id"] in ids for path in paths for item in path["nodes"] + path["edges"])


def test_live_projection_keeps_divergent_relationships_from_one_input_token():
    nodes = [
        Node(node_id="in", kind="embedding", position=0, token_id=4),
        Node(node_id="left", kind="feature", position=0, layer=1, feature_index=77),
        Node(node_id="right", kind="feature", position=0, layer=2, feature_index=78),
        Node(node_id="out", kind="logit", position=1, token_id=8),
    ]
    edges = [
        Edge(source_id="in", target_id="left", weight=1),
        Edge(source_id="in", target_id="right", weight=1),
        Edge(source_id="left", target_id="out", weight=3),
        Edge(source_id="right", target_id="out", weight=2),
    ]

    paths, _ = project_paths(nodes, edges, "out", [
        {"span": {"start": 0, "end": 1}, "content": "Friday"},
    ], str)

    assert [[node["graph_node_id"] for node in path["nodes"]] for path in paths] == [
        ["in", "left", "out"], ["in", "right", "out"],
    ]
