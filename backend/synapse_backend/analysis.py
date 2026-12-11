"""Bounded live analysis sessions. The optional worker is loaded on first use."""

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from queue import Queue
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, model_validator

from .analysis_job import AnalysisCancelled, AnalysisJob
from .circuit import CircuitDensity, edge_evidence, expand_circuit

LOGGER = logging.getLogger(__name__)
ChatHeader = Annotated[str | None, Header(alias="X-Synapse-Chat", pattern=r"^[0-9a-f]{32}$")]
CHAT_CLOSED = "This chat has been closed."


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class Conversation(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=15)
    answer: str | None = Field(default=None, max_length=4000)

    @model_validator(mode="after")
    def validate_turns(self):
        for index, message in enumerate(self.messages):
            if message.role != ("assistant" if index % 2 else "user") or not message.content.strip():
                raise ValueError("Use nonempty alternating user and assistant turns, starting with user.")
        if self.messages[-1].role != "user":
            raise ValueError("End the context with a user turn. Supply an existing answer separately.")
        if self.answer is not None and not self.answer.strip():
            raise ValueError("Enter the answer to analyze.")
        return self


class Target(BaseModel):
    index: int = Field(ge=0, le=255)
    reference_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")


class Selection(BaseModel):
    evidence_id: str | None = Field(default=None, max_length=100)
    edge_ids: list[Annotated[str, Field(max_length=100)]] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def validate_selection(self):
        if self.edge_ids and (self.evidence_id is not None or len(set(self.edge_ids)) != len(self.edge_ids)):
            raise ValueError("Select one item or a set of distinct circuit edges.")
        return self


@dataclass
class Session:
    prepared: object
    expires: float
    chat_id: str | None = None
    trace: dict | None = None
    circuit_data: bytes | None = None
    focused_circuit: dict | None = None


def install_analysis_routes(app: FastAPI, worker=None):
    checkpoint = os.environ.get("SYNAPSE_LIVE_MODEL_DIR")
    transcoder = os.environ.get("SYNAPSE_LIVE_TRANSCODER")
    sessions: dict[str, Session] = {}
    closed_chats: dict[str, float] = {}
    active: AnalysisJob | None = None
    lock = threading.Lock()

    def prune_closed_chats(now):
        for key in [key for key, expiry in closed_chats.items() if expiry <= now]:
            del closed_chats[key]

    def perform(operation, *args, chat_id=None):
        nonlocal active, worker
        with lock:
            now = time.monotonic()
            prune_closed_chats(now)
            if chat_id in closed_chats:
                raise HTTPException(409, CHAT_CLOSED)
            if active is not None:
                raise HTTPException(429, "The analysis worker is busy. Try again in a moment.")
            for key in [key for key, value in sessions.items() if value.expires <= now]:
                del sessions[key]
            job = active = AnalysisJob(chat_id)
        try:
            job.check_cancelled()
            if worker is None:
                if not checkpoint or not transcoder:
                    raise HTTPException(503, "Live analysis needs a connected model worker.")
                from .live_worker import LiveWorker

                worker = LiveWorker(checkpoint, transcoder)
            job.check_cancelled()
            result = operation(job, *args)
            job.check_cancelled()
            return result
        except AnalysisCancelled:
            raise HTTPException(409, CHAT_CLOSED) from None
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except (ImportError, OSError, RuntimeError) as error:
            LOGGER.exception("Live analysis operation failed")
            raise HTTPException(503, "The model worker could not complete this request.") from error
        except HTTPException:
            raise
        except Exception as error:
            LOGGER.exception("Unexpected live analysis failure")
            raise HTTPException(500, "The model worker could not complete this request.") from error
        finally:
            with lock:
                active = None
                job.finished.set()

    def session_for(job, key):
        with lock:
            job.check_cancelled()
            session = sessions.get(key)
            if session is None or session.chat_id != job.chat_id:
                raise HTTPException(404, "Analysis expired. Generate or prepare the answer again.")
            return session

    def prepare(job, payload, on_text=None):
        options = job.worker_options()
        if on_text is not None:
            options["on_text"] = on_text
        prepared, public = worker.prepare(payload, **options)
        with lock:
            job.check_cancelled()
            if len(sessions) >= 24:
                del sessions[next(iter(sessions))]
            key = uuid4().hex
            sessions[key] = Session(prepared, time.monotonic() + 1800, job.chat_id)
        return {"analysis_id": key, **public}

    def trace(job, key, target):
        session = session_for(job, key)
        options = job.worker_options()
        if target.reference_id is not None:
            options["reference"] = session_for(job, target.reference_id).prepared
        result = worker.trace(session.prepared, target.index, **options)
        job.check_cancelled()
        session.circuit_data = result.pop("_circuit_data", None)
        session.focused_circuit = None
        session.trace = result
        return session.trace

    def neighborhood(job, key, focus, density):
        session = session_for(job, key)
        if session.circuit_data is None:
            raise HTTPException(409, "Trace an answer token before opening a neighborhood.")
        result = expand_circuit(session.circuit_data, focus, density)
        if result is None:
            raise HTTPException(404, "That node is unavailable for the current trace.")
        session.focused_circuit = result
        return result

    def explain(job, key, selection):
        session = session_for(job, key)
        result = session.trace
        if result is None:
            raise HTTPException(409, "Trace an answer token before asking for an explanation.")
        evidence = result["evidence"]
        if selection.edge_ids:
            edges = {item["id"]: (circuit, item)
                     for circuit in (result.get("circuit"), session.focused_circuit) if circuit
                     for item in circuit["edges"]}
            if any(edge_id not in edges for edge_id in selection.edge_ids):
                raise HTTPException(404, "An edge is unavailable for the current trace.")
            evidence = [edge_evidence(*edges[edge_id]) for edge_id in selection.edge_ids]
        elif selection.evidence_id is not None:
            evidence = [item for item in evidence if item["id"] == selection.evidence_id]
            if not evidence:
                raise HTTPException(404, "That evidence is unavailable for the current trace.")
        else:
            evidence = [item for item in evidence if item["kind"] == "turn"][:5]
        return {"text": worker.explain(result, evidence, **job.worker_options()),
                "citations": [item["id"] for item in evidence]}

    @app.get("/api/v1/analysis/capabilities")
    def capabilities():
        if worker is not None:
            status = getattr(worker, "runtime_status", None)
            return status() if status is not None else {"live": True}
        if not checkpoint or not transcoder:
            return {"live": False}
        if not (Path(checkpoint) / "config.json").is_file():
            return {"live": False, "reason": "The configured model checkpoint is unavailable."}
        if any(find_spec(package) is None for package in ("torch", "transformers", "circuit_tracer", "nnsight")):
            return {"live": False, "reason": "The server is missing the model or tracing runtime."}
        from .live_worker import worker_device

        try:
            worker_device()
        except (RuntimeError, ValueError) as error:
            return {"live": False, "reason": str(error)}
        return {"live": True}

    @app.post("/api/v1/analysis/cancel")
    def close_chat(chat_id: ChatHeader = None):
        if chat_id is None:
            raise HTTPException(422, "A chat identifier is required.")
        with lock:
            now = time.monotonic()
            prune_closed_chats(now)
            closed_chats.pop(chat_id, None)
            closed_chats[chat_id] = now + 120
            if len(closed_chats) > 256:
                del closed_chats[next(iter(closed_chats))]
            for key in [key for key, session in sessions.items() if session.chat_id == chat_id]:
                del sessions[key]
            job = active if active is not None and active.chat_id == chat_id else None
            if job is not None:
                job.cancelled.set()
        # The current GPU batch can finish before another operation takes the worker.
        return {"stopping": job is not None and not job.finished.wait(timeout=10)}

    @app.post("/api/v1/analysis")
    def create(payload: Conversation, chat_id: ChatHeader = None):
        return perform(prepare, payload, chat_id=chat_id)

    @app.post("/api/v1/analysis/chat")
    def chat(payload: Conversation, chat_id: ChatHeader = None):
        if payload.answer is not None:
            raise HTTPException(422, "Chat generates a reply. Use the analysis endpoint to supply a reply.")

        def events():
            pending = Queue()

            def generate():
                try:
                    result = perform(prepare, payload, lambda text: pending.put({"text": text}), chat_id=chat_id)
                    pending.put({"result": result})
                except HTTPException as error:
                    pending.put({"error": error.detail})
                finally:
                    pending.put(None)

            threading.Thread(target=generate, daemon=True).start()
            while (event := pending.get()) is not None:
                yield json.dumps(event) + "\n"

        return StreamingResponse(events(), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/v1/analysis/{key}/trace")
    def run_trace(key: str, target: Target, chat_id: ChatHeader = None):
        return perform(trace, key, target, chat_id=chat_id)

    @app.post("/api/v1/analysis/{key}/explain")
    def run_explanation(key: str, selection: Selection, chat_id: ChatHeader = None):
        return perform(explain, key, selection, chat_id=chat_id)

    @app.get("/api/v1/analysis/{key}/circuit")
    def run_neighborhood(key: str,
                         focus: Annotated[str | None, Query(pattern=r"^[A-Za-z0-9_-]{1,128}$")] = None,
                         density: CircuitDensity = "standard", chat_id: ChatHeader = None):
        return perform(neighborhood, key, focus, density, chat_id=chat_id)
