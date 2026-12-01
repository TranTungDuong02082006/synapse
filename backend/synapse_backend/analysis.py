"""Bounded live analysis sessions. The optional worker is loaded on first use."""

import os
import threading
import time
from dataclasses import dataclass
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, model_validator

from .circuit import CircuitDensity, edge_evidence, expand_circuit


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
    trace: dict | None = None
    circuit_data: bytes | None = None
    focused_circuit: dict | None = None


def install_analysis_routes(app: FastAPI, worker=None):
    checkpoint = os.environ.get("SYNAPSE_LIVE_MODEL_DIR")
    transcoder = os.environ.get("SYNAPSE_LIVE_TRANSCODER")
    sessions: dict[str, Session] = {}
    lock = threading.Lock()

    def perform(operation, *args):
        nonlocal worker
        if not lock.acquire(blocking=False):
            raise HTTPException(429, "The analysis worker is busy. Try again in a moment.")
        try:
            now = time.monotonic()
            for key in [key for key, value in sessions.items() if value.expires <= now]:
                del sessions[key]
            if worker is None:
                if not checkpoint or not transcoder:
                    raise HTTPException(503, "Live analysis needs a connected model worker.")
                from .live_worker import LiveWorker

                worker = LiveWorker(checkpoint, transcoder)
            return operation(*args)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except (ImportError, OSError, RuntimeError) as error:
            import logging

            logging.getLogger(__name__).exception("Live analysis operation failed")
            raise HTTPException(503, "The model worker could not complete this request.") from error
        finally:
            lock.release()

    def session_for(key):
        if key not in sessions:
            raise HTTPException(404, "Analysis expired. Generate or prepare the answer again.")
        return sessions[key]

    def prepare(payload):
        prepared, public = worker.prepare(payload)
        if len(sessions) >= 24:
            del sessions[next(iter(sessions))]
        key = uuid4().hex
        sessions[key] = Session(prepared, time.monotonic() + 1800)
        return {"analysis_id": key, **public}

    def trace(key, index):
        session = session_for(key)
        result = worker.trace(session.prepared, index)
        session.circuit_data = result.pop("_circuit_data", None)
        session.focused_circuit = None
        session.trace = result
        return session.trace

    def neighborhood(key, focus, density):
        session = session_for(key)
        if session.circuit_data is None:
            raise HTTPException(409, "Trace an answer token before opening a neighborhood.")
        result = expand_circuit(session.circuit_data, focus, density)
        if result is None:
            raise HTTPException(404, "That node is unavailable for the current trace.")
        session.focused_circuit = result
        return result

    def explain(key, selection):
        session = session_for(key)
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
        return {"text": worker.explain(result, evidence), "citations": [item["id"] for item in evidence]}

    @app.get("/api/v1/analysis/capabilities")
    def capabilities():
        return {"live": worker is not None or bool(checkpoint and transcoder)}

    @app.post("/api/v1/analysis")
    def create(payload: Conversation):
        return perform(prepare, payload)

    @app.post("/api/v1/analysis/{key}/trace")
    def run_trace(key: str, target: Target):
        return perform(trace, key, target.index)

    @app.post("/api/v1/analysis/{key}/explain")
    def run_explanation(key: str, selection: Selection):
        return perform(explain, key, selection)

    @app.get("/api/v1/analysis/{key}/circuit")
    def run_neighborhood(key: str,
                         focus: Annotated[str | None, Query(pattern=r"^[A-Za-z0-9_-]{1,128}$")] = None,
                         density: CircuitDensity = "standard"):
        return perform(neighborhood, key, focus, density)
