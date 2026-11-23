from math import isclose
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Revision(Record):
    name: str
    revision: str


class Span(Record):
    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def nonempty(self):
        if self.end <= self.start:
            raise ValueError("Token span must be nonempty")
        return self


class Turn(Record):
    turn_id: str
    role: str
    text: str
    span: Span


class Fact(Record):
    turn_id: str
    text: str
    span: Span
    answer_token_id: int = Field(ge=0)


class Node(Record):
    node_id: str
    kind: Literal["embedding", "feature", "error", "logit"]
    position: int | None = Field(ge=0)
    feature_id: str | None = None
    layer: int | None = Field(default=None, ge=0)
    feature_index: int | None = Field(default=None, ge=0)
    token_id: int | None = Field(default=None, ge=0)


class Edge(Record):
    source_id: str
    target_id: str
    weight: FiniteFloat


class Scores(Record):
    old: FiniteFloat
    new: FiniteFloat

    @property
    def margin(self) -> float:
        return self.new - self.old


class Knockout(Record):
    evidence_id: str
    case_id: str
    turn_id: str
    method: str = "turn_attention_knockout"
    before: Scores
    after: Scores
    delta: FiniteFloat
    log_ref: str
    conclusion: Literal["inconclusive"] = "inconclusive"

    @model_validator(mode="after")
    def check_delta(self):
        if not isclose(self.delta, self.after.margin - self.before.margin, abs_tol=1e-9):
            raise ValueError("Knockout delta must equal the difference in margins")
        return self


class Case(Record):
    case_id: str
    title: str
    actual_answer: str
    expected_answer: str
    correct: bool
    input_token_ids: list[int] = Field(min_length=1)
    turns: list[Turn] = Field(min_length=2)
    old_fact: Fact
    new_fact: Fact
    logit_node_id: str
    eta: FiniteFloat = Field(ge=0, le=1)
    nodes: list[Node]
    edges: list[Edge]
    evidence: list[Knockout] = Field(default_factory=list)

    @model_validator(mode="after")
    def graph_references(self):
        turns = {turn.turn_id: turn for turn in self.turns}
        nodes = {node.node_id: node for node in self.nodes}
        if len(turns) != len(self.turns) or len(nodes) != len(self.nodes):
            raise ValueError("Duplicate turn or node ID")
        if any(turn.span.end > len(self.input_token_ids) for turn in self.turns):
            raise ValueError("Turn span exceeds input tokens")
        for fact in (self.old_fact, self.new_fact):
            turn = turns.get(fact.turn_id)
            if turn is None or not (
                turn.span.start <= fact.span.start < fact.span.end <= turn.span.end
            ):
                raise ValueError("Fact must be inside its turn")
        if self.old_fact.answer_token_id == self.new_fact.answer_token_id:
            raise ValueError("Answer tokens must be distinct")
        target = nodes.get(self.logit_node_id)
        fact = self.new_fact if self.correct else self.old_fact
        if target is None or target.kind != "logit" or target.token_id != fact.answer_token_id:
            raise ValueError("Target logit must match the observed old or new answer token")
        if any(
            node.position is not None and node.position >= len(self.input_token_ids)
            for node in self.nodes
        ):
            raise ValueError("Graph node position exceeds input tokens")
        if any(edge.source_id not in nodes or edge.target_id not in nodes for edge in self.edges):
            raise ValueError("Edge references an unknown node")
        if any(item.case_id != self.case_id or item.turn_id not in turns for item in self.evidence):
            raise ValueError("Evidence references an unknown case or turn")
        return self


class Dataset(Record):
    schema_version: Literal[1]
    dataset_id: str
    source: str
    seed: int
    model: Revision
    tokenizer: Revision
    transcoder: Revision
    tracing: dict
    cases: list[Case] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_case_ids(self):
        if len({case.case_id for case in self.cases}) != len(self.cases):
            raise ValueError("Duplicate case ID")
        return self


class CaseSummary(Record):
    case_id: str
    title: str
    correct: bool


class AttributionPath(Record):
    fact: Literal["old", "new"]
    nodes: list[Node]
    edges: list[Edge]


class CaseDetail(CaseSummary):
    actual_answer: str
    expected_answer: str
    turns: list[Turn]
    old_fact: Fact
    new_fact: Fact
    eta: FiniteFloat | None = Field(ge=0, le=1)
    paths: list[AttributionPath]
    evidence: list[Knockout]


class Health(Record):
    status: Literal["ready"]
    dataset_id: str
