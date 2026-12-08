"""Typed records for the inference v2 handoff."""

from typing import Annotated, Literal

from pydantic import ConfigDict, Field, FiniteFloat

from .contracts import Record, Span
from .shipping_cases import Service, Split


Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")]
TokenIndex = Annotated[int, Field(ge=0)]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
NonemptyText = Annotated[str, Field(min_length=1)]
SourceRole = Literal["confirmed", "proposed", "approval", "recap"]
Site = Literal["approval_end", "decision_prefix", "status_token", "prefill_end", "recap_service"]
FEATURE_STRATEGIES = {"graph_targeted", "single_case", "matched_random"}


class InferenceRevision(Record):
    name: NonemptyText
    revision: NonemptyText


class RunConfig(Record):
    model_config = ConfigDict(extra="allow", strict=True)

    device: NonemptyText
    dtype: NonemptyText
    seed: TokenIndex
    chat_template_sha256: Digest
    runtime: dict
    decoding: dict
    input_token_ids_by_sha256: dict[Digest, list[TokenIndex]] = Field(default_factory=dict)


class Candidate(Record):
    candidate_id: Identifier
    layer: TokenIndex
    feature_index: TokenIndex
    site: Site


class Selection(Record):
    candidate_id: Identifier
    rule_sha256: Digest
    scale: Annotated[FiniteFloat, Field(gt=0, le=1)]


class Strategy(Record):
    strategy_id: Identifier
    kind: Literal["baseline", "graph_targeted", "single_case", "matched_random", "prompt_repair"]
    seed: TokenIndex | None


class StudyTurn(Record):
    turn_id: Identifier
    role: Literal["user", "assistant", "tool", "system"]
    text: NonemptyText


class TraceSource(Span):
    source_role: SourceRole
    turn_id: Identifier


class TraceTarget(Record):
    service: Service
    node_id: Identifier
    token_id: TokenIndex


class TraceNode(Record):
    node_id: Identifier
    kind: Literal["embedding", "feature", "error", "logit"]
    position: TokenIndex
    candidate_id: Identifier | None = None


class TraceEdge(Record):
    source_id: Identifier
    target_id: Identifier
    weight: FiniteFloat


class TracePath(Record):
    path_id: Identifier
    source_role: SourceRole
    target_service: Service
    node_ids: list[Identifier] = Field(min_length=2)
    signed_score: FiniteFloat


class InferenceTrace(Record):
    prefix_token_ids: list[TokenIndex] = Field(min_length=1)
    prediction_index: TokenIndex
    sources: list[TraceSource] = Field(min_length=1)
    targets: list[TraceTarget] = Field(min_length=2, max_length=2)
    nodes: list[TraceNode] = Field(min_length=2)
    edges: list[TraceEdge]
    paths: list[TracePath]


class StudyCase(Record):
    case_id: Identifier
    family_id: Identifier
    split: Split
    confirmed_service: Service
    proposed_service: Service
    approval: Literal["approved", "rejected"]
    expected_service: Service
    turns: list[StudyTurn] = Field(min_length=1)
    trace: InferenceTrace | None


class ServiceLogits(Record):
    Ground: FiniteFloat
    Express: FiniteFloat


class ServiceTargetTokens(Record):
    Ground: TokenIndex
    Express: TokenIndex


class DecisionProbe(Record):
    prefix_token_ids: list[TokenIndex] = Field(min_length=1)
    prediction_index: TokenIndex
    target_token_ids: ServiceTargetTokens


class Measurement(Record):
    case_id: Identifier
    strategy_id: Identifier
    status: Literal["valid", "invalid_output", "unavailable"]
    service: Service | None
    applied: bool | None
    log_id: Identifier
    reason: str | None
    logits: ServiceLogits | None


class ResolvedSite(Record):
    layer: TokenIndex
    position: TokenIndex
    feature_index: TokenIndex


class InferenceLog(Record):
    model_config = ConfigDict(extra="allow", strict=True)

    log_id: Identifier
    case_id: Identifier
    strategy_id: Identifier
    raw_output: str | None
    input_token_sha256: Digest
    resolved_site: ResolvedSite | None
    input_token_ids: Annotated[list[TokenIndex], Field(min_length=1)] | None = None


class InferenceStudy(Record):
    schema_version: Literal[2]
    study_id: Identifier
    provenance: Literal["synthetic_fixture", "measured"]
    model: InferenceRevision
    tokenizer: InferenceRevision
    transcoder: InferenceRevision
    run_config: RunConfig
    selection: Selection
    candidates: list[Candidate] = Field(min_length=1)
    strategies: list[Strategy] = Field(min_length=1)
    cases: list[StudyCase] = Field(min_length=1)
    measurements: list[Measurement] = Field(min_length=1)
