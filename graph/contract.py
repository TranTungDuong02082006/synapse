"""Validate v1 source bytes and derive graph identities before opening a store."""

import hashlib
import json
import re
import sys
from collections import Counter, deque
from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path
from types import CodeType, FunctionType, MappingProxyType
from typing import Literal, Mapping

from pydantic import ValidationError
PRODUCER_PRELOADED = 'synapse_backend.contracts' in sys.modules
from synapse_backend import contracts as producer_contracts
from synapse_backend.contracts import Case, Dataset, Knockout

LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
PRODUCER_SOURCE_FILE = Path(producer_contracts.__file__)
REVIEWED_PRODUCER_SHA256 = "4fe0e68678f459b9201890cf832891b705e074e67c0ad4e4f079312a7d00f186"
REVIEWED_DATASET_SCHEMA_SHA256 = "25c23e0c20cc0ec716a381e8a5ed310a98087966617815c2ce546302f851c1aa"


def _verify_preloaded_producer(source: bytes, digest: str) -> None:
    """Attest already-imported v1 models without executing another producer module."""
    error = "unverified preloaded producer contracts.py, start a fresh graph.importer CLI process"
    if digest != REVIEWED_PRODUCER_SHA256:
        raise RuntimeError(error)
    schema = json.dumps(Dataset.model_json_schema(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if hashlib.sha256(schema.encode()).hexdigest() != REVIEWED_DATASET_SCHEMA_SHA256:
        raise RuntimeError(error)

    # Pydantic's JSON Schema describes fields. Compare the Python methods (including
    # validators and the margin property) separately against compiled, unexecuted source.
    compiled = compile(source, str(PRODUCER_SOURCE_FILE), "exec", dont_inherit=True)
    for class_code in compiled.co_consts:
        if not isinstance(class_code, CodeType):
            continue
        model = getattr(producer_contracts, class_code.co_name, None)
        if not isinstance(model, type) or model.model_config != {"extra": "forbid", "strict": True}:
            raise RuntimeError(error)
        expected = {method.co_name: method for method in class_code.co_consts
                    if isinstance(method, CodeType) and not method.co_name.startswith("<")}
        actual = {}
        for name, member in vars(model).items():
            if isinstance(member, (classmethod, staticmethod)):
                member = member.__func__
            elif isinstance(member, property):
                member = member.fget
            if isinstance(member, FunctionType) and member.__module__ == producer_contracts.__name__:
                actual[name] = member.__code__
        if actual != expected:
            raise RuntimeError(error)


PRODUCER_SOURCE_SHA256 = hashlib.sha256(PRODUCER_SOURCE_FILE.read_bytes()).hexdigest()


def verify_producer_source(source: bytes) -> None:
    """Check producer identity before attributing its source in a build recipe."""
    if PRODUCER_PRELOADED:
        _verify_preloaded_producer(source, PRODUCER_SOURCE_SHA256)


Profile = Literal["measured", "fixture"]
PUBLIC_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
PATH_PART = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
CHECKSUM_LINE = re.compile(r"([0-9a-fA-F]{64}) [ *](.+)")
SURROGATE = re.compile(r"[\ud800-\udfff]")
MEASUREMENTS = "measurements.json"
LEGACY_PILOT_HASHES = (
    "52d3b16dacd5a77959f03421a5d607ef013a4498378668cbfbeb3592b0515da5",
    "8b0d6b67b9f0989f6d2fe8299d5f6b86aca14561438e6bc144ce0039d2cf3889",
)
FIXTURE_MARKER = "fixture-only"
METHOD = "turn_attention_knockout"


class ContractError(ValueError):
    """An invalid input package, before any database writes."""


@dataclass(frozen=True, slots=True)
class EvidenceLocator:
    filename: str
    sha256: str
    record_index: int


@dataclass(frozen=True, slots=True)
class CaseKeys:
    case_key: str
    trace_key: str
    node_keys: Mapping[str, str]
    turn_keys: Mapping[str, str]
    evidence_keys: Mapping[str, str]
    evidence_locators: Mapping[str, EvidenceLocator]


@dataclass(frozen=True, slots=True)
class ValidatedBundle:
    dataset: Dataset
    dataset_sha256: str
    file_hashes: Mapping[str, str]
    files: Mapping[str, bytes]
    manifest_bytes: bytes
    cases: Mapping[str, CaseKeys]
    feature_keys: Mapping[str, str]
    model_key: str
    tokenizer_key: str
    dictionary_key: str
    dictionary_variant: str


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_key(tag: str, *parts: str | int) -> str:
    encoded = json.dumps(
        ["synapse-key-v1", tag, *parts], ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return _sha256(encoded)


def _safe_name(name: str, field: str) -> None:
    if not all(PATH_PART.fullmatch(part) for part in name.split("/")):
        raise ContractError(f"{field}: unsafe relative bundle path {name!r}")


def _read_member(root: Path, name: str) -> bytes:
    _safe_name(name, "manifest")
    path = root
    for part in name.split("/"):
        path /= part
        if path.is_symlink():
            raise ContractError(f"manifest: symlink is forbidden for {name!r}")
    try:
        if not path.resolve(strict=True).is_relative_to(root) or not path.is_file():
            raise ContractError(f"manifest: expected a regular bundled file for {name!r}")
        return path.read_bytes()
    except (OSError, RuntimeError) as error:
        raise ContractError(f"manifest: cannot read {name!r}: {error}") from error


def _read_bundle(dataset_path: Path, manifest_path: Path):
    root = manifest_path.parent.resolve()
    if dataset_path.parent.resolve() != root:
        raise ContractError("manifest: dataset and checksum manifest must share a bundle directory")
    manifest_bytes = _read_member(root, manifest_path.name)
    hashes = {}
    try:
        lines = manifest_bytes.decode("ascii").splitlines()
    except UnicodeDecodeError as error:
        raise ContractError("manifest: expected an ASCII SHA256SUMS file") from error
    for line in lines:
        match = CHECKSUM_LINE.fullmatch(line)
        if match is None:
            raise ContractError(f"manifest: invalid SHA-256 line {line!r}")
        checksum, name = match.groups()
        _safe_name(name, "manifest")
        if name in hashes or name == manifest_path.name:
            raise ContractError(f"manifest: duplicate or reserved filename {name!r}")
        hashes[name] = checksum.lower()
    if dataset_path.name not in hashes:
        raise ContractError(f"manifest: no checksum for {dataset_path.name!r}")
    files = {}
    for name, checksum in hashes.items():
        data = _read_member(root, name)
        if _sha256(data) != checksum:
            raise ContractError(f"checksum mismatch for {name!r}")
        files[name] = data
    return manifest_bytes, hashes, files


def _unique_fields(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("duplicate JSON object key")
    return result


def _check_unicode(value, path: str) -> None:
    if isinstance(value, str):
        if SURROGATE.search(value):
            raise ContractError(f"{path}: unpaired Unicode surrogate")
    elif isinstance(value, dict):
        case_id = value.get("case_id")
        if isinstance(case_id, str):
            path = f"{path} case {case_id!r}"
        for key, item in value.items():
            if SURROGATE.search(key):
                raise ContractError(f"{path}: invalid Unicode in object member name {key!r}")
            _check_unicode(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_unicode(item, f"{path}[{index}]")


def _json_object(data: bytes, name: str) -> dict:
    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError) as error:
        raise ContractError(f"{name}: invalid JSON: {error}") from error
    if not isinstance(value, dict):
        raise ContractError(f"{name}: expected a JSON object")
    # UTF-8 decoding already covers raw characters. JSON escape sequences
    # can still produce unpaired surrogates in Python strings.
    if b"\\u" in data:
        try:
            _check_unicode(value, name)
        except RecursionError as error:
            raise ContractError(f"{name}: JSON exceeds supported nesting") from error
    return value


def _validate_dataset(raw: dict) -> Dataset:
    if type(raw.get("schema_version")) is not int or raw["schema_version"] != 1:
        raise ContractError("schema_version: expected integer 1")
    try:
        return Dataset.model_validate(raw)
    except ValidationError as error:
        diagnostics = []
        for issue in error.errors(include_input=False, include_url=False, include_context=False):
            loc = issue["loc"]
            message = issue["msg"]
            if len(loc) >= 2 and loc[0] == "cases" and isinstance(loc[1], int):
                case = raw["cases"][loc[1]]
                case_id = case.get("case_id", loc[1]) if isinstance(case, dict) else loc[1]
                field = ".".join(map(str, loc[2:]))
                if not field:
                    field = {
                        "Duplicate turn or node ID": "turns/nodes",
                        "Turn span exceeds input tokens": "turns.span",
                        "Fact must be inside its turn": "old_fact/new_fact.span",
                        "Answer tokens must be distinct": "old_fact/new_fact.answer_token_id",
                        "Target logit must match the observed old or new answer token": "logit_node_id",
                        "Graph node position exceeds input tokens": "nodes.position",
                        "Edge references an unknown node": "edges",
                        "Evidence references an unknown case or turn": "evidence",
                    }.get(message.removeprefix("Value error, "), "case")
                diagnostics.append(f"case {case_id!r} {field}: {message}")
            elif not loc and message == "Value error, Duplicate case ID":
                counts = Counter(case["case_id"] for case in raw["cases"])
                diagnostics.extend(f"case {case_id!r} case_id: duplicate case ID"
                                   for case_id, count in counts.items() if count > 1)
            else:
                diagnostics.append(f"{'.'.join(map(str, loc)) or 'dataset'}: {message}")
        raise ContractError("\n".join(diagnostics)) from error


def _validate_metadata(dataset: Dataset, profile: Profile) -> str:
    sources = {"measured": "synthetic_update_model_runs", "fixture": "synthetic_fixture"}
    if profile not in sources:
        raise ContractError(f"profile: unsupported validation profile {profile!r}")
    if dataset.source != sources[profile]:
        raise ContractError(f"source: {dataset.source!r} is invalid in the {profile!r} profile")
    if not dataset.dataset_id.strip():
        raise ContractError("dataset_id: expected a nonempty identifier")
    _require_int64(dataset.seed, "seed")
    for name in ("model", "tokenizer", "transcoder"):
        ref = getattr(dataset, name)
        if not ref.name.strip() or not ref.revision.strip():
            raise ContractError(f"{name}: expected nonempty name and revision")
        if profile == "measured" and ref.revision.strip().lower() in {
            "fixture", "main", "master", "head", "latest",
        }:
            raise ContractError(f"{name}.revision: expected a pinned revision")

    tracing = dataset.tracing
    try:
        json.dumps(tracing, allow_nan=False)
    except (ValueError, RecursionError) as error:
        raise ContractError("tracing: expected finite JSON parameters") from error
    if profile == "measured":
        for field in ("device", "dtype"):
            if not isinstance(tracing.get(field), str) or not tracing[field].strip():
                raise ContractError(f"tracing.{field}: expected a nonempty string")
        for field in ("batch_size", "max_features"):
            if type(tracing.get(field)) is not int or tracing[field] < 1:
                raise ContractError(f"tracing.{field}: expected a positive integer")
        for field in ("node_threshold", "edge_threshold"):
            value = tracing.get(field)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ContractError(f"tracing.{field}: expected a finite value in [0, 1]")

    # The producer's Hugging Face source uses org/repo[/dictionary-variant].
    source_variant = dataset.transcoder.name.split("/", 2)[2:]
    variant = tracing.get("dictionary_variant", source_variant[0] if source_variant else "default")
    if not isinstance(variant, str) or not variant.strip():
        raise ContractError("tracing.dictionary_variant: expected a nonempty string")
    if source_variant and variant != source_variant[0]:
        raise ContractError("tracing.dictionary_variant: disagrees with the transcoder source")
    return variant


def _validate_edges(case: Case) -> None:
    outgoing = {node.node_id: [] for node in case.nodes}
    incoming_count = dict.fromkeys(outgoing, 0)
    pairs = set()
    for index, edge in enumerate(case.edges):
        pair = edge.source_id, edge.target_id
        if pair in pairs:
            raise ContractError(f"case {case.case_id!r} edges[{index}]: duplicate endpoints {pair!r}")
        pairs.add(pair)
        outgoing[edge.source_id].append(edge.target_id)
        incoming_count[edge.target_id] += 1
    ready = deque(node_id for node_id, count in incoming_count.items() if count == 0)
    visited = 0
    while ready:
        visited += 1
        for child in outgoing[ready.popleft()]:
            incoming_count[child] -= 1
            if incoming_count[child] == 0:
                ready.append(child)
    if visited != len(outgoing):
        raise ContractError(f"case {case.case_id!r} edges: attribution graph contains a cycle")


def _require_int64(value: int, field: str) -> None:
    if not -(2**63) <= value < 2**63:
        raise ContractError(f"{field}: expected a signed 64-bit integer")


def _answer_text(text: str) -> str:
    return text.strip().casefold()


def _validate_case(
    case: Case, dictionary_key: str, feature_keys: dict, aliases: dict, profile: Profile,
) -> None:
    prefix = f"case {case.case_id!r}"
    if not PUBLIC_ID.fullmatch(case.case_id):
        raise ContractError(f"{prefix} case_id: expected 1–128 ASCII letters, digits, underscores or hyphens")
    old_answer = _answer_text(case.old_fact.text)
    new_answer = _answer_text(case.new_fact.text)
    if not old_answer:
        raise ContractError(f"{prefix} old_fact.text: expected a nonempty answer")
    if not new_answer or old_answer == new_answer:
        raise ContractError(f"{prefix} new_fact.text: expected a nonempty answer distinct from the old fact")
    for field, actual, expected in (
        ("expected_answer", case.expected_answer, new_answer),
        ("actual_answer", case.actual_answer, new_answer if case.correct else old_answer),
    ):
        if _answer_text(actual) != expected:
            raise ContractError(f"{prefix} {field}: disagrees with the corresponding fact")
    for index, token in enumerate(case.input_token_ids):
        field = f"{prefix} input_token_ids[{index}]"
        _require_int64(token, field)
        if token < 0:
            raise ContractError(f"{field}: expected a nonnegative token ID")
    for role, fact in (("old_fact", case.old_fact), ("new_fact", case.new_fact)):
        _require_int64(fact.answer_token_id, f"{prefix} {role}.answer_token_id")
    # Producer validation already bounds positions and span endpoints by len(input_token_ids).
    turns = sorted(case.turns, key=lambda turn: turn.span.start)
    for left, right in zip(turns, turns[1:]):
        if left.span.end > right.span.start:
            raise ContractError(f"{prefix} turns: overlapping spans for {left.turn_id!r} and {right.turn_id!r}")
    for index, node in enumerate(case.nodes):
        field = f"{prefix} nodes[{index}]"
        for attr in ("layer", "feature_index", "token_id"):
            value = getattr(node, attr)
            if value is not None:
                _require_int64(value, f"{field}.{attr}")
        if not node.node_id:
            raise ContractError(f"{field}.node_id: expected a nonempty identifier")
        if node.kind == "feature":
            if node.feature_id is None or not PUBLIC_ID.fullmatch(node.feature_id):
                raise ContractError(f"{field}.feature_id: invalid public feature ID")
            if node.layer is None or node.feature_index is None:
                raise ContractError(f"{field}.layer/feature_index: missing feature tuple")
            feature_key = stable_key("feature", dictionary_key, node.layer, node.feature_index)
            if (feature_keys.setdefault(node.feature_id, feature_key) != feature_key
                    or aliases.setdefault(feature_key, node.feature_id) != node.feature_id):
                raise ContractError(f"{field}.feature_id: inconsistent alias {node.feature_id!r}")
        elif node.feature_id is not None or node.feature_index is not None:
            raise ContractError(f"{field}.feature_id/feature_index: only feature nodes can carry a feature tuple")
        if node.kind == "embedding":
            if node.position is None or node.token_id != case.input_token_ids[node.position]:
                raise ContractError(f"{field}.position/token_id: embedding must match the input token")
        if node.kind == "logit" and node.token_id is None:
            raise ContractError(f"{field}.token_id: logit must identify a token")
        if (
            profile == "measured"
            and node.node_id == case.logit_node_id
            and node.position is not None
            and node.position != len(case.input_token_ids) - 1
        ):
            raise ContractError(f"{field}.prediction_position: expected the final input token")
    if any(not turn.turn_id for turn in case.turns):
        raise ContractError(f"{prefix} turns.turn_id: expected a nonempty identifier")
    seen = set()
    for item in case.evidence:
        if not item.evidence_id or item.evidence_id in seen:
            raise ContractError(f"{prefix} evidence.evidence_id: empty or duplicate {item.evidence_id!r}")
        seen.add(item.evidence_id)
        if item.method != METHOD:
            raise ContractError(f"{prefix} evidence.method: unsupported method {item.method!r}")
        _safe_name(item.log_ref, f"{prefix} evidence.log_ref")
    _validate_edges(case)


def _require_match(actual, expected, field: str) -> None:
    # In Python, True == 1 and a list of booleans can equal a list of integers.
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ContractError(f"{field}: disagrees with the dataset")


def _list_field(log: dict, name: str, prefix: str) -> list[dict]:
    value = log.get(name)
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ContractError(f"{prefix} {name}: expected a list of log records")
    return value


def _finite_logit(trial: dict, key: str, prefix: str) -> float:
    value = trial.get(key)
    if type(value) in (float, int):
        try:
            number = float(value)
            if isfinite(number):
                return number
        except OverflowError:
            pass
    raise ContractError(f"{prefix}.{key}: expected a finite binary64 logit")


def _check_prediction_context(record: dict, case: Case, dataset_sha256: str, prefix: str) -> None:
    for field, expected in (
        ("dataset_sha256", dataset_sha256),
        ("input_token_ids", case.input_token_ids),
        ("prediction_position", len(case.input_token_ids) - 1),
        ("old_token_id", case.old_fact.answer_token_id),
        ("new_token_id", case.new_fact.answer_token_id),
    ):
        _require_match(record.get(field), expected, f"{prefix}.{field}")


def _find_trial(
    trials: list[dict], case: Case, name: str, dataset_sha256: str | None, *, required: bool = True,
) -> tuple[float, float] | None:
    prefix = f"case {case.case_id!r} measurements {name!r} trial"
    matches = [
        trial for trial in trials
        if trial.get("case_id") == case.case_id or (
            type(trial.get("candidate")) is int and f"update-{trial['candidate']}" == case.case_id
        )
    ]
    if not matches and not required:
        return None
    if len(matches) != 1:
        raise ContractError(f"{prefix}.trials: expected exactly one baseline trial")
    trial = matches[0]
    if "case_id" in trial:
        _require_match(trial["case_id"], case.case_id, f"{prefix}.case_id")
    if "candidate" in trial:
        candidate = trial["candidate"]
        if (type(candidate) is not int or candidate < 0
                or (re.fullmatch(r"update-[0-9]+", case.case_id)
                    and f"update-{candidate}" != case.case_id)):
            raise ContractError(f"{prefix}.candidate: disagrees with the case ID")
    fact = case.new_fact if case.correct else case.old_fact
    _require_match(trial.get("predicted_id"), fact.answer_token_id, f"{prefix}.predicted_id")
    if "outcome" in trial:
        _require_match(trial["outcome"], "correct" if case.correct else "stale", f"{prefix}.outcome")
    for field, expected in (
        ("decoded", case.actual_answer), ("old", case.old_fact.text), ("new", case.new_fact.text)
    ):
        value = trial.get(field)
        if not isinstance(value, str) or value.strip() != expected.strip():
            raise ContractError(f"{prefix}.{field}: disagrees with the dataset")
    if dataset_sha256 is not None:
        _check_prediction_context(trial, case, dataset_sha256, prefix)
    old_logit = _finite_logit(trial, "logit_old", prefix)
    new_logit = _finite_logit(trial, "logit_new", prefix)
    selected, other = (new_logit, old_logit) if case.correct else (old_logit, new_logit)
    if selected < other:
        raise ContractError(f"{prefix}.logits: predicted token has the lower candidate logit")
    return old_logit, new_logit


def _check_knockout_context(
    case: Case, item: Knockout, context: dict, baseline: tuple[float, float], dataset_sha256: str,
) -> None:
    prefix = f"case {case.case_id!r} evidence {item.evidence_id!r}"
    target = next(node for node in case.nodes if node.node_id == case.logit_node_id)
    prediction_position = len(case.input_token_ids) - 1
    if target.position != prediction_position:
        raise ContractError(f"{prefix} prediction_position: expected the final input token")
    _require_match(context.get("turn_id"), item.turn_id, f"{prefix} context.turn_id")
    _check_prediction_context(context, case, dataset_sha256, f"{prefix} context")
    for candidate, original, measured in (
        ("old", baseline[0], item.before.old), ("new", baseline[1], item.before.new),
    ):
        if not isclose(original, measured, abs_tol=1e-9):
            raise ContractError(f"{prefix} before.{candidate}: disagrees with the baseline trial")


def _verify_measurements(
    dataset: Dataset, dataset_sha256: str, hashes: dict[str, str],
    files: dict[str, bytes], profile: Profile,
) -> dict[str, dict[str, EvidenceLocator]]:
    expected_by_log: dict[str, dict[tuple[str, str], Knockout]] = {}
    if profile == "measured":
        expected_by_log[MEASUREMENTS] = {}
    cases_by_id = {case.case_id: case for case in dataset.cases}
    locators: dict[str, dict[str, EvidenceLocator]] = {case.case_id: {} for case in dataset.cases}
    for case in dataset.cases:
        for item in case.evidence:
            if item.log_ref == FIXTURE_MARKER and profile == "fixture":
                continue
            prefix = f"case {case.case_id!r} evidence {item.evidence_id!r}"
            if item.log_ref == FIXTURE_MARKER or item.log_ref not in files:
                raise ContractError(f"{prefix} log_ref: expected a checksummed bundled log")
            expected_by_log.setdefault(item.log_ref, {})[case.case_id, item.evidence_id] = item

    legacy = profile == "measured" and (dataset_sha256, hashes.get(MEASUREMENTS)) == LEGACY_PILOT_HASHES
    baseline_trials = {}
    for name, expected in expected_by_log.items():
        if name not in files:
            raise ContractError(f"manifest: missing required {name!r}")
        log = _json_object(files[name], name)
        prefix = f"measurements {name!r}"
        _require_match(log.get("seed"), dataset.seed, f"{prefix}.seed")
        _require_match(log.get("model_revision"), dataset.model.revision, f"{prefix}.model_revision")
        canonical = name == MEASUREMENTS and profile == "measured"
        trials = _list_field(log, "trials", prefix) if canonical or "trials" in log else []
        if canonical:
            baseline_trials = {
                case.case_id: _find_trial(trials, case, name, None if legacy else dataset_sha256)
                for case in dataset.cases
            }
        contexts = {}
        if expected or "knockout_contexts" in log:
            required_cases = ", ".join(sorted({item.case_id for item in expected.values()}))
            context_prefix = f"case {required_cases} {prefix}" if required_cases else prefix
            for context in _list_field(log, "knockout_contexts", context_prefix):
                case_id, evidence_id = context.get("case_id"), context.get("evidence_id")
                if not isinstance(case_id, str) or not isinstance(evidence_id, str):
                    raise ContractError(f"{context_prefix} context: invalid case_id or evidence_id")
                identity = case_id, evidence_id
                if identity in contexts or identity not in expected:
                    raise ContractError(f"case {case_id!r} context: unexpected or duplicate {evidence_id!r}")
                contexts[identity] = context

        found = set()
        for index, record in enumerate(_list_field(log, "knockouts", prefix)):
            try:
                measured = Knockout.model_validate(record)
            except ValidationError as error:
                raise ContractError(f"case {record.get('case_id')!r} {prefix}.knockouts[{index}]: {error}") from error
            identity = measured.case_id, measured.evidence_id
            matching = expected.get(identity)
            location = f"case {measured.case_id!r} evidence {measured.evidence_id!r}"
            if matching is None or identity in found:
                raise ContractError(f"{location} log_ref: unexpected or duplicate knockout in {name!r}")
            measured_record = measured.model_dump()
            for field, value in matching.model_dump().items():
                if measured_record[field] != value:
                    raise ContractError(f"{location} {field}: disagrees with the checksummed log")
            context = contexts.get(identity)
            if context is None:
                raise ContractError(f"{location} context: missing knockout context")
            case = cases_by_id[measured.case_id]
            trial = baseline_trials.get(measured.case_id)
            if trial is None:
                trial = _find_trial(trials, case, name, dataset_sha256)
            _check_knockout_context(case, matching, context, trial, dataset_sha256)
            locators[measured.case_id][measured.evidence_id] = EvidenceLocator(name, hashes[name], index)
            found.add(identity)
        if missing := expected.keys() - found:
            raise ContractError(f"{prefix}.knockouts: missing case/evidence pairs {sorted(missing)!r}")
        if profile == "measured" and not canonical:
            for case in dataset.cases:
                trial = _find_trial(trials, case, name, dataset_sha256, required=False)
                if trial is None:
                    continue
                for field, value, original in zip(
                    ("logit_old", "logit_new"), trial, baseline_trials[case.case_id], strict=True,
                ):
                    if value != original:
                        raise ContractError(
                            f"case {case.case_id!r} {prefix} trial.{field}: disagrees with the canonical baseline"
                        )
    return locators


def validate_bundle(
    dataset_path: Path, manifest_path: Path, *, profile: Profile = "measured",
) -> ValidatedBundle:
    """Load one SHA256SUMS bundle and validate producer rows and cross-record semantics."""
    dataset_path, manifest_path = Path(dataset_path), Path(manifest_path)
    manifest_bytes, hashes, files = _read_bundle(dataset_path, manifest_path)
    dataset_sha256 = hashes[dataset_path.name]
    dataset = _validate_dataset(_json_object(files[dataset_path.name], dataset_path.name))
    variant = _validate_metadata(dataset, profile)
    model_key = stable_key("model", dataset.model.name, dataset.model.revision)
    tokenizer_key = stable_key("tokenizer", dataset.tokenizer.name, dataset.tokenizer.revision)
    dictionary_key = stable_key("dictionary", model_key, dataset.transcoder.name, dataset.transcoder.revision, variant)
    feature_keys: dict[str, str] = {}
    aliases: dict[str, str] = {}
    for case in dataset.cases:
        _validate_case(case, dictionary_key, feature_keys, aliases, profile)
    locators = _verify_measurements(dataset, dataset_sha256, hashes, files, profile)

    cases = {}
    namespace = stable_key("dataset-namespace", dataset.source, dataset.dataset_id)
    for case in dataset.cases:
        case_key = stable_key("case", namespace, case.case_id)
        trace_key = stable_key("trace", dataset_sha256, case.case_id)
        cases[case.case_id] = CaseKeys(
            case_key=case_key,
            trace_key=trace_key,
            node_keys=MappingProxyType({
                node.node_id: stable_key("node", trace_key, node.node_id) for node in case.nodes
            }),
            turn_keys=MappingProxyType({
                turn.turn_id: stable_key("turn", case_key, turn.turn_id) for turn in case.turns
            }),
            evidence_keys=MappingProxyType({
                item.evidence_id: stable_key("evidence", case_key, trace_key, item.evidence_id)
                for item in case.evidence
            }),
            evidence_locators=MappingProxyType(locators[case.case_id]),
        )
    return ValidatedBundle(
        dataset=dataset,
        dataset_sha256=dataset_sha256,
        file_hashes=MappingProxyType(hashes),
        files=MappingProxyType(files),
        manifest_bytes=manifest_bytes,
        cases=MappingProxyType(cases),
        feature_keys=MappingProxyType(feature_keys),
        model_key=model_key,
        tokenizer_key=tokenizer_key,
        dictionary_key=dictionary_key,
        dictionary_variant=variant,
    )
