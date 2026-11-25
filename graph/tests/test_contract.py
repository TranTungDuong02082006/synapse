import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest
from synapse_backend.contracts import CaseDetail, Dataset

from graph import contract


BACKEND = Path(os.environ.get(
    "SYNAPSE_BACKEND_HANDOFF", Path(__file__).resolve().parents[2] / "backend"
))
EXAMPLE = BACKEND / "contracts" / "dataset-v1.example.json"
PILOT = BACKEND / "artifacts" / "pilot"
FIXTURE_MANIFEST = Path(__file__).parent / "fixtures" / "SHA256SUMS"


@pytest.fixture
def fixture_files(tmp_path):
    dataset = tmp_path / "dataset-v1.json"
    manifest = tmp_path / "SHA256SUMS"
    shutil.copyfile(EXAMPLE, dataset)
    shutil.copyfile(FIXTURE_MANIFEST, manifest)
    return dataset, manifest


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_bundle(directory, dataset, logs=None):
    source = directory / "dataset-v1.json"
    manifest = directory / "SHA256SUMS"
    contents = {"dataset-v1.json": dataset, **(logs or {})}
    for name, data in contents.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    manifest.write_text("".join(
        f"{sha256((directory / name).read_bytes())}  {name}\n" for name in contents
    ), encoding="ascii")
    return source, manifest


def example():
    return json.loads(EXAMPLE.read_bytes())


def test_fixture_preserves_public_ids_and_scopes_local_nodes(fixture_files):
    source, manifest = fixture_files
    bundle = contract.validate_bundle(source, manifest, profile="fixture")
    again = contract.validate_bundle(source, manifest, profile="fixture")
    first = bundle.cases["update-0"]
    second = bundle.cases["update-1"]

    assert [case.case_id for case in bundle.dataset.cases] == ["update-0", "update-1"]
    assert first.trace_key != second.trace_key
    assert first.node_keys["embedding"] != second.node_keys["embedding"]
    assert first.turn_keys["t0"] != second.turn_keys["t0"]
    assert first == again.cases["update-0"]
    assert set(bundle.feature_keys) == {"feature-fixture-1-0"}
    assert bundle.feature_keys == again.feature_keys
    assert bundle.dataset_sha256 == sha256(EXAMPLE.read_bytes())
    assert bundle.manifest_bytes == manifest.read_bytes()
    source.write_bytes(b"changed after validation")
    assert bundle.files["dataset-v1.json"] == EXAMPLE.read_bytes()
    with pytest.raises(TypeError):
        bundle.files["dataset-v1.json"] = b"changed after validation"


def test_pinned_schema_and_http_fixture_remain_compatible(fixture_files):
    bundle = contract.validate_bundle(*fixture_files, profile="fixture")
    assert Dataset.model_json_schema() == json.loads(
        (BACKEND / "contracts" / "dataset-v1.schema.json").read_bytes()
    )
    http = json.loads((BACKEND / "contracts" / "http-v1.example.json").read_bytes())
    assert bundle.dataset.dataset_id == http["dataset_id"]
    for case in bundle.dataset.cases:
        detail = CaseDetail.model_validate(http["details"][case.case_id])
        assert detail.case_id == case.case_id
        assert detail.evidence == case.evidence
    assert bundle.dataset.cases[0].evidence[0].log_ref == "fixture-only"
    assert not bundle.cases["update-0"].evidence_locators
    assert not bundle.cases["update-1"].evidence_keys


def test_default_profile_rejects_checksum_valid_fixture(fixture_files):
    with pytest.raises(contract.ContractError, match="source.*synthetic_fixture"):
        contract.validate_bundle(*fixture_files)


@pytest.mark.parametrize("value", ["update 0", "update/0", "u" * 129])
@pytest.mark.parametrize("field", ["case_id", "feature_id"])
def test_public_id_matches_full_backend_route_grammar(tmp_path, value, field):
    data = example()
    case = data["cases"][1]
    if field == "case_id":
        case["case_id"] = value
    else:
        case["nodes"][1]["feature_id"] = value
    with pytest.raises(contract.ContractError, match=field):
        contract.validate_bundle(*write_bundle(tmp_path, data), profile="fixture")


@pytest.mark.parametrize(("mutate", "field", "case_id"), [
    (lambda d: d.update(schema_version=2), "schema_version", None),
    (lambda d: d.update(schema_version=True), "schema_version", None),
    (lambda d: d["cases"][1]["nodes"][1].update(feature_index=None), "feature_index", "update-1"),
    (lambda d: d["cases"][1]["nodes"][1].update(layer=-1), "layer", "update-1"),
    (lambda d: d["cases"][1]["nodes"][1].update(feature_index=2), "feature_id", "update-1"),
    (lambda d: d["cases"][1]["nodes"][1].update(feature_id="different-id"), "feature_id", "update-1"),
    (lambda d: d["cases"][0]["turns"][1]["span"].update(start=0), "turns", "update-0"),
    (lambda d: d["cases"][0]["edges"][0].update(target_id="unknown"), "edges", "update-0"),
    (lambda d: d["cases"][0]["edges"].append(d["cases"][0]["edges"][0]), "edges", "update-0"),
    (lambda d: d["cases"][0]["edges"].append(
        {"source_id": "logit", "target_id": "embedding", "weight": 0.0}), "edges", "update-0"),
    (lambda d: d["cases"][0]["edges"][0].update(weight=float("nan")), "weight", "update-0"),
    (lambda d: d["cases"][0]["edges"][0].update(weight=float("inf")), "weight", "update-0"),
    (lambda d: d["cases"][0]["nodes"][-1].update(token_id=12), "logit_node_id", "update-0"),
    (lambda d: d["cases"][0]["nodes"][0].update(token_id=12), "token_id", "update-0"),
    (lambda d: d["cases"][0]["evidence"].append(d["cases"][0]["evidence"][0]), "evidence_id", "update-0"),
])
def test_rejects_invalid_dataset_with_location(tmp_path, mutate, field, case_id):
    data = example()
    mutate(data)
    with pytest.raises(contract.ContractError, match=field) as diagnostic:
        contract.validate_bundle(*write_bundle(tmp_path, data), profile="fixture")
    if case_id:
        assert case_id in str(diagnostic.value)


def test_token_gaps_and_embedding_outside_turn_are_legal(tmp_path):
    data = example()
    case = data["cases"][0]
    case["input_token_ids"].insert(2, 99)
    case["turns"][2]["span"] = {"start": 3, "end": 4}
    case["nodes"].append({"kind": "embedding", "node_id": "gap", "position": 2, "token_id": 99})
    bundle = contract.validate_bundle(*write_bundle(tmp_path, data), profile="fixture")
    assert bundle.dataset.cases[0].nodes[-1].position == 2


@pytest.mark.parametrize("log_ref", [
    "/tmp/log.json", "../log.json", "logs/../log.json", "file:///tmp/log.json",
    "https://example.org/log.json", "logs\\log.json", "logs/%2E%2E/log.json",
    "logs//log.json", "logs/log.json?query=1", "logs/log.json#record"
])
def test_rejects_unsafe_evidence_locator(tmp_path, log_ref):
    data = example()
    data["cases"][0]["evidence"][0]["log_ref"] = log_ref
    with pytest.raises(contract.ContractError, match="update-0.*log_ref"):
        contract.validate_bundle(*write_bundle(tmp_path, data), profile="fixture")


def test_rejects_symlinked_artifact(tmp_path):
    dataset, manifest = write_bundle(tmp_path / "bundle", example(), {"measurements.json": {}})
    log = dataset.with_name("measurements.json")
    outside = tmp_path / "outside.json"
    log.rename(outside)
    log.symlink_to(outside)
    with pytest.raises(contract.ContractError, match="measurements.json"):
        contract.validate_bundle(dataset, manifest, profile="fixture")


def test_rejects_mismatched_log_checksum(tmp_path):
    dataset, manifest = write_bundle(tmp_path, example(), {"measurements.json": {}})
    dataset.with_name("measurements.json").write_text("[]")
    with pytest.raises(contract.ContractError, match="checksum.*measurements.json"):
        contract.validate_bundle(dataset, manifest, profile="fixture")


def test_accepts_pinned_measured_pilot():
    bundle = contract.validate_bundle(PILOT / "dataset-v1.json", PILOT / "SHA256SUMS")
    (case,) = bundle.dataset.cases
    assert case.correct is True
    assert len(case.nodes) == 420
    assert len(case.edges) == 24_304
    assert sum(edge.weight < 0 for edge in case.edges) == 9_786
    assert len(bundle.feature_keys) == 213
    assert bundle.dictionary_variant == "transcoder_all/width_16k_l0_small"
    assert set(bundle.files) == {"dataset-v1.json", "measurements.json"}
    assert not case.evidence
    assert not bundle.cases[case.case_id].evidence_locators


def measured_example():
    data = example()
    pilot = json.loads((PILOT / "dataset-v1.json").read_bytes())
    for key in ("source", "seed", "model", "tokenizer", "transcoder", "tracing"):
        data[key] = pilot[key]
    stale = data["cases"][0]
    evidence = stale["evidence"][0]
    evidence.update(
        log_ref="measurements.json",
        before={"old": 4.0, "new": 1.0},
        after={"old": 3.0, "new": 2.0},
        delta=2.0,
    )
    logs = {"measurements.json": {
        "seed": data["seed"],
        "model_revision": data["model"]["revision"],
        "trials": [
            {"candidate": 0, "predicted_id": 11, "decoded": " red", "old": "red", "new": "blue",
             "logit_old": 4.0, "logit_new": 1.0},
            {"candidate": 1, "predicted_id": 12, "decoded": " blue", "old": "red", "new": "blue",
             "logit_old": 1.0, "logit_new": 4.0},
        ],
        "knockouts": [dict(evidence)],
        "knockout_contexts": [{
            "case_id": "update-0",
            "evidence_id": evidence["evidence_id"],
            "turn_id": "t0",
            "dataset_sha256": sha256(json.dumps(data).encode()),
            "input_token_ids": [11, 12, 13],
            "prediction_position": 2,
            "old_token_id": 11,
            "new_token_id": 12,
        }],
    }}
    return data, logs


def test_reconciles_knockout_with_explicit_measured_context(tmp_path):
    data, logs = measured_example()
    bundle = contract.validate_bundle(*write_bundle(tmp_path, data, logs))
    evidence = bundle.dataset.cases[0].evidence[0]
    locator = bundle.cases["update-0"].evidence_locators[evidence.evidence_id]
    assert evidence.delta == 2
    assert evidence.conclusion == "inconclusive"
    assert locator.filename == "measurements.json"
    assert locator.sha256 == sha256((tmp_path / locator.filename).read_bytes())
    assert locator.record_index == 0


@pytest.mark.parametrize(("mutate", "field"), [
    (lambda logs: logs.pop("knockout_contexts"), "context"),
    (lambda logs: logs["knockout_contexts"][0].update(dataset_sha256="f" * 64), "dataset_sha256"),
    (lambda logs: logs["knockout_contexts"][0].update(turn_id="t1"), "turn_id"),
    (lambda logs: logs["knockout_contexts"][0].update(input_token_ids=[11, 99, 13]), "input_token_ids"),
    (lambda logs: logs["knockout_contexts"][0].update(prediction_position=1), "prediction_position"),
    (lambda logs: logs["knockout_contexts"][0].update(prediction_position=True), "prediction_position"),
    (lambda logs: logs["knockout_contexts"][0].update(old_token_id=[11]), "old_token_id"),
    (lambda logs: logs["knockout_contexts"][0].update(new_token_id=11), "new_token_id"),
    (lambda logs: logs["knockouts"][0].update(method="other"), "method"),
    (lambda logs: logs["trials"][0].update(decoded="garbage"), "decoded"),
    (lambda logs: logs["trials"][0].update(predicted_id=12), "predicted_id"),
    (lambda logs: logs["trials"][0].update(logit_new=2.0), "before"),
])
def test_rejects_measured_knockout_log_with_wrong_provenance(tmp_path, mutate, field):
    data, logs = measured_example()
    mutate(logs["measurements.json"])
    with pytest.raises(contract.ContractError, match=f"update-0.*{field}"):
        contract.validate_bundle(*write_bundle(tmp_path, data, logs))


def test_rejects_knockout_delta_outside_producer_tolerance(tmp_path):
    data, logs = measured_example()
    data["cases"][0]["evidence"][0]["delta"] = 2.0 + 3e-9
    logs["measurements.json"]["knockouts"][0]["delta"] = 2.0 + 3e-9
    logs["measurements.json"]["knockout_contexts"][0]["dataset_sha256"] = sha256(json.dumps(data).encode())
    with pytest.raises(contract.ContractError, match="update-0.*delta"):
        contract.validate_bundle(*write_bundle(tmp_path, data, logs))


def test_duplicate_case_id_diagnostic_names_the_case(tmp_path):
    data = example()
    data["cases"].append(data["cases"][1])
    with pytest.raises(contract.ContractError, match="update-1.*case_id"):
        contract.validate_bundle(*write_bundle(tmp_path, data), profile="fixture")


def test_separate_knockout_log_cannot_replace_measured_baseline(tmp_path):
    data, logs = measured_example()
    evidence = data["cases"][0]["evidence"][0]
    evidence["log_ref"] = "logs/knockouts.json"
    baseline = logs["measurements.json"]
    intervention = {
        "seed": baseline["seed"],
        "model_revision": baseline["model_revision"],
        "trials": baseline["trials"],
        "knockouts": [dict(evidence)],
        "knockout_contexts": baseline.pop("knockout_contexts"),
    }
    intervention["knockout_contexts"][0]["dataset_sha256"] = sha256(json.dumps(data).encode())
    baseline["trials"] = [dict(trial) for trial in intervention["trials"]]
    baseline["trials"][0]["logit_old"] = 5.0
    baseline["knockouts"] = []
    logs[evidence["log_ref"]] = intervention
    with pytest.raises(contract.ContractError, match="update-0.*before"):
        contract.validate_bundle(*write_bundle(tmp_path, data, logs))


def test_rejects_consistent_prediction_context_for_earlier_token(tmp_path):
    data, logs = measured_example()
    data["cases"][0]["nodes"][-1]["position"] = 1
    context = logs["measurements.json"]["knockout_contexts"][0]
    context["prediction_position"] = 1
    context["dataset_sha256"] = sha256(json.dumps(data).encode())
    with pytest.raises(contract.ContractError, match="update-0.*prediction_position"):
        contract.validate_bundle(*write_bundle(tmp_path, data, logs))


@pytest.mark.parametrize(
    "logit_new", [5.0, float("inf"), float("nan"), 10**400, None],
    ids=["larger than selected", "infinity", "nan", "overflow", "missing"],
)
def test_rejects_baseline_logits_disagreeing_with_the_reported_argmax(tmp_path, logit_new):
    data, logs = measured_example()
    baseline = logs["measurements.json"]
    data["cases"][0]["evidence"] = []
    baseline["knockouts"] = []
    del baseline["knockout_contexts"]
    if logit_new is None:
        del baseline["trials"][0]["logit_new"]
    else:
        baseline["trials"][0]["logit_new"] = logit_new
    with pytest.raises(contract.ContractError, match="update-0.*logit"):
        contract.validate_bundle(*write_bundle(tmp_path, data, logs))


def test_accepts_equal_candidate_logits_for_measured_argmax(tmp_path):
    data, logs = measured_example()
    evidence = data["cases"][0]["evidence"][0]
    evidence.update(before={"old": 4.0, "new": 4.0}, delta=-1.0)
    baseline = logs["measurements.json"]
    baseline["trials"][0]["logit_new"] = 4.0
    baseline["knockouts"][0] = dict(evidence)
    baseline["knockout_contexts"][0]["dataset_sha256"] = sha256(json.dumps(data).encode())
    assert contract.validate_bundle(*write_bundle(tmp_path, data, logs))


@pytest.mark.parametrize("candidate", [102, True])
def test_rejects_explicit_case_id_with_a_conflicting_baseline_candidate(tmp_path, candidate):
    data, logs = measured_example()
    logs["measurements.json"]["trials"][0].update(case_id="update-0", candidate=candidate)
    with pytest.raises(contract.ContractError, match="update-0.*candidate"):
        contract.validate_bundle(*write_bundle(tmp_path, data, logs))


def test_rejects_lone_unicode_surrogate_with_case_location(tmp_path):
    data = example()
    case = data["cases"][0]
    node = case["nodes"][0]
    source_id = node["node_id"]
    node["node_id"] = "\ud800"
    for edge in case["edges"]:
        if edge["source_id"] == source_id:
            edge["source_id"] = node["node_id"]
    with pytest.raises(contract.ContractError, match="update-0.*node_id.*Unicode"):
        contract.validate_bundle(*write_bundle(tmp_path, data), profile="fixture")


def test_measured_pilot_requires_a_supplied_target_position_to_be_final(tmp_path):
    data = json.loads((PILOT / "dataset-v1.json").read_bytes())
    case = data["cases"][0]
    target = next(node for node in case["nodes"] if node["node_id"] == case["logit_node_id"])
    logs = {"measurements.json": json.loads((PILOT / "measurements.json").read_bytes())}
    target["position"] = 0
    with pytest.raises(contract.ContractError, match="update-0.*prediction_position"):
        contract.validate_bundle(*write_bundle(tmp_path, data, logs))


def test_measured_pilot_allows_null_target_position_without_evidence(tmp_path):
    data = json.loads((PILOT / "dataset-v1.json").read_bytes())
    case = data["cases"][0]
    target = next(node for node in case["nodes"] if node["node_id"] == case["logit_node_id"])
    logs = {"measurements.json": json.loads((PILOT / "measurements.json").read_bytes())}
    target["position"] = None
    bundle = contract.validate_bundle(*write_bundle(tmp_path, data, logs))
    (checked_case,) = bundle.dataset.cases
    checked_target = next(node for node in checked_case.nodes if node.node_id == checked_case.logit_node_id)
    assert checked_target.position is None
