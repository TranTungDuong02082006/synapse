import hashlib
import json
from types import SimpleNamespace

import pytest

from synapse_backend import ifeval_rollback as study
from synapse_backend import ifeval_rollback_data as data
from synapse_backend.ifeval_rollback_runtime import PhiRollbackRuntime, edit_residual
from synapse_backend.shipping_cases import token_digest


def test_manifest_groups_rephrasings_by_id_and_reports_unsupported_rules(tmp_path, monkeypatch):
    def keys(split):
        return (i for i in range(1000) if data.split_for_key(i) == split)

    fit, dev, reserved = keys("fit"), keys("development"), keys("reserved")
    fit_id, dev_id, reserved_id, unsupported_id = next(fit), next(dev), next(reserved), next(dev)
    rule = "punctuation:no_comma"

    def composition(key, name=rule):
        return {"key": key, "prompt": f"Public prompt {key}", "instruction_id_list_for_eval": [name],
                "instruction_id_list": [name], "kwargs": [{}]}

    def pair(key):
        return {"key": key, "prompt": f"Instructed {key}", "prompt_without_instruction": f"Plain {key}",
                "single_instruction_id": rule}

    files = {data.COMPOSITION: [composition(fit_id), composition(dev_id), composition(reserved_id),
                                composition(unsupported_id, "missing")],
             data.FORMAT_FIT: [pair(fit_id), pair(dev_id), pair(reserved_id), pair(fit_id)],
             data.LENGTH_FIT: [{"key": key, "model_output": f"Plain {key}", "is_valid": True}
                               for key in (fit_id, dev_id, reserved_id)]}
    digests = {}
    for name, rows in files.items():
        raw = "\n".join(map(json.dumps, rows)).encode()
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(raw)
        digests[name] = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(data, "DATA_FILES", digests)
    manifest = data.build_manifest(tmp_path, "feasibility")
    assert manifest == data.build_manifest(tmp_path, "feasibility")
    assert manifest["source_counts"] == {"fit": 1, "development": 2, "reserved": 1}
    assert manifest["excluded"] == {"missing": {"cases": 1, "reason": "no_matching_format_direction_in_fit_split"}}
    assert [pair["key"] for pair in manifest["length_fit"]] == [fit_id]
    assert [pair["key"] for pair in manifest["groups"][rule]["fit"]] == [fit_id]
    [case] = manifest["groups"][rule]["cases"]
    assert case["key"] == dev_id
    assert f"Answer using at most {case['max_sentences']} sentence" in case["prompt"]
    assert f"Public prompt {reserved_id}" not in json.dumps(manifest)
    (tmp_path / data.COMPOSITION).write_text("changed")
    with pytest.raises(ValueError, match="Checksum"):
        data.build_manifest(tmp_path, "feasibility")


def test_four_variants_share_the_same_prompt_and_detect_controls():
    edits = {"format": "format", "length": "length"}

    class Runtime:
        changed_hash = False
        changed_noop = False

        def encode(self, _prompt):
            return [4, 6, 2]

        def run(self, tokens, active, max_new_tokens, *, scale=1.0):
            assert tokens == [4, 6, 2] and max_new_tokens == 10
            answer = {(): "length", ("format", "length"): "format", ("length",): "length",
                      ("format",): "format length"}[tuple(active if scale else ())]
            output_tokens = list(answer.encode())
            if not scale and self.changed_noop:
                output_tokens.append(0)
            return {"input_sha256": "changed" if self.changed_hash and active else token_digest(tokens),
                    "output_tokens": output_tokens, "output": answer,
                    "sites": [{"max_delta_norm": scale} for _ in active]}

    class Checker:
        def __init__(self, axis):
            self.axis = axis

        def check_following(self, answer):
            return self.axis in answer.split()

    runtime = Runtime()
    case = {"key": 3, "prompt": "Frozen prompt"}
    checks = {axis: Checker(axis) for axis in study.AXES}
    result = study.measure_case(runtime, case, edits, checks, 10, verify_hooks=True)
    scores = study.compare_outcomes([result])
    assert set(result["runs"]) == {"base", "full", "drop_format", "drop_length"}
    assert result["hook_controls_verified"]
    assert scores["drop_length"]["usable_rollback"]
    assert scores["drop_length"]["repairs_kept"] == scores["drop_length"]["regressions_restored"] == 1
    assert not scores["drop_format"]["usable_rollback"]
    runtime.changed_hash = True
    with pytest.raises(ValueError, match="changed the locked input"):
        study.measure_case(runtime, case, edits, checks, 10, verify_hooks=True)
    runtime.changed_hash = False
    runtime.changed_noop = True
    with pytest.raises(RuntimeError, match="did not reproduce baseline"):
        study.measure_case(runtime, case, edits, checks, 10, verify_hooks=True)


def test_rollback_gate_counts_an_error_on_previously_stable_check():
    def flags(format_pass, length_pass):
        return {"checks": {"format": format_pass, "length": length_pass}}

    cases = [{"runs": {"base": flags(False, True), "full": flags(True, False),
                       "drop_format": flags(False, True), "drop_length": flags(True, True)}},
             {"runs": {"base": flags(True, True), "full": flags(True, True),
                       "drop_format": flags(True, True), "drop_length": flags(True, False)}}]
    result = study.compare_outcomes(cases)["drop_length"]
    assert result["regressions_restored"] == result["repairs_kept"] == result["new_regressions"] == 1
    assert not result["usable_rollback"]


def test_residual_algebra_and_tiny_native_phi3_generation():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    hidden = torch.tensor([[[1.0, 3.0], [2.0, 4.0]]])
    direction = torch.tensor([1.0, 0.0])
    projection = {"direction": direction, "target": 5.0, "operation": "residual_projection"}
    addition = {**projection, "operation": "residual_addition"}
    logs = []
    assert edit_residual(torch, (hidden, "cache"), projection, 1, logs)[0].tolist() == [[[5, 3], [5, 4]]]
    assert edit_residual(torch, hidden, addition, 1, logs).tolist() == [[[6, 3], [7, 4]]]
    assert torch.equal(edit_residual(torch, hidden, addition, 0, logs), hidden)
    assert logs[-1].item() == 0.0

    config = transformers.Phi3Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                     num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                                     original_max_position_embeddings=64, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    runtime = object.__new__(PhiRollbackRuntime)
    torch.manual_seed(42)
    runtime.torch, runtime.device = torch, "cpu"
    runtime.model = transformers.Phi3ForCausalLM(config).eval()
    runtime.layers = runtime.model.model.layers
    runtime.tokenizer = SimpleNamespace(decode=lambda tokens, **kwargs: str(tokens))
    prompts = {"plain": [1, 3, 4], "format": [1, 3, 4, 5], "length": [1, 3, 4, 6]}
    runtime.encode = prompts.__getitem__
    format_edit = runtime.fit_edit([{"plain": "plain", "instructed": "format"}], layer=1,
                                   operation="residual_projection")
    length_edit = runtime.fit_edit([{"plain": "plain", "instructed": "length"}], layer=0,
                                   operation="residual_addition", strength=2.0)
    edits = [format_edit, length_edit]
    base = runtime.run(prompts["plain"], [], 3)
    actual = runtime.run(prompts["plain"], edits, 3)
    zero = runtime.run(prompts["plain"], edits, 3, scale=0.0)
    assert actual["input_sha256"] == base["input_sha256"]
    assert len(actual["sites"]) == 2 and all(site["max_delta_norm"] > 0 for site in actual["sites"])
    assert zero["output_tokens"] == base["output_tokens"]
    assert runtime.run(prompts["plain"], [], 3) == base
