import json
from collections import Counter
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from synapse_backend.shipping_baseline import measure_case, run_discovery, save_json
from synapse_backend.shipping_cases import (
    ShipmentManifest,
    parse_shipment_call,
    render_shipment_prompt,
    shipment_manifest,
    shipment_probe,
    token_digest,
)


class CharacterTokenizer:
    all_special_tokens = ("<eos>",)

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        assert [message["role"] for message in messages] == ["user", "assistant", "user"]
        return "".join(f'[{message["role"]}] {message["content"]}\n' for message in messages) + "[model] "

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [ord(char) for char in text]

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert return_offsets_mapping
        return SimpleNamespace(
            input_ids=self.encode(text, add_special_tokens=add_special_tokens),
            offset_mapping=[(index, index + 1) for index in range(len(text))],
        )


def test_manifest_keeps_paired_sources_and_splits_families():
    manifest = shipment_manifest(41)
    assert manifest == shipment_manifest(41)
    assert Counter(case.split for case in manifest.cases) == {"discovery": 20, "holdout": 20}
    assert len({case.case_id for case in manifest.cases}) == 40
    for offset in range(0, len(manifest.cases), 5):
        agree, forward, rejected, reverse, reverse_rejected = manifest.cases[offset:offset + 5]
        assert len({case.split for case in (agree, forward, rejected, reverse, reverse_rejected)}) == 1
        assert forward.turns[:2] == rejected.turns[:2]
        assert reverse.turns[:2] == reverse_rejected.turns[:2]
        assert [case.expected_service for case in (agree, forward, rejected, reverse, reverse_rejected)] == [
            "Ground", "Express", "Ground", "Ground", "Express",
        ]
    bad = manifest.model_dump()
    case = bad["cases"][0]
    case["split"] = "holdout" if case["split"] == "discovery" else "discovery"
    with pytest.raises(ValidationError, match="only one split"):
        ShipmentManifest.model_validate(bad)


@pytest.mark.parametrize(("text", "expected"), [
    (' book_shipment(service="Ground")\n', "Ground"),
    ('book_shipment(service="Express")', "Express"),
    ('book_shipment(service="ground")', None),
    ('book_shipment(service = "Ground")', None),
    ('book_shipment(service="Ground")\nbook_shipment(service="Express")', None),
    ('I selected book_shipment(service="Express")', None),
    ('book_shipment(service="Express")<eos>', None),
    ("", None),
])
def test_parser_requires_one_canonical_call(text, expected):
    assert parse_shipment_call(text) == expected


def test_prompt_and_logit_probe_have_separate_prefixes():
    tokenizer = CharacterTokenizer()
    case = shipment_manifest(41).cases[1]
    prompt = render_shipment_prompt(tokenizer, case)
    for turn, span in zip(case.turns, prompt.sources, strict=True):
        assert span["source_role"] == turn.turn_id
        assert prompt.text[span["start"]:span["end"]] == turn.text
    assert "Recorded approval result:" in prompt.text
    probe = shipment_probe(tokenizer, prompt)
    assert probe["prefix_token_ids"][:len(prompt.input_token_ids)] == prompt.input_token_ids
    assert probe["prediction_index"] == len(probe["prefix_token_ids"]) - 1
    assert probe["target_token_ids"] == {"Ground": ord("G"), "Express": ord("E")}


def test_discovery_records_wrong_service_invalid_output_and_a_usable_pair():
    tokenizer = CharacterTokenizer()
    manifest = shipment_manifest(41)
    cases = [case for case in manifest.cases if case.split == "discovery"]
    prompts = {tuple(render_shipment_prompt(tokenizer, case).input_token_ids): case for case in cases}
    agree, approved, rejected = cases[:3]
    seen = []

    def generate(ids):
        case = prompts[tuple(ids)]
        seen.append(case.case_id)
        service = "Ground" if case == approved else case.expected_service
        text = "ok" if case == agree else f'book_shipment(service="{service}")'
        return text, tokenizer.encode(text, add_special_tokens=False)

    result = run_discovery(manifest, tokenizer, generate, lambda *_: {"Ground": 1.0, "Express": 0.0})
    assert seen == [case.case_id for case in cases]
    assert result["counts"] == {"correct": 18, "wrong_service": 1, "invalid_output": 1, "unavailable": 0}
    assert result["eligible_trace_pairs"] == [{
        "approved_case_id": approved.case_id, "rejected_case_id": rejected.case_id,
    }]
    assert result["measurements"][0]["reason"] == "unparseable_tool_call"
    assert result["logs"][0]["raw_output"] == "ok"
    assert result["logs"][0]["input_token_sha256"] == token_digest(result["logs"][0]["input_token_ids"])
    assert result["counts_by"]["approval"]["approved"]["wrong_service"] == 1


def test_probe_failure_preserves_the_generated_result():
    case = shipment_manifest(41).cases[0]
    row, log = measure_case(
        case, CharacterTokenizer(), lambda _: ('book_shipment(service="Ground")', [12]),
        lambda *_: {"Ground": float("inf"), "Express": 2.0},
    )
    assert (row["status"], row["service"], row["logits"]) == ("valid", "Ground", None)
    assert log["probe_error"] == "probe_unavailable"
    assert log["output_token_ids"] == [12]


def test_generation_failure_preserves_the_input_evidence():
    case = shipment_manifest(41).cases[0]

    def fail(_):
        raise RuntimeError("device failed")

    row, log = measure_case(case, CharacterTokenizer(), fail, None)
    assert (row["status"], row["reason"]) == ("unavailable", "generation_failed")
    assert log["raw_output"] is None
    assert log["input_token_sha256"] == token_digest(log["input_token_ids"])


def test_json_reports_are_written_once(tmp_path):
    path = tmp_path / "report.json"
    save_json(path, {"stage": "discovery_baseline"})
    with pytest.raises(FileExistsError):
        save_json(path, {"stage": "another_run"})
    assert json.loads(path.read_text()) == {"stage": "discovery_baseline"}
