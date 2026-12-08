import hashlib
import io
import json
import tarfile

import pytest

from synapse_backend import ravel_data
from synapse_backend.ravel_runtime import influence_from_probes
from synapse_backend.ravel_runtime import tokenize_entity
from synapse_backend.ravel_validation import measure


def test_manifest_preserves_the_upstream_splits_and_seals_test(tmp_path, monkeypatch):
    archive = tmp_path / "ravel.tgz"
    names = {f"City {split} {i}": split for split in ("train", "val", "test") for i in range(8)}
    prompts = {attr: [f"{split} ask %s {attr}" for split in ("train", "val", "test")]
               for attr in ravel_data.ATTRIBUTES}
    data = {"entity_to_split": names,
            "entity_attributes": {name: {attr: name for attr in prompts} for name in names},
            "attribute_to_prompts": prompts,
            "prompt_to_split": {s: s.split()[0] for items in prompts.values() for s in items}}
    with tarfile.open(archive, "w:gz") as tar:
        for name, value in data.items():
            blob = json.dumps(value).encode()
            member = tarfile.TarInfo(f"data/ravel_city_{name}.json")
            member.size = len(blob)
            tar.addfile(member, io.BytesIO(blob))
    with pytest.raises(ValueError, match="checksum"):
        ravel_data.build_manifest(archive, "smoke")
    monkeypatch.setattr(ravel_data, "ARCHIVE_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    manifest = ravel_data.build_manifest(archive, "smoke")
    assert manifest == ravel_data.build_manifest(archive, "smoke")
    assert set(manifest["examples"]) == {"train", "val"}
    for split, targets in manifest["examples"].items():
        for pairs in targets.values():
            assert len(pairs) == 2
            assert len({pair[key] for pair in pairs for key in ("base_entity", "donor_entity")}) == 4
            for pair in pairs:
                assert names[pair["base_entity"]] == names[pair["donor_entity"]] == split
                for query in pair["queries"]:
                    start, end = query["entity_span"]
                    assert query["text"][start:end] == pair["base_entity"]
                    assert query["text"].startswith(split)
    monkeypatch.setitem(ravel_data.SAMPLE_SIZE, "validation", (2, 2))
    holdout = ravel_data.build_test_manifest(archive)
    assert set(holdout["examples"]) == {"test"}
    for pairs in holdout["examples"]["test"].values():
        for pair in pairs:
            assert names[pair["base_entity"]] == names[pair["donor_entity"]] == "test"
            assert all(query["text"].startswith("test") for query in pair["queries"])


def test_answer_requires_a_complete_label_and_entity_hook_uses_inserted_mention():
    assert ravel_data.matches_answer(' New Zealand"}', ["new zealand"])
    assert not ravel_data.matches_answer("New", ["new zealand"])
    assert not ravel_data.matches_answer("Asia-Pacific", ["asia"])
    assert not ravel_data.matches_answer("-120", ["-12"])
    assert ravel_data.matches_answer('-12"', ["-12"])
    assert ravel_data.aliases("Language", "French, Italian") == ["french", "italian"]

    prompt = ravel_data.render("New York. The city %s is in", "New York")

    def tokenize(text, **options):
        assert options == {"return_offsets_mapping": True, "add_special_tokens": True}
        offsets = [(0, 0), *((i, i + 1) for i in range(len(text)))]
        return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}

    tokens, position = tokenize_entity(tokenize, prompt)
    assert tokens[position] == prompt["entity_span"][1]
    assert tokenize_entity(tokenize, ravel_data.render("%s is in", "Paris"))[1] == 5


def test_validation_measures_each_removal_and_fails_if_prompt_changes():
    class Runtime:
        changed_prompt = False

        def activations(self, prompt):
            return prompt["text"]

        def run_batch(self, prompts, components=(), sources=None, *, self_swap=False):
            return [self.run(prompt, components, source) for prompt, source in
                    zip(prompts, sources if sources is not None else [None] * len(prompts), strict=True)]

        def run(self, prompt, components, source):
            layers = tuple(item["layer"] for item in components)
            base, patched = prompt["base_labels"][0], prompt["donor_labels"][0]
            active = source is not None and 8 in layers
            output = patched if active and (prompt["attribute"] == "Country" or 16 in layers) else base
            return {"output": output, "output_tokens": list(output.encode()),
                    "input_sha256": "different" if self.changed_prompt and active else "same",
                    "sites": [{"delta_norm": float(bool(active))} for _ in layers]}

    queries = [{"attribute": attr, "text": attr, "base_labels": [base], "donor_labels": [donor]}
               for attr, base, donor in (("Country", "United Kingdom", "South Africa"),
                                         ("Continent", "europe", "africa"))]
    for query in queries:
        for key in ("base_labels", "donor_labels"):
            query[key] = [ravel_data.normalize(value) for value in query[key]]
    pairs = [{"pair_id": "pair", "base_entity": "London", "donor_entity": "Cape Town", "queries": queries,
              "donor": {"text": "donor"}}]
    components = [{"layer": layer, "feature": 1} for layer in (8, 16, 24)]
    runtime = Runtime()
    report = measure(runtime, pairs, "Country", components)
    assert report["self_swap_verified"]
    scores = report["summary"]
    assert scores["full"]["full_repairs"] == scores["full"]["full_regressions"] == 1
    assert scores["drop-layer-16"]["usable_rollback"]
    assert not scores["drop-layer-8"]["usable_rollback"]
    assert set(scores) == {"base", "full", "drop-layer-8", "drop-layer-16", "drop-layer-24"}
    locked = measure(runtime, pairs, "Country", components, removals=[16])
    assert set(locked["summary"]) == {"base", "full", "drop-layer-16"}
    assert locked["summary"]["drop-layer-16"] == scores["drop-layer-16"]
    with pytest.raises(ValueError, match="does not belong"):
        measure(runtime, pairs, "Country", components, removals=[17])
    runtime.changed_prompt = True
    with pytest.raises(RuntimeError, match="prompt tokens"):
        measure(runtime, pairs, "Country", components)


def test_local_clamp_influence_uses_signed_centered_differences():
    scores = influence_from_probes([2.0, 1.0], [0.5, 1.0], [10, 8, 12, 9, 11],
                                   [[0, 0, 0, 0, 0], [4, 2, 6, 4, 4]])
    assert scores == {"changes": [2.0, 1.0], "margin": 10, "direct": [4.0, 1.0],
                      "relays": [(0, 1, -4.0)]}


def test_batched_swap_edits_only_the_locked_positions_and_only_once():
    from contextlib import ExitStack
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")
    from synapse_backend.ravel_runtime import GemmaRavelRuntime

    class Transcoder:
        def encode(self, inputs):
            return inputs

        def _get_decoder_vectors(self, feature):
            assert feature == 1
            return torch.tensor([2.0, 0.0])

    before, after = torch.nn.Identity(), torch.nn.Identity()
    runtime = object.__new__(GemmaRavelRuntime)
    runtime.torch = torch
    runtime.hook = SimpleNamespace(layers=[SimpleNamespace(pre_feedforward_layernorm=before,
                                                         post_feedforward_layernorm=after)], transcoders=[Transcoder()])
    original = torch.tensor([[[10., 4.], [10., 4.]], [[10., 4.], [10., 4.]]])
    with ExitStack() as stack:
        logs = runtime.add_batch_hooks(stack, 0, 1, torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([6., 3.]))
        edited = after(before(original))
        assert edited.tolist() == [[[14., 4.], [10., 4.]], [[10., 4.], [8., 4.]]]
        assert [row["delta_norm"] for row in logs] == [4.0, 2.0]
        assert torch.equal(after(before(original[:, :1])), original[:, :1])
    assert torch.equal(after(before(original)), original)


def test_probe_uses_fixed_additions_to_separate_direct_and_clamp_paths():
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")
    from synapse_backend.ravel_runtime import GemmaRavelRuntime

    sites = [SimpleNamespace(pre_feedforward_layernorm=torch.nn.Identity(),
                             post_feedforward_layernorm=torch.nn.Identity()) for _ in range(2)]

    class Model:
        device = "cpu"

        def __call__(self, *, input_ids, attention_mask, use_cache, logits_to_keep):
            assert attention_mask.tolist() == torch.ones_like(input_ids).tolist()
            assert use_cache is False and logits_to_keep == 1
            signal = input_ids.float().unsqueeze(-1)
            for layer in sites:
                signal = layer.post_feedforward_layernorm(layer.pre_feedforward_layernorm(signal))
            return SimpleNamespace(logits=torch.cat((signal, -signal), dim=-1))

    transcoder = SimpleNamespace(encode=lambda values: values, _get_decoder_vectors=lambda _: torch.ones(1))
    runtime = object.__new__(GemmaRavelRuntime)
    runtime.torch = torch
    runtime.model = Model()
    runtime.hook = SimpleNamespace(layers=sites, transcoders=[transcoder, transcoder])
    runtime.tokenizer = lambda _text, **_kwargs: {"input_ids": [7], "offset_mapping": [(0, 1)]}
    runtime.activations = lambda _donor: {0: torch.tensor([12.0]), 1: torch.tensor([18.0])}
    prompt = {"text": "X", "entity_span": [0, 1]}
    components = [{"layer": 0, "feature": 0}, {"layer": 1, "feature": 0}]
    trace = runtime.probe_rollback(prompt, prompt, components, [], 0, 1)
    assert trace["changes"] == [5.0, 6.0]
    assert trace["margin"] == 36.0
    assert trace["direct"] == pytest.approx([2.0, 2.0], abs=0.0001)
    assert trace["relays"][0][0:2] == (0, 1)
    assert trace["relays"][0][2] == pytest.approx(-1.0, abs=0.0001)
