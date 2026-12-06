import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from synapse_backend.shipping_baseline import run_discovery, run_split, save_json
from synapse_backend.shipping_bundle import pack_bundle
from synapse_backend.shipping_cases import (
    REPAIR_INSTRUCTION, ShipmentManifest, conflict_pairs, render_shipment_prompt, shipment_manifest,
)
from synapse_backend.shipping_hook import GemmaFeatureHook, matched_features
from synapse_backend.shipping_pilot import compare_cohort, read_lock, smoke_feature
from synapse_backend.shipping_policy import build_pilot_lock, read_artifact, summarize_holdout
from synapse_backend.shipping_trace import configure_gemma_chat_attribution
from synapse_backend.verify_inference_bundle import verify_inference_bundle

from test_shipping_baseline import CharacterTokenizer


def test_manifest_rejects_non_twin_content():
    manifest = shipment_manifest(41).model_dump()
    rejected = next(case for case in manifest["cases"] if case["approval"] == "rejected")
    rejected["turns"][-1]["text"] += " Additional instruction."
    with pytest.raises(ValidationError, match="differs outside"):
        ShipmentManifest.model_validate(manifest)


def test_validates_rendered_twins_before_running_model():
    class VaryingTemplate(CharacterTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            extra = " rejected-mode" if "rejected" in messages[-1]["content"] else ""
            return super().apply_chat_template(messages, **kwargs) + extra

    with pytest.raises(ValueError, match="Rendered twins"):
        run_discovery(shipment_manifest(41), VaryingTemplate(), None, None)


def test_mounted_gemma_keeps_the_tracers_chat_mask():
    replacement = SimpleNamespace(cfg=SimpleNamespace(model_name="snapshot"), zero_positions=slice(0, 1))
    probe = {"prefix_token_ids": [2, 105, 2364, 107, 19]}
    selected = [(None, None, probe, None)]
    configure_gemma_chat_attribution(replacement, "google/gemma-3-4b-it", selected)
    assert replacement.cfg.model_name == "google/gemma-3-4b-it"
    assert replacement.zero_positions == slice(0, 4)
    probe["prefix_token_ids"] = [2, 105, 2364, 7, 19]
    with pytest.raises(ValueError, match="four chat prefix tokens"):
        configure_gemma_chat_attribution(replacement, "google/gemma-3-4b-it", selected)


@pytest.fixture
def artifacts(tmp_path):
    manifest = shipment_manifest(41)
    tokenizer = CharacterTokenizer()
    discovery = [case for case in manifest.cases if case.split == "discovery"]
    targets = [approved for _, approved, _ in conflict_pairs(discovery) if approved.confirmed_service == "Ground"][:2]
    stale_ids = {case.case_id for case in targets}
    prompts = {
        tuple(render_shipment_prompt(tokenizer, case, instruction=REPAIR_INSTRUCTION).input_token_ids): case
        for case in manifest.cases
    }
    original = {tuple(render_shipment_prompt(tokenizer, case).input_token_ids): case for case in manifest.cases}

    def generate(ids):
        case = original.get(tuple(ids))
        service = (case.confirmed_service if case.case_id in stale_ids else case.expected_service) if case else (
            prompts[tuple(ids)].expected_service
        )
        output = f'book_shipment(service="{service}")'
        return output, tokenizer.encode(output, add_special_tokens=False)

    def score(*_):
        return {"Ground": 2.0, "Express": 1.0}

    manifest_path, baseline_path, trace_path, lock_path = (
        tmp_path / name for name in ("manifest.json", "baseline.json", "trace.json", "lock.json")
    )
    save_json(manifest_path, manifest.model_dump())
    _, manifest_sha = read_artifact(manifest_path)
    config = {"device": "unit-test", "dtype": "float32", "seed": manifest.seed, "chat_template_sha256": "1" * 64,
              "decoding": {}, "runtime": {}}
    rev = {"name": "unit-test", "revision": "local"}
    baseline = run_discovery(manifest, tokenizer, generate, score)
    baseline.update(manifest_sha256=manifest_sha, model=rev, tokenizer=rev, run_config=config)
    save_json(baseline_path, baseline)
    _, baseline_sha = read_artifact(baseline_path)
    logs = {log["case_id"]: log for log in baseline["logs"]}
    traces = []
    protected = next(rejected for _, approved, rejected in conflict_pairs(discovery) if approved == targets[0])
    for case, feature_ids in (
        (targets[0], ("graph-feature", "single-feature")), (targets[1], ("graph-feature",)),
        (protected, ("single-feature",)),
    ):
        log = logs[case.case_id]
        probe, sources = log["probe"], log["sources"]
        pos = sources[-1]["end"] - 1
        nodes = [
            {"node_id": "embedding", "kind": "embedding", "position": sources[0]["start"]},
            *[{"node_id": name, "kind": "feature", "position": pos, "candidate_id": name} for name in feature_ids],
            *[{"node_id": service, "kind": "logit", "position": probe["prediction_index"]}
              for service in probe["target_token_ids"]],
        ]
        edges, paths = [], []
        for feature in feature_ids:
            magnitude = 1.0 if feature == "single-feature" else 0.5
            edges.extend([{"source_id": "embedding", "target_id": feature, "weight": magnitude},
                          {"source_id": feature, "target_id": "Ground", "weight": 1.0}])
            paths.append({"path_id": feature, "source_role": "confirmed", "target_service": "Ground",
                          "node_ids": ["embedding", feature, "Ground"], "signed_score": magnitude})
        trace = {
            "prefix_token_ids": probe["prefix_token_ids"], "prediction_index": probe["prediction_index"],
            "sources": sources, "targets": [{"service": s, "node_id": s, "token_id": token}
                                           for s, token in probe["target_token_ids"].items()],
            "nodes": nodes, "edges": edges, "paths": paths,
        }
        traces.append({"case_id": case.case_id, "baseline_log_id": log["log_id"], "trace": trace})
    trace_data = {
        "stage": "discovery_traces", "manifest_sha256": manifest_sha, "baseline_sha256": baseline_sha,
        "model": rev, "tokenizer": rev, "transcoder": rev, "traces": traces,
        "candidates": [{"candidate_id": name, "layer": 0, "feature_index": index, "site": "approval_end"}
                       for index, name in enumerate(("graph-feature", "single-feature"))],
    }
    save_json(trace_path, trace_data)
    lock = build_pilot_lock(manifest_path, baseline_path, trace_path, factor=0.5, random_seeds=[19, 27])
    save_json(lock_path, {**lock, "locked_at": "2026-12-01T12:00:00+00:00"})
    return SimpleNamespace(manifest=manifest, paths=(manifest_path, baseline_path, trace_path, lock_path),
                           lock=lock, tokenizer=tokenizer, generate=generate, score=score, baseline=baseline)


def test_resolves_graph_and_single_case_and_rejects_changed_trace(artifacts):
    lock, _ = read_lock(*artifacts.paths)
    assert lock["holdout_ready"]
    assert lock["graph_targeted"]["candidate_id"] == "graph-feature"
    assert lock["single_case"]["candidate"]["candidate_id"] == "single-feature"
    assert lock["ranking"][0]["fix_votes"] == 2
    assert len(lock["discovery_coverage"]["correct_case_ids"]) > len(
        lock["discovery_coverage"]["traced_correct_case_ids"]
    ) == 1
    path = artifacts.paths[2]
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="differs from the selection"):
        read_lock(*artifacts.paths)


def test_single_trace_can_smoke_but_cannot_open_holdout(artifacts):
    manifest, baseline, traces, lock_path = artifacts.paths
    report, _ = read_artifact(traces)
    report["traces"].pop(1)
    traces.write_text(json.dumps(report))
    revised = build_pilot_lock(manifest, baseline, traces, factor=0.5, random_seeds=[19])
    lock_path.write_text(json.dumps({**revised, "locked_at": "2026-12-01T12:00:00+00:00"}))
    assert "cross_case_support" in revised["holdout_blockers"]
    with pytest.raises(ValueError, match="cross_case_support"):
        read_lock(*artifacts.paths)
    assert read_lock(*artifacts.paths, require_ready=False)[0]["graph_targeted"] is not None


def test_diagnostic_trace_cannot_lock_a_study(artifacts):
    manifest, baseline, traces, _ = artifacts.paths
    report, _ = read_artifact(traces)
    report["stage"] = "diagnostic_trace"
    traces.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Discovery traces do not match the baseline"):
        build_pilot_lock(manifest, baseline, traces, factor=0.5, random_seeds=[19])


def test_matched_controls_use_norm_and_distinct_features():
    assert matched_features({0: 1, 1: 10, 2: 1.1, 3: 0.1}, 1, {0}, [5, 6], case_id="a") == {5: 2, 6: None}


def test_holdout_reports_correct_cases_with_missing_and_invalid_runs(artifacts):
    cases = [case for case in artifacts.manifest.cases if case.split == "holdout"]
    baseline = {case.case_id: {"status": "valid", "service": case.expected_service, "applied": None} for case in cases}
    revised = {**baseline, cases[0].case_id: {"status": "unavailable", "service": None, "applied": False},
               cases[1].case_id: {"status": "invalid_output", "service": None, "applied": True}}
    result = summarize_holdout(cases, baseline, revised)
    assert result["baseline_correct_failure_bounds"] == {
        "denominator": len(cases), "observed": 1, "if_all_unavailable_failed": 2,
    }
    assert result["counts"]["regressed"] == 0
    assert result["pairs"]["Ground->Express"]["counts"]["incomplete"] == 1


def test_pipeline_replays_locked_cohorts_and_packs_contract(artifacts, tmp_path):
    class Hook:
        @contextmanager
        def capture(self, layer, position, _length, *, feature, factor):
            yield {"layer": layer, "position": position, "feature_index": feature,
                   "activation": 1.0, "delta_norm": 1.0 - factor}

        def norms(self, *_args):
            return {2: 0.5}

    manifest = artifacts.manifest
    lock, digest = read_lock(*artifacts.paths)
    discovery = {case.case_id: case for case in manifest.cases if case.split == "discovery"}
    baseline = artifacts.baseline
    smoke_case = discovery[lock["ranking"][0]["failure_case_ids"][0]]
    original = next(row for row in baseline["measurements"] if row["case_id"] == smoke_case.case_id)
    log = next(row for row in baseline["logs"] if row["case_id"] == smoke_case.case_id)
    smoke = smoke_feature(smoke_case, original, log, artifacts.tokenizer, artifacts.generate, artifacts.score, Hook(), lock)
    reports = {}
    for split in ("discovery", "holdout"):
        base = baseline if split == "discovery" else run_split(
            manifest, artifacts.tokenizer, artifacts.generate, artifacts.score, split=split,
        )
        report = compare_cohort(manifest, base, artifacts.tokenizer, artifacts.generate, artifacts.score,
                                Hook(), lock, split=split)
        assert report["summary"]["matched-random-19"]["counts"]["applied"] == 20
        assert report["summary"]["matched-random-27"]["counts"]["not_applied"] == 20
        assert len(report["logs"]) == 120
        reports[split] = tmp_path / f"{split}-pilot.json"
        save_json(reports[split], {
            **report, "stage": f"shipment_pilot_{split}", "lock_sha256": digest, "smoke": smoke,
            "discovery_report_sha256": read_artifact(reports["discovery"])[1] if split == "holdout" else None,
            "run_config": baseline["run_config"],
            **{key: lock[key] for key in ("manifest_sha256", "baseline_sha256", "trace_sha256")},
        })
    output = tmp_path / "bundle"
    manifest_path, baseline_path, trace_path, lock_path = artifacts.paths
    pack_bundle(SimpleNamespace(manifest=manifest_path, baseline=baseline_path, traces=trace_path, lock=lock_path,
                                study_id="shipment-test", output=output, **reports))
    verified = verify_inference_bundle(output)
    assert len(verified.study.cases) == 40
    assert len(verified.logs) == 240
    assert verified.study.selection.scale == 0.5
    assert json.loads((output / "study.json").read_text())["run_config"]["shipment_pilot"]["lock_sha256"] == digest


def test_torch_hook_patches_exact_token_and_removes_hooks_after_failure():
    torch = pytest.importorskip("torch")

    class Transcoders(list):
        feature_input_hook = "mlp.hook_in"
        feature_output_hook = "hook_mlp_out"

    class Transcoder:
        d_transcoder = 2

        def encode(self, value):
            return value

        def _get_decoder_vectors(self, indices):
            return torch.tensor([[2.0, 0.0], [0.0, 4.0]])[indices]

    layer = SimpleNamespace(pre_feedforward_layernorm=torch.nn.Identity(), post_feedforward_layernorm=torch.nn.Identity())
    model = SimpleNamespace(config=SimpleNamespace(model_type="gemma3_text"), model=SimpleNamespace(layers=[layer]))
    hook = GemmaFeatureHook(model, Transcoders([Transcoder()]))
    values = torch.tensor([[[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]])

    def forward(*_):
        return layer.post_feedforward_layernorm(layer.pre_feedforward_layernorm(values))

    assert hook.norms(0, 1, [9, 8, 7], forward, {}, 0.5) == {0: 2.0, 1: 2.0}
    with hook.capture(0, 1, 3, feature=0, factor=0.5) as site:
        output = forward()
    assert torch.equal(output, torch.tensor([[[1.0, 1.0], [0.0, 1.0], [3.0, 1.0]]]))
    assert site["delta_norm"] == 2.0
    with pytest.raises(RuntimeError, match="second full prefill"):
        with hook.capture(0, 1, 3, feature=0, factor=0.5):
            forward()
            forward()
    assert torch.equal(forward(), values)


@pytest.mark.parametrize("conditional", [False, True])
def test_torch_hook_uses_one_prefill_during_real_gemma_generation(conditional):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(41)
    config = transformers.Gemma3TextConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, sliding_window=8,
        layer_types=["sliding_attention", "full_attention"],
    )
    if conditional:
        combined = transformers.Gemma3Config(
            text_config=config.to_dict(), image_token_index=31, boi_token_index=30, eoi_token_index=29,
            vision_config={"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
                           "num_attention_heads": 2, "image_size": 16, "patch_size": 8},
        )
        combined._attn_implementation = "eager"
        model = transformers.Gemma3ForConditionalGeneration(combined).eval()
    else:
        config._attn_implementation = "eager"
        model = transformers.Gemma3ForCausalLM(config).eval()

    class Transcoders(list):
        feature_input_hook = "mlp.hook_in"
        feature_output_hook = "hook_mlp_out"

    class Transcoder:
        d_transcoder = 1

        def encode(self, value):
            return value.new_ones(1)

        def _get_decoder_vectors(self, _feature):
            return torch.ones(config.hidden_size)

    hook = GemmaFeatureHook(model, Transcoders([Transcoder(), Transcoder()]))
    tokens = torch.tensor([[2, 7, 8, 9, 11, 12]])

    def generate():
        return model.generate(tokens, do_sample=False, use_cache=True, attention_mask=torch.ones_like(tokens),
                              min_new_tokens=3, max_new_tokens=3, pad_token_id=0)

    with torch.inference_mode():
        baseline = generate()
        with hook.capture(0, 3, tokens.shape[1], feature=0, factor=1.0) as no_op:
            assert torch.equal(generate(), baseline)
        with hook.capture(0, 3, tokens.shape[1], feature=0, factor=0.5) as patch:
            assert generate().shape == baseline.shape
        assert torch.equal(generate(), baseline)
        length = tokens.shape[1]
        decision = baseline[0, :length + 1].tolist()
        with hook.capture(0, length, length, feature=0, factor=1.0, decode_prefix=decision) as cached_no_op:
            assert torch.equal(generate(), baseline)
        with hook.capture(0, length, length, feature=0, factor=0.5, decode_prefix=decision) as cached_patch:
            assert generate().shape == baseline.shape
        wrong_prefix = [*decision[:-1], (decision[-1] + 1) % config.vocab_size]
        with hook.capture(0, length, length, feature=0, factor=0.5, decode_prefix=wrong_prefix) as skipped:
            assert torch.equal(generate(), baseline)
        assert torch.equal(generate(), baseline)
    assert no_op["delta_norm"] == 0
    assert patch["delta_norm"] > 0
    assert cached_no_op["delta_norm"] == 0
    assert cached_patch["delta_norm"] > 0 and cached_patch["position"] == length
    assert skipped == {"guard": "decision_prefix_not_reached"}
