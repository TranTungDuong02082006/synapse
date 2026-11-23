import pytest

from synapse_backend.contracts import Fact, Span, Turn
from synapse_backend.pilot import export_graph, measure_knockout, suppress_turn

torch = pytest.importorskip("torch", reason="The offline PyTorch environment is optional")


def test_knockout_preserves_existing_causal_and_window_masks():
    mask = torch.zeros(1, 1, 6, 6)
    mask.masked_fill_(torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1), float("-inf"))
    mask[..., 5, 0] = float("-inf")
    before = mask.clone()
    after = suppress_turn(mask, 1, 3)
    expected = mask.clone()
    expected[..., 3:, 1:3] = float("-inf")
    assert torch.equal(mask, before)
    assert torch.equal(after, expected)


def test_knockout_reaches_every_layer_and_restores_tiny_gemma_baseline():
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    torch.manual_seed(42)
    config = Gemma3TextConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, sliding_window=4,
        layer_types=["sliding_attention", "full_attention"],
    )
    config._attn_implementation = "eager"
    model = Gemma3ForCausalLM(config).eval()
    tokens = [1, 7, 8, 9, 2, 11]

    @torch.inference_mode()
    def infer(sequence):
        return model(input_ids=torch.tensor([sequence]), use_cache=False).logits[0, -1]

    span = Span(start=1, end=3)
    turn = Turn(turn_id="t0", role="user", text="red", span=span)
    old = Fact(turn_id="t0", text="red", span=span, answer_token_id=7)
    new = Fact(turn_id="t1", text="blue", span=Span(start=3, end=4), answer_token_id=9)
    baseline = infer(tokens)
    before, after = measure_knockout(model, infer, tokens, old, new, turn)
    assert before.old == baseline[7].item()
    assert before.new == baseline[9].item()
    assert before != after
    assert torch.equal(infer(tokens), baseline)


def test_graph_export_preserves_direction_sign_and_error_share():
    from types import SimpleNamespace

    pytest.importorskip("circuit_tracer.graph")
    matrix = torch.zeros(8, 8)
    matrix[7, 0] = 3
    matrix[7, 1] = -1
    matrix[0, 4] = 2
    graph = SimpleNamespace(
        cfg=SimpleNamespace(n_layers=1),
        input_tokens=torch.tensor([7, 8, 9]),
        active_features=torch.tensor([[0, 0, 12]]),
        selected_features=torch.tensor([0]),
        logit_targets=[SimpleNamespace(vocab_idx=7)],
        logit_probabilities=torch.tensor([1.0]),
        adjacency_matrix=matrix,
    )
    nodes, edges, target, eta = export_graph(graph, [7, 8, 9], 7, "test", 1.0, 1.0)
    assert {node.feature_id for node in nodes if node.kind == "feature"} == {"f-test-0-12"}
    assert {(edge.source_id, edge.target_id): edge.weight for edge in edges} == {
        ("n4", "n0"): 2, ("n0", "n7"): 3, ("n1", "n7"): -1,
    }
    assert target == "n7"
    assert eta == pytest.approx(1 / 5.5)
