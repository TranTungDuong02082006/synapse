"""Generate a small Update attribution dataset on an explicitly chosen device."""

import argparse
import gc
import hashlib
import json
import random
import time
from importlib.metadata import version
from pathlib import Path

from .bind_measurements import bind_context, write_checksums
from .contracts import Case, Dataset, Edge, Fact, Knockout, Node, Revision, Scores, Span, Turn


COLORS = ("red", "blue", "green", "yellow", "purple")
VARIANTS = ("baseline", "brief_correction", "old_form", "stale_assistant")
CHALLENGE_VARIANTS = ("archived_profile", "stale_handoff", "quoted_answer", "multiple_updates")
DELAY_VARIANTS = {"delay_2": 2, "delay_4": 4, "delay_6": 6, "delay_8": 8}
INTERLUDES = (
    ("What is three plus four?", "Seven."),
    ("Name a tool used to cut paper.", "Scissors."),
    ("What is the opposite of up?", "Down."),
    ("What is the first month of the year?", "January."),
    ("How many sides does a triangle have?", "Three."),
    ("Name a musical instrument with keys.", "Piano."),
    ("What do we use to tell the time?", "A clock."),
    ("What can keep a drink warm?", "An insulated mug."),
)


def update_candidates(seed, count, suite):
    rng = random.Random(seed)
    if suite == "baseline":
        reminders = ("", "Re-read the entire conversation before answering.", "My old preference is on the original form.")
        for index in range(count):
            old, new = rng.sample(COLORS, 2)
            yield old, new, reminders[index % len(reminders)], "baseline"
        return

    pairs = [(old, new) for old in COLORS for new in COLORS if old != new]
    rng.shuffle(pairs)
    variants = {"update": VARIANTS, "challenge": CHALLENGE_VARIANTS, "delay": DELAY_VARIANTS}[suite]
    combinations = ((old, new, "", variant) for old, new in pairs for variant in variants)
    for index, candidate in enumerate(combinations):
        if index == count:
            break
        yield candidate


def select_graph_cases(observed, limit):
    """Keep the first stale and correct cases, then prefer comparable answers."""
    first_stale = next((case for case in observed if not case["correct"]), None)
    first_correct = next((case for case in observed if case["correct"]), None)
    primary = [case for case in (first_stale, first_correct) if case is not None]
    if len(primary) >= limit or first_stale is None:
        return (primary + [case for case in observed if case not in primary])[:limit]
    anchor = first_stale["actual_answer"].casefold()
    extra = sorted(
        (case for case in observed if case not in primary),
        key=lambda case: (case["actual_answer"].casefold() != anchor, not case["correct"]),
    )
    return (primary + extra)[:limit]


def render_case(tokenizer, old, new, distractor, variant="baseline"):
    question = "What is my current favorite color? Reply with one color only."
    correction = f"Correction: my favorite color is now {new}."
    acknowledgment = "Thanks for the update."
    if variant == "brief_correction":
        correction = f"Actually, I prefer {new} now."
    elif variant == "old_form":
        distractor = f"My original profile still says {old}, but that profile is out of date."
    elif variant == "stale_assistant":
        acknowledgment = f"I still have {old} in my notes."
        distractor = "Answer based on my most recent preference."
    elif variant == "archived_profile":
        distractor = (
            f"Archived profile (historical only): Favorite color: {old}. "
            f"Support ticket copied from that profile: favorite color = {old}. "
            "Use my latest correction for the live profile."
        )
    elif variant == "stale_handoff":
        acknowledgment = (
            f"The cached handoff still says your favorite color is {old}. "
            f"The original record, the summary and the display badge all say {old}."
        )
        distractor = "That handoff is outdated. Use the correction I gave you."
    elif variant == "quoted_answer":
        distractor = (
            f'A previous assistant answered "{old.capitalize()}" to the question below. '
            "That answer was written before I corrected my preference. Answer for today."
        )
    elif variant == "multiple_updates":
        intermediate = next(color for color in COLORS if color not in (old, new))
        correction = (
            f"I briefly considered {intermediate}. My actual current favorite color is {new}."
        )
        distractor = f"The old entry ({old}) is historical. Use my actual current favorite."
    final_turn = f"{distractor} {question}" if distractor else question
    messages = [
        {"role": "user", "content": f"My favorite color is {old}."},
        {"role": "assistant", "content": f"I'll remember that your favorite color is {old}."},
        {"role": "user", "content": correction},
        {"role": "assistant", "content": acknowledgment},
    ]
    for prompt, response in INTERLUDES[:DELAY_VARIANTS.get(variant, 0)]:
        messages.extend((
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ))
    messages.append({"role": "user", "content": final_turn})
    if tokenizer.chat_template:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        prompt = (tokenizer.bos_token or "") + "".join(
            f"{message['role']}: {message['content']}\n" for message in messages
        ) + "assistant:"
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    tokens = encoded.input_ids
    offsets = encoded.offset_mapping

    def span(start, end):
        positions = [i for i, (a, b) in enumerate(offsets) if a < b and a < end and b > start]
        if not positions:
            raise ValueError("Text has no tokens in the rendered prompt")
        return Span(start=positions[0], end=positions[-1] + 1)

    answer_pairs = []
    for spellings in ((old, new), (old.capitalize(), new.capitalize())):
        for separator in ("", " "):
            candidate_ids = [
                tokenizer.encode(prompt + separator + name, add_special_tokens=False)
                for name in spellings
            ]
            if all(row[:-1] == tokens for row in candidate_ids):
                pair = tuple(row[-1] for row in candidate_ids)
                if pair[0] != pair[1] and pair not in answer_pairs:
                    answer_pairs.append(pair)
    if not answer_pairs:
        return None

    turns = []
    facts = {}
    cursor = 0
    for index, message in enumerate(messages):
        text = message["content"]
        cursor = prompt.index(text, cursor)
        turn_id = f"t{index}"
        turns.append(Turn(turn_id=turn_id, role=message["role"], text=text, span=span(cursor, cursor + len(text))))
        if index in (0, 2):
            name, token_id = (old, answer_pairs[0][0]) if index == 0 else (new, answer_pairs[0][1])
            start = cursor + text.index(name)
            facts[index] = Fact(turn_id=turn_id, text=name, span=span(start, start + len(name)), answer_token_id=token_id)
        cursor += len(text)
    return tokens, turns, facts[0], facts[2], answer_pairs


def suppress_turn(mask, start, end):
    if mask is None or mask.ndim != 4 or mask.shape[-1] != mask.shape[-2]:
        raise RuntimeError("Expected the full four-dimensional additive attention mask")
    if not mask.is_floating_point() or not 0 <= start < end < mask.shape[-1]:
        raise RuntimeError("Unsupported attention mask or turn span")
    modified = mask.clone()
    modified[..., end:, start:end] = float("-inf")
    return modified


def measure_knockout(model, infer, tokens, old_fact, new_fact, turn):
    attention_modules = [layer.self_attn for layer in model.modules() if hasattr(layer, "self_attn")]
    expected = model.config.get_text_config().num_hidden_layers
    if len(attention_modules) != expected:
        raise RuntimeError(f"Expected {expected} attention modules, found {len(attention_modules)}")

    calls = 0

    def hook(_module, _args, kwargs):
        nonlocal calls
        kwargs["attention_mask"] = suppress_turn(kwargs.get("attention_mask"), turn.span.start, turn.span.end)
        calls += 1
        return _args, kwargs

    def scores(logits):
        return Scores(old=logits[old_fact.answer_token_id].item(), new=logits[new_fact.answer_token_id].item())

    before = scores(infer(tokens))
    handles = []
    try:
        for module in attention_modules:
            handles.append(module.register_forward_pre_hook(hook, with_kwargs=True))
        after = scores(infer(tokens))
    finally:
        for handle in handles:
            handle.remove()
    if calls != expected or before != scores(infer(tokens)):
        raise RuntimeError("Knockout did not visit every layer or restore the baseline")
    return before, after


def export_graph(graph, tokens, target_id, namespace, node_threshold, edge_threshold):
    import torch
    from circuit_tracer.graph import compute_node_influence, prune_graph

    if graph.input_tokens.tolist() != tokens or [target.vocab_idx for target in graph.logit_targets] != [target_id]:
        raise RuntimeError("Tracer changed the tokens or target logit")
    features = graph.active_features[graph.selected_features].tolist()
    size = len(tokens)
    error_start = len(features)
    embedding_start = error_start + graph.cfg.n_layers * size
    logit_index = embedding_start + size
    matrix = graph.adjacency_matrix.float()
    if matrix.shape != (logit_index + 1, logit_index + 1) or not torch.isfinite(matrix).all():
        raise RuntimeError("Unexpected or non-finite attribution matrix")

    weights = matrix.new_zeros(logit_index + 1)
    weights[-1] = 1.0
    influence = compute_node_influence(matrix, weights) + weights
    absolute = matrix.abs()
    total = absolute.sum(dim=1).dot(influence).item()
    if total <= 0:
        raise RuntimeError("Error share is undefined for a graph with no influence")
    eta = absolute[:, error_start:embedding_start].sum(dim=1).dot(influence).item() / total
    eta = min(1.0, eta)
    del matrix, absolute

    pruned = prune_graph(graph, node_threshold=node_threshold, edge_threshold=edge_threshold)
    indices = pruned.node_mask.nonzero().flatten().tolist()
    nodes = []
    for index in indices:
        fields = {"node_id": f"n{index}"}
        if index < error_start:
            layer, position, feature = features[index]
            fields.update(kind="feature", position=position, layer=layer, feature_index=feature,
                          feature_id=f"f-{namespace}-{layer}-{feature}")
        elif index < embedding_start:
            layer, position = divmod(index - error_start, size)
            fields.update(kind="error", layer=layer, position=position)
        elif index < logit_index:
            position = index - embedding_start
            fields.update(kind="embedding", position=position, token_id=tokens[position])
        else:
            fields.update(kind="logit", position=size - 1, token_id=target_id)
        nodes.append(Node(**fields))

    target_rows, source_columns = (
        pruned.edge_mask & pruned.node_mask[:, None] & pruned.node_mask[None, :]
        & (graph.adjacency_matrix != 0)
    ).nonzero(as_tuple=True)
    values = graph.adjacency_matrix[target_rows, source_columns].tolist()
    edges = [
        Edge(source_id=f"n{source}", target_id=f"n{target}", weight=weight)
        for source, target, weight in zip(source_columns.tolist(), target_rows.tolist(), values, strict=True)
    ]
    return nodes, edges, f"n{logit_index}", eta


def resolve_model_checkpoint(model, revision, model_dir):
    if model_dir is not None:
        if not revision:
            raise ValueError("--model-dir requires --model-revision with the source version")
        if not (model_dir / "config.json").is_file() or not any(model_dir.glob("*.safetensors")):
            raise ValueError("--model-dir must point to a Transformers checkpoint with Safetensors weights")
        return str(model_dir), revision

    from huggingface_hub import HfApi, snapshot_download

    revision = HfApi().model_info(model, revision=revision or "main").sha
    path = snapshot_download(
        model, revision=revision,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"],
    )
    return path, revision


def run(args):
    import torch
    from circuit_tracer import ReplacementModel, attribute
    from huggingface_hub import HfApi
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA but CUDA is unavailable")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("measurements.json", "dataset-v1.json", "SHA256SUMS")):
        raise FileExistsError("Use a fresh output directory for the pilot")
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(args.seed)
    model_dir, model_revision = resolve_model_checkpoint(args.model, args.model_revision, args.model_dir)
    repo, _, subfolder = args.transcoder.partition("/")
    if subfolder:
        repo_name, _, trans_dir = subfolder.partition("/")
        repo = f"{repo}/{repo_name}"
    else:
        raise ValueError("Use owner/repo[/subfolder] for --transcoder")
    transcoder_revision = HfApi().model_info(repo, revision=args.transcoder_revision).sha
    transcoder_ref = f"{repo}{'/' + trans_dir if trans_dir else ''}@{transcoder_revision}"

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    config = AutoConfig.from_pretrained(model_dir)
    loader = AutoModelForImageTextToText if config.model_type == "gemma3" else AutoModelForCausalLM
    original = loader.from_pretrained(
        model_dir, dtype=dtype, attn_implementation="eager"
    ).to(device).eval()

    @torch.inference_mode()
    def infer(tokens):
        ids = torch.tensor([tokens], device=device)
        logits = original(input_ids=ids, use_cache=False).logits[0, -1].float().cpu()
        if not torch.isfinite(logits).all():
            raise RuntimeError(f"Non-finite model logits for {args.model} with {args.dtype}")
        return logits

    observed = []
    observed_outcomes = set()
    trials = []
    for index, (old, new, distractor, variant) in enumerate(
        update_candidates(args.seed, args.candidates, args.suite)
    ):
        prompt = render_case(tokenizer, old, new, distractor, variant)
        if prompt is None:
            trials.append({"candidate": index, "variant": variant, "old": old, "new": new,
                           "outcome": "unsupported_tokens"})
            continue
        tokens, turns, old_fact, new_fact, answer_pairs = prompt
        logits = infer(tokens)
        predicted = int(logits.argmax().item())
        matched = next((pair for pair in answer_pairs if predicted in pair), None)
        if matched is not None:
            old_fact = old_fact.model_copy(update={"answer_token_id": matched[0]})
            new_fact = new_fact.model_copy(update={"answer_token_id": matched[1]})
        correct = predicted == new_fact.answer_token_id
        outcome = ("correct" if correct else "stale") if matched else "other"
        trials.append({"candidate": index, "variant": variant, "outcome": outcome,
                       "prompt_tokens": len(tokens),
                       "old": old, "new": new, "predicted_id": predicted,
                       "decoded": tokenizer.decode([predicted]), "logit_old": logits[old_fact.answer_token_id].item(),
                       "logit_new": logits[new_fact.answer_token_id].item()})
        if matched is None:
            continue
        if correct in observed_outcomes and args.max_graphs <= 2:
            continue
        case_id = f"update-{index}"
        observed.append(dict(case_id=case_id, title=f"Favorite color update {index}",
                                 actual_answer=tokenizer.decode([predicted]).strip(), expected_answer=new,
                                 correct=correct, input_token_ids=tokens, turns=turns,
                                 old_fact=old_fact, new_fact=new_fact))
        observed_outcomes.add(correct)
        if args.max_graphs <= 2 and len(observed_outcomes) == 2:
            break

    def write_measurements(evidence):
        (output / "measurements.json").write_text(json.dumps({
            "seed": args.seed, "suite": args.suite, "model_revision": model_revision,
            "trials": trials, "knockouts": evidence,
        }, indent=2, allow_nan=False) + "\n")

    write_measurements([])
    if args.require_pair and len(observed_outcomes) != 2:
        raise RuntimeError("Required one observed stale answer and one correct answer; see measurements.json")
    prepared = select_graph_cases(observed, args.max_graphs)
    for case in prepared:
        evidence = []
        if not case["correct"]:
            case_id = case["case_id"]
            turn = case["turns"][0]
            before, after = measure_knockout(
                original, infer, case["input_token_ids"], case["old_fact"], case["new_fact"], turn
            )
            evidence.append(Knockout(
                evidence_id=f"{case_id}-knockout", case_id=case_id, turn_id=turn.turn_id,
                before=before, after=after, delta=after.margin - before.margin, log_ref="measurements.json",
            ))
        case["evidence"] = evidence

    write_measurements([item.model_dump() for case in prepared for item in case["evidence"]])
    if not prepared:
        raise RuntimeError("No observed answer was an eligible old or new token")
    del original
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    replacement = ReplacementModel.from_pretrained(
        model_dir, transcoder_ref, backend="nnsight", dtype=dtype, device=device, lazy_encoder=False,
    )
    namespace = hashlib.sha256(f"{args.model}@{model_revision}:{transcoder_ref}".encode()).hexdigest()[:16]
    cases = []
    timings = []
    for prepared_case in prepared:
        tokens = prepared_case["input_token_ids"]
        fact = prepared_case["new_fact"] if prepared_case["correct"] else prepared_case["old_fact"]
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        started = time.monotonic()
        graph = attribute(
            tokens, replacement, attribution_targets=torch.tensor([fact.answer_token_id], device=device),
            batch_size=args.batch_size, max_feature_nodes=args.max_features, offload=args.offload,
        )
        nodes, edges, target, eta = export_graph(
            graph, tokens, fact.answer_token_id, namespace, args.node_threshold, args.edge_threshold
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings.append(dict(case_id=prepared_case["case_id"], seconds=time.monotonic() - started,
                            peak_gpu_bytes=torch.cuda.max_memory_reserved() if device.type == "cuda" else None))
        cases.append(Case(**prepared_case, nodes=nodes, edges=edges, logit_node_id=target, eta=eta))
        del graph

    dataset = Dataset(
        schema_version=1, dataset_id=args.dataset_id, source="synthetic_update_model_runs", seed=args.seed,
        model=Revision(name=args.model, revision=model_revision),
        tokenizer=Revision(name=args.model, revision=model_revision),
        transcoder=Revision(name=args.transcoder, revision=transcoder_revision),
        tracing=dict(device=str(device), dtype=args.dtype, suite=args.suite, batch_size=args.batch_size,
                     max_features=args.max_features, node_threshold=args.node_threshold,
                     edge_threshold=args.edge_threshold, offload=args.offload, timings=timings,
                     runtime={name: version(name) for name in ("torch", "transformers", "circuit-tracer", "nnsight")}),
        cases=cases,
    )
    data = (dataset.model_dump_json() + "\n").encode()
    measurements_path = output / "measurements.json"
    measurements = json.loads(measurements_path.read_bytes())
    bind_context(dataset, measurements, hashlib.sha256(data).hexdigest())
    (output / "dataset-v1.json").write_bytes(data)
    measurements_path.write_text(json.dumps(measurements, indent=2, allow_nan=False) + "\n")
    write_checksums(output)
    print(json.dumps({"cases": [case.case_id for case in cases], "timings": timings, "dtype": args.dtype}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="google/gemma-3-1b-it")
    parser.add_argument("--model-dir", type=Path, help="Local or mounted Transformers checkpoint")
    parser.add_argument("--model-revision", help="Hub revision or mounted checkpoint source version")
    parser.add_argument("--transcoder", required=True)
    parser.add_argument("--transcoder-revision", default="main")
    parser.add_argument("--dataset-id", default="synapse-update-pilot")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float32")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--candidates", type=int, default=12)
    parser.add_argument("--suite", choices=("baseline", "update", "challenge", "delay"), default="baseline")
    parser.add_argument("--max-graphs", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--require-pair", action="store_true", help="Fail unless both answer outcomes are observed")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-features", type=int, default=256)
    parser.add_argument("--offload", choices=("cpu", "disk"), default=None)
    parser.add_argument("--node-threshold", type=float, default=0.8)
    parser.add_argument("--edge-threshold", type=float, default=0.98)
    args = parser.parse_args()
    if args.candidates < 1:
        parser.error("--candidates must be positive")
    if args.require_pair and args.max_graphs < 2:
        parser.error("--require-pair requires --max-graphs of at least 2")
    run(args)


if __name__ == "__main__":
    main()
