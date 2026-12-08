"""Run Gemma donor-activation swaps at the last token of a RAVEL entity."""

import hashlib
from contextlib import ExitStack
from importlib.metadata import version
from math import isfinite

from .shipping_baseline import DEFAULT_MODEL, DEFAULT_MODEL_REVISION, load_runtime
from .shipping_cases import token_digest
from .shipping_hook import GemmaFeatureHook


TRANSCODER = "mwhanna/gemma-scope-2-4b-it/transcoder_all/width_16k_l0_small"
TRANSCODER_REVISION = "0d7511af6678cbc2004ec0695c750a63fe833a0b"
MAX_NEW_TOKENS = 24


def tokenize_entity(tokenizer, prompt):
    data = tokenizer(prompt["text"], return_offsets_mapping=True, add_special_tokens=True)
    start, end = prompt["entity_span"]
    sites = [i for i, (left, right) in enumerate(data["offset_mapping"]) if start < right and left < end]
    if not sites or data["offset_mapping"][sites[-1]][1] < end:
        raise ValueError("Tokenizer did not cover the entity's final character")
    return data["input_ids"], sites[-1]


def influence_from_probes(center, steps, margins, activations):
    """Turn fixed-addition probes into signed sensitivities at the full patch."""
    direct, relays = [], []
    for source, step in enumerate(steps):
        low, high = 2 * source + 1, 2 * source + 2
        direct.append((margins[high] - margins[low]) / (2 * step))
        for target in range(source + 1, len(center)):
            # A donor clamp subtracts what the receiving feature already contributes.
            weight = (activations[target][low] - activations[target][high]) / (2 * step)
            relays.append((source, target, weight))
    return {"changes": center, "margin": margins[0], "direct": direct, "relays": relays}


class GemmaRavelRuntime:
    def __init__(self, checkpoint, seed, max_gpu_mib=None):
        import torch
        from circuit_tracer.transcoder import TranscoderSet
        from circuit_tracer.utils.hf_utils import load_transcoder_from_hub

        self.torch = torch
        device = torch.device("cuda:0")
        if max_gpu_mib is not None:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable")
            mib = 1024**2
            free, total = torch.cuda.mem_get_info(device)
            if max_gpu_mib <= 0 or (max_gpu_mib + 8192) * mib > free:
                raise ValueError("The requested GPU allocation cap must leave at least 8192 MiB free")
            torch.cuda.set_per_process_memory_fraction(max_gpu_mib * mib / total, device)
        self.model, self.tokenizer, revision, _, _, runtime = load_runtime(
            DEFAULT_MODEL, DEFAULT_MODEL_REVISION, checkpoint, "cuda", "bfloat16", seed, MAX_NEW_TOKENS,
        )
        transcoders, config = load_transcoder_from_hub(
            f"{TRANSCODER}@{TRANSCODER_REVISION}", device=torch.device("cuda"), dtype=torch.bfloat16,
        )
        if not isinstance(transcoders, TranscoderSet) or config.get("model_name") != DEFAULT_MODEL:
            raise ValueError("The benchmark requires the model's pinned per-layer transcoder")
        self.hook = GemmaFeatureHook(self.model, transcoders)
        depth = len(self.hook.layers)
        self.layers = tuple(depth * i // 4 for i in (1, 2, 3))
        self.metadata = {
            "model": {"name": DEFAULT_MODEL, "revision": revision},
            "transcoder": {"name": TRANSCODER, "revision": TRANSCODER_REVISION},
            "runtime": runtime, "circuit_tracer": version("circuit-tracer"),
            "input_mode": "raw_completion", "layers": list(self.layers),
            "max_pytorch_gpu_mib": max_gpu_mib,
            "model_config_sha256": hashlib.sha256((checkpoint / "config.json").read_bytes()).hexdigest(),
        }

    def peak_memory_mib(self):
        return round(self.torch.cuda.max_memory_reserved() / 1024**2)

    def activations(self, prompt):
        tokens, position = tokenize_entity(self.tokenizer, prompt)
        torch = self.torch
        with torch.inference_mode(), ExitStack() as stack:
            observed = {layer: stack.enter_context(self.hook.capture(layer, position, len(tokens))) for layer in self.layers}
            ids = torch.tensor([tokens], device=self.model.device)
            self.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        return {layer: observed[layer]["activations"].float() for layer in self.layers}

    def select_features(self, pairs):
        scores = {}
        for pair in pairs:
            base = self.activations(pair["queries"][0])
            source = self.activations(pair["donor"])
            for layer in self.layers:
                delta = (source[layer] - base[layer]).abs()
                scores[layer] = scores[layer] + delta if layer in scores else delta
        components = []
        for layer in self.layers:
            score = scores[layer] / len(pairs)
            if not self.torch.isfinite(score).all() or not score.max() > 0:
                raise ValueError(f"No finite active donor contrast at layer {layer}")
            feature = int(score.argmax())
            components.append({"layer": layer, "feature": feature, "mean_train_delta": float(score[feature])})
        return components

    def run_batch(self, prompts, components=(), sources=None, *, self_swap=False):
        torch = self.torch
        tokenized = [tokenize_entity(self.tokenizer, prompt) for prompt in prompts]
        width = max(len(tokens) for tokens, _ in tokenized)
        pads = [width - len(tokens) for tokens, _ in tokenized]
        pad_id = self.tokenizer.pad_token_id
        ids = torch.tensor([[pad_id] * pad + tokens for (tokens, _), pad in zip(tokenized, pads, strict=True)],
                           device=self.model.device)
        mask = torch.tensor([[0] * pad + [1] * (width - pad) for pad in pads], device=ids.device)
        positions = torch.tensor([position + pad for (_, position), pad in zip(tokenized, pads, strict=True)],
                                 device=ids.device)
        indices = torch.arange(len(prompts), device=ids.device)

        with torch.inference_mode(), ExitStack() as stack:
            observed = []
            for component in components:
                layer, feature = component["layer"], component["feature"]
                replacements = None if self_swap else torch.stack([source[layer][feature] for source in sources])
                observed.append(self.add_batch_hooks(stack, layer, feature, indices, positions, replacements))
            generated = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=MAX_NEW_TOKENS,
                                            do_sample=False, pad_token_id=pad_id)[:, width:].tolist()
        eos = self.model.generation_config.eos_token_id
        terminators = {pad_id, *(eos if isinstance(eos, list) else [eos])}
        results = []
        for i, ((tokens, position), sequence) in enumerate(zip(tokenized, generated, strict=True)):
            stop = next((j for j, token in enumerate(sequence) if token in terminators), len(sequence))
            results.append({"output": self.tokenizer.decode(sequence[:stop], clean_up_tokenization_spaces=False),
                            "output_tokens": sequence[:stop], "input_sha256": token_digest(tokens),
                            "position": position, "sites": [measurements[i] for measurements in observed]})
        return results

    def probe_rollback(self, prompt, donor, components, prefix, correct_token, other_token):
        """Measure local signed transfer between edit sites and a two-token margin."""
        torch = self.torch
        tokens, position = tokenize_entity(self.tokenizer, prompt)
        source = self.activations(donor)
        replacements = [source[item["layer"]][item["feature"]].reshape(1) for item in components]
        _, observed = self.rollback_forward(tokens + prefix, position, components, correct_token, other_token,
                                            replacements=replacements)
        center = [site[0]["delta_activation"] for site in observed]
        steps = [max(0.25, 0.05 * abs(delta)) for delta in center]
        deltas = [center]
        for i, step in enumerate(steps):
            for direction in (-1, 1):
                perturbed = center.copy()
                perturbed[i] += direction * step
                deltas.append(perturbed)
        fixed = torch.tensor(deltas, device=self.model.device, dtype=torch.float32).T
        margins, probes = self.rollback_forward(tokens + prefix, position, components, correct_token, other_token,
                                                fixed=fixed)
        activations = [[site["activation"] for site in rows] for rows in probes]
        return {"input_sha256": token_digest(tokens),
                **influence_from_probes(center, steps, margins, activations)}

    def rollback_forward(self, tokens, position, components, correct_token, other_token, *, replacements=None, fixed=None):
        torch = self.torch
        count = 1 if fixed is None else fixed.shape[1]
        indices = torch.arange(count, device=self.model.device)
        positions = torch.full_like(indices, position)
        ids = torch.tensor([tokens] * count, device=self.model.device)
        with torch.inference_mode(), ExitStack() as stack:
            observed = [self.add_batch_hooks(stack, item["layer"], item["feature"], indices, positions,
                                             None if replacements is None else replacements[i],
                                             fixed_deltas=None if fixed is None else fixed[i])
                        for i, item in enumerate(components)]
            scored = self.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                                logits_to_keep=1).logits[:, -1, [correct_token, other_token]].float()
        margins = (scored[:, 0] - scored[:, 1]).tolist()
        if any(len(rows) != count for rows in observed) or not all(map(isfinite, margins)):
            raise RuntimeError("Rollback probe did not observe every site and a finite output margin")
        return margins, observed

    def add_batch_hooks(self, stack, layer_index, feature, indices, positions, replacements, *, fixed_deltas=None):
        layer = self.hook.layers[layer_index]
        transcoder = self.hook.transcoders[layer_index]
        observed = []
        inputs = None

        def capture(_module, _inputs, output):
            nonlocal inputs
            if inputs is None:
                inputs = output[indices, positions]

        def swap(_module, _inputs, output):
            if observed:
                return None
            if inputs is None:
                raise RuntimeError("Batched edit ran before reaching its input hook")
            activations = transcoder.encode(inputs)[:, feature].float()
            if fixed_deltas is not None:
                delta = fixed_deltas
            else:
                delta = activations * 0 if replacements is None else replacements - activations
            original = output[indices, positions]
            decoder = transcoder._get_decoder_vectors(feature).to(original.device).float()
            changed = (original.float() + delta.unsqueeze(1) * decoder).to(original.dtype)
            norms = (changed.float() - original.float()).norm(dim=1)
            if not self.torch.isfinite(norms).all() or not self.torch.isfinite(activations).all():
                raise ValueError("Non-finite activation or change at a RAVEL hook site")
            for activation, change, norm in zip(activations.tolist(), delta.tolist(), norms.tolist(), strict=True):
                observed.append({"layer": layer_index, "feature": feature, "activation": activation,
                                 "delta_activation": change, "delta_norm": norm})
            if not any(row["delta_norm"] for row in observed):
                return None
            output = output.clone()
            output[indices, positions] = changed
            return output

        stack.callback(layer.pre_feedforward_layernorm.register_forward_hook(capture).remove)
        stack.callback(layer.post_feedforward_layernorm.register_forward_hook(swap).remove)
        return observed
