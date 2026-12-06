"""Fit and apply the two residual-stream edits on a pinned Phi-3 checkpoint."""

import hashlib
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

from .ifeval_rollback_data import PHI_CONFIG_SHA256, PHI_MODEL, PHI_REVISION, PHI_WEIGHT_SHARDS, checked_bytes
from .pilot import resolve_model_checkpoint
from .shipping_cases import token_digest


def residual_tensor(output):
    return output[0] if isinstance(output, tuple) else output


def edit_residual(torch, output, edit, scale, measurements):
    hidden = residual_tensor(output)
    direction = edit["direction"].to(device=hidden.device, dtype=torch.float32)
    if edit["operation"] == "residual_projection":
        delta = (edit["target"] - hidden.float().matmul(direction)).unsqueeze(-1) * direction
    else:
        delta = edit["target"] * direction
    edited = (hidden.float() + scale * delta).to(hidden.dtype)
    difference = (edited.float() - hidden.float()).norm(dim=-1).amax()
    measurements.append(difference)
    return (edited, *output[1:]) if isinstance(output, tuple) else edited


class PhiRollbackRuntime:
    def __init__(self, checkpoint, device, dtype, seed, max_gpu_mib):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device)
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        if device == "cuda" and dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA does not support BF16 on this device")
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable")
        if max_gpu_mib is not None:
            if device != "cuda":
                raise ValueError("--max-gpu-mib requires CUDA")
            free, total = torch.cuda.mem_get_info(self.device)
            mib = 1024**2
            if max_gpu_mib < 1 or (max_gpu_mib + 8192) * mib > free:
                raise ValueError("The CUDA cap must leave at least 8192 MiB available")
            torch.cuda.set_per_process_memory_fraction(max_gpu_mib * mib / total, self.device)
        location, revision = resolve_model_checkpoint(PHI_MODEL, PHI_REVISION, checkpoint)
        if revision != PHI_REVISION:
            raise ValueError("Unexpected Phi-3 checkpoint revision")
        directory = Path(location)
        checked_bytes(directory, "config.json", PHI_CONFIG_SHA256)
        if {path.name for path in directory.glob("*.safetensors")} != PHI_WEIGHT_SHARDS.keys():
            raise ValueError("Expected exactly the two pinned Phi-3 weight shards")
        for name, expected in PHI_WEIGHT_SHARDS.items():
            with (directory / name).open("rb") as shard:
                if hashlib.file_digest(shard, "sha256").hexdigest() != expected:
                    raise ValueError(f"Checksum differs from the pinned Phi-3 weights: {name}")
        torch.manual_seed(seed)
        self.tokenizer = AutoTokenizer.from_pretrained(location, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(location, local_files_only=True, trust_remote_code=False,
                                                        dtype=getattr(torch, dtype), attn_implementation="eager")
        config = self.model.config
        if config.model_type != "phi3" or config.hidden_size != 3072 or config.num_hidden_layers != 32:
            raise ValueError("Expected the pinned Phi-3 Mini model architecture")
        if not self.tokenizer.chat_template:
            raise ValueError("The Phi-3 tokenizer does not define a chat template")
        self.model.to(self.device).eval()
        self.layers = self.model.model.layers
        self.metadata = {"model": PHI_MODEL, "revision": revision, "device": device, "dtype": dtype, "seed": seed,
                         "max_gpu_mib": max_gpu_mib, "deterministic_decode": "greedy", "use_cache": True,
                         "torch": version("torch"), "transformers": version("transformers"), "config_sha256": PHI_CONFIG_SHA256,
                         "weight_shards_sha256": PHI_WEIGHT_SHARDS,
                         "chat_template_sha256": hashlib.sha256(self.tokenizer.chat_template.encode()).hexdigest(),
                         "eos_token_id": self.model.generation_config.eos_token_id,
                         "pad_token_id": self.model.generation_config.pad_token_id}

    def encode(self, prompt):
        return self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                                  add_generation_prompt=True, return_dict=False)

    def activations(self, prompt, layer):
        torch = self.torch
        capture = []

        def record(_module, _args, output):
            capture.append(residual_tensor(output)[0, -1].float().clone())

        tokens = torch.tensor([self.encode(prompt)], device=self.device)
        with torch.inference_mode(), ExitStack() as stack:
            stack.callback(self.layers[layer].register_forward_hook(record).remove)
            self.model.model(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False)
        [activation] = capture
        return activation

    def fit_edit(self, pairs, *, layer, operation, strength=None):
        torch = self.torch
        if not 0 <= layer < len(self.layers) or not pairs:
            raise ValueError("Fit requires paired prompts at an existing layer")
        if operation not in {"residual_projection", "residual_addition"}:
            raise ValueError(f"Unrecognized residual edit: {operation}")
        with torch.inference_mode():
            differences, reference = [], []
            for pair in pairs:
                instructed = self.activations(pair["instructed"], layer)
                plain = self.activations(pair["plain"], layer)
                differences.append(instructed - plain)
                reference.append(instructed)
            mean_direction = torch.stack(differences).mean(dim=0)
            norm = torch.linalg.vector_norm(mean_direction)
            if not torch.isfinite(norm).item() or norm.item() <= 1e-8:
                raise ValueError("The paired prompts did not produce a finite steering direction")
            direction = mean_direction / norm
            target = float(torch.stack(reference).mean(dim=0) @ direction) if strength is None else strength
            return {"layer": layer, "operation": operation, "direction": direction, "target": target}

    def run(self, tokens, edits, max_new_tokens, *, scale=1.0):
        torch = self.torch
        if len(tokens) + max_new_tokens > self.model.config.max_position_embeddings:
            raise ValueError("The prompt and generation budget exceed Phi-3's context length")
        ids = torch.tensor([tokens], device=self.device)
        measurements = [[] for _ in edits]

        def register(edit, values):
            def hook(_layer, _args, output):
                return edit_residual(torch, output, edit, scale, values)
            return self.layers[edit["layer"]].register_forward_hook(hook)

        with torch.inference_mode(), ExitStack() as stack:
            for edit, values in zip(edits, measurements, strict=True):
                stack.callback(register(edit, values).remove)
            output = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                         max_new_tokens=max_new_tokens, use_cache=True)[0].tolist()
        if output[:len(tokens)] != tokens or any(not values for values in measurements):
            raise RuntimeError("Generation changed the locked input tokens or did not visit a hook")
        sites = []
        for edit, values in zip(edits, measurements, strict=True):
            norm = torch.stack(values).amax().item()
            if not torch.isfinite(torch.tensor(norm)).item():
                raise RuntimeError("An edit produced a nonfinite residual change")
            sites.append({"layer": edit["layer"], "operation": edit["operation"],
                          "calls": len(values), "max_delta_norm": norm})
        generated = output[len(tokens):]
        eos = self.model.generation_config.eos_token_id
        eos_ids = eos if isinstance(eos, list) else [eos]
        return {"input_sha256": token_digest(tokens), "output_tokens": generated,
                "output": self.tokenizer.decode(generated, skip_special_tokens=True), "sites": sites,
                "hit_token_limit": len(generated) == max_new_tokens and generated[-1] not in eos_ids}
