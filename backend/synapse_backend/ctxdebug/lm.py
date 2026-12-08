"""Thin wrapper around a local chat model: render a conversation, locate each turn's tokens,
read the answer logits and generate a short reply."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .common import classify  # noqa: F401  (re-exported for callers that already import it from here)
from .tasks import Turn

PLACEHOLDER = "(omitted)"


@dataclass
class Rendered:
    input_ids: torch.Tensor  # [1, n]
    spans: list[tuple[int, int]]  # token span of every turn, in order
    text: str


def pick_device(name: str | None = None) -> str:
    if name:
        return name
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


class ChatLM:
    def __init__(self, path: str, device: str | None = None, dtype: str = "bfloat16"):
        self.device = pick_device(device)
        self.dtype = getattr(torch, dtype)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=self.dtype, attn_implementation="eager")
        self.model.to(self.device).eval()
        self.path = path

    # -- rendering ---------------------------------------------------------------
    def _text(self, turns, generation_prompt: bool) -> str:
        msgs = [{"role": t.role, "content": t.text} for t in turns]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=generation_prompt)

    def render(self, turns: tuple[Turn, ...]) -> Rendered:
        full = self._text(turns, True)
        ids = self.tok(full, add_special_tokens=False, return_tensors="pt")["input_ids"]
        spans, previous = [], 0
        for i in range(len(turns)):
            prefix = self._text(turns[: i + 1], False)
            if not full.startswith(prefix):
                raise ValueError("chat template is not prefix-stable")
            end = len(self.tok(prefix, add_special_tokens=False)["input_ids"])
            spans.append((previous, end))
            previous = end
        return Rendered(ids.to(self.device), spans, full)

    def ablate(self, turns: tuple[Turn, ...], index: int) -> tuple[Turn, ...]:
        out = list(turns)
        out[index] = Turn(out[index].role, PLACEHOLDER, out[index].kind)
        return tuple(out)

    # -- model reads -------------------------------------------------------------
    def first_token(self, value: str) -> int:
        return self.tok(value, add_special_tokens=False)["input_ids"][0]

    @torch.no_grad()
    def last_logits(self, ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=ids).logits[0, -1].float().cpu()

    def margin(self, ids: torch.Tensor, new_id: int, old_id: int) -> float:
        logits = self.last_logits(ids)
        return float(logits[new_id] - logits[old_id])

    @torch.no_grad()
    def generate(self, ids: torch.Tensor, max_new_tokens: int = 10) -> str:
        out = self.model.generate(input_ids=ids, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
