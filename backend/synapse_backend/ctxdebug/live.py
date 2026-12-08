"""Replay a user's own conversation through the open model and test fixes on it.

Everything here needs only forward passes of the chat model (no transcoder, no GPU required):

* what the model answers now, and whether that is the old or the new value;
* the removal test: take one turn out, replay, and see how far the answer margin moves;
* three edits, each replayed: repeat the correction before the question, add a "use the latest" note,
  and delete the turn whose removal helped most.

It is the same measurement the study uses as ground truth, applied to one conversation.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass

from .common import classify, delete_turns
from .tasks import Turn

MAX_TURNS = 24
MAX_TURN_CHARS = 1200
MAX_VALUE_CHARS = 60
MAX_TOKENS = 3000

GENERIC_NOTE = "Use the most recent information. "


class ReplayError(ValueError):
    """The input cannot be replayed; the message is safe to show to the user."""


class Busy(RuntimeError):
    """Another replay is holding the model."""


@dataclass(frozen=True)
class Request:
    turns: tuple[Turn, ...]
    old: str
    new: str
    correction: int | None


def _has(text: str, value: str) -> bool:
    return re.search(rf"\b{re.escape(value.lower())}\b", text.lower()) is not None


def parse(raw_turns, old: str, new: str, correction: int | None = None) -> Request:
    """Validate and normalise the input. Roles must alternate and the conversation must end on the user's question."""
    old, new = (old or "").strip(), (new or "").strip()
    if not old or not new:
        raise ReplayError("Give both the old value and the new value.")
    if old.lower() == new.lower():
        raise ReplayError("The old and new values are the same.")
    if max(len(old), len(new)) > MAX_VALUE_CHARS:
        raise ReplayError(f"Values must be {MAX_VALUE_CHARS} characters or fewer.")
    if not isinstance(raw_turns, list) or len(raw_turns) < 3:
        raise ReplayError("Paste at least three turns: the first statement, the correction and the final question.")
    if len(raw_turns) > MAX_TURNS:
        raise ReplayError(f"At most {MAX_TURNS} turns can be replayed.")
    turns = []
    for n, item in enumerate(raw_turns):
        role, text = (item.get("role") if isinstance(item, dict) else None), (item.get("text") if isinstance(item, dict) else None)
        text = (text or "").strip()
        if role not in ("user", "assistant") or not text:
            raise ReplayError(f"Turn {n + 1} needs a role (user or assistant) and some text.")
        if len(text) > MAX_TURN_CHARS:
            raise ReplayError(f"Turn {n + 1} is longer than {MAX_TURN_CHARS} characters.")
        if role != ("user" if n % 2 == 0 else "assistant"):
            raise ReplayError(f"Turn {n + 1} should be from the {'user' if n % 2 == 0 else 'assistant'}: turns must alternate, starting with the user.")
        turns.append(Turn(role, text, "turn"))
    if turns[-1].role != "user":
        raise ReplayError("The conversation must end with the user's question.")
    last = len(turns) - 1
    if correction is None:
        correction = _find_correction(turns, old, new)
    elif not (isinstance(correction, int) and 0 <= correction < last and turns[correction].role == "user"):
        raise ReplayError("The correction must be one of the user's earlier turns.")
    return Request(tuple(turns), old, new, correction)


def _find_correction(turns, old, new):
    """The user turn that first states the new value after the old one has appeared."""
    seen_old = False
    for i, t in enumerate(turns[:-1]):
        seen_old = seen_old or _has(t.text, old)
        if t.role == "user" and seen_old and _has(t.text, new) and i > 0:
            return i
    return None


class Replayer:
    """Loads the model once and serves one replay at a time."""

    def __init__(self, model_path: str, device: str | None = None, dtype: str | None = None):
        from .lm import ChatLM, pick_device  # imported late: torch is optional

        self.device = pick_device(device)
        self.lm = ChatLM(model_path, self.device, dtype or ("float32" if self.device == "cpu" else "bfloat16"))
        self.model_path = model_path
        self.lock = threading.Lock()

    def _ask(self, turns, new_id, old_id):
        rendered = self.lm.render(tuple(turns))
        if rendered.input_ids.shape[1] > MAX_TOKENS:
            raise ReplayError("That conversation is too long for the open model. Shorten the turns.")
        reply = self.lm.generate(rendered.input_ids)
        margin = self.lm.margin(rendered.input_ids, new_id, old_id)
        return reply, margin

    def analyse(self, req: Request, wait: float = 45.0) -> dict:
        if not self.lock.acquire(timeout=wait):
            raise Busy("Other replays are queued. Try again in a moment.")
        try:
            return self._analyse(req)
        finally:
            self.lock.release()

    def _analyse(self, req: Request) -> dict:
        started = time.time()
        lm = self.lm
        new_id, old_id = lm.first_token(req.new), lm.first_token(req.old)
        if new_id == old_id:
            raise ReplayError("The old and new values begin with the same token, so their answers cannot be told apart. Use more distinct values.")
        turns = list(req.turns)
        reply, margin = self._ask(turns, new_id, old_id)
        label = classify(reply, req.old, req.new)
        leans = "old" if margin < 0 else "new"
        sign = -1.0 if leans == "old" else 1.0

        removal = []
        for i in range(len(turns) - 1):
            ids = lm.render(lm.ablate(tuple(turns), i)).input_ids
            m_i = lm.margin(ids, new_id, old_id)
            removal.append({"idx": i, "effect": round(sign * (margin - m_i), 3), "margin_without": round(m_i, 3),
                            "flips": (m_i < 0) != (margin < 0)})
        top = max((r["effect"] for r in removal), default=0.0)
        for r in removal:
            r["share"] = round(max(r["effect"], 0.0) / top, 3) if top > 0 else 0.0

        # When removing almost any single turn flips the answer, the model is fragile here and the ranking says little.
        flipped = sum(r["flips"] for r in removal)
        fragile = flipped >= max(3, round(0.4 * len(removal)))
        stale = label == "old"
        fixes = []
        if stale or label == "other":
            question = turns[-1]
            correction = turns[req.correction] if req.correction is not None else None

            def edited(label_key, title, edit, how):
                r, m = self._ask(edit, new_id, old_id)
                got = classify(r, req.old, req.new)
                fixes.append({"key": label_key, "title": title, "how": how, "reply": r, "answer": got, "fixed": got == "new",
                              "margin": round(m, 3), "question": edit[-1].text if edit[-1] is not question else None})

            if correction is not None:
                edited("restate_correction", "Repeat the correction right before the question",
                       turns[:-1] + [Turn(question.role, f"{correction.text} {question.text}", question.kind)],
                       "Put the user's correction in front of the final question.")
            edited("generic_note", "Add a note: use the most recent information",
                   turns[:-1] + [Turn(question.role, GENERIC_NOTE + question.text, question.kind)],
                   "Prefix the final question with a short reminder.")
            best = max(removal, key=lambda r: r["effect"], default=None)
            if best and best["effect"] > 0:
                cut = delete_turns(turns, [best["idx"]])
                if len(cut) < len(turns):
                    edited("delete_top_removal", f"Delete turn {best['idx'] + 1}, the one whose removal moved the answer most", cut,
                           "Take that turn (and the reply that goes with it) out of the history.")
                    fixes[-1]["question"] = None
                    fixes[-1]["deleted"] = best["idx"]
        return {
            "answer": reply, "label": label, "leans": leans, "margin": round(margin, 3), "stale": stale,
            "old": req.old, "new": req.new, "correction": req.correction,
            "turns": [{"idx": i, "role": t.role, "text": t.text} for i, t in enumerate(turns)],
            "removal": removal, "fragile": fragile, "flipped": flipped, "fixes": fixes,
            "model": self.model_path.rstrip("/").split("/")[-1], "device": self.device,
            "seconds": round(time.time() - started, 1),
        }


EXAMPLES = (
    ("appointment", "A dentist appointment moved from Sunday to Monday", "appointment_day-001"),
    ("shipping", "A shipping service changed after a long chat", "shipping_service-014"),
)


def record_examples(model_path: str, bundle_dir: str) -> int:
    """Replay the example conversations once and store the results next to the bundle.

    A deployment without the model can then still show a real, recorded result for them.
    """
    import json
    from pathlib import Path

    bundle = json.loads((Path(bundle_dir) / "bundle.json").read_text())
    by_id = {c["id"]: c for c in bundle["conversations"]}
    replayer = Replayer(model_path)
    out = []
    for key, title, case_id in EXAMPLES:
        c = by_id[case_id]
        turns = [{"role": t["role"], "text": t["text"]} for t in c["turns"]]
        result = replayer.analyse(parse(turns, c["old"], c["new"]))
        out.append({"id": key, "title": title, "turns": turns, "old": c["old"], "new": c["new"], "result": result})
    (Path(bundle_dir) / "live-examples.json").write_text(json.dumps(out, indent=1))
    return len(out)


if __name__ == "__main__":  # python -m synapse_backend.ctxdebug.live MODEL_DIR BUNDLE_DIR
    import sys

    print("recorded", record_examples(sys.argv[1], sys.argv[2]), "examples")
