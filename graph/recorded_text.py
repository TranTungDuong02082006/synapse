"""Read verified chat offsets for the measured recordings shipped with Synapse."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path


def conversation_key(turns):
    material = [
        [turn["role"], turn["text"], turn["span"]["start"], turn["span"]["end"]]
        for turn in turns
    ]
    return hashlib.sha256(json.dumps(material, separators=(",", ":")).encode()).hexdigest()


@lru_cache(maxsize=1)
def _catalog():
    path = Path(__file__).with_name("recorded_text.json")
    return json.loads(path.read_text(encoding="utf-8"))["conversations"]


def recorded_spans(turns, nodes):
    rows = _catalog().get(conversation_key(turns), {})
    # A position must still match the measured token if the store exposes its embedding.
    token_ids = {node.position: node.token_id for node in nodes if node.kind == "embedding"}
    return {
        int(position): (turn_index, start, end)
        for position, (token_id, turn_index, start, end) in rows.items()
        if token_ids.get(int(position), token_id) == token_id
    }
