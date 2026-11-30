"""Build the offsets catalog with the original Gemma tokenizer and measured splits.

From the repo root, run with tokenizers installed:
PYTHONPATH=.:backend python backend/scripts/build_recorded_text.py /path/to/tokenizer.json
"""

import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

from graph.recorded_text import conversation_key
from synapse_backend.trace_text import align_tokens

TOKENIZER_REVISION = "kaggle:google/gemma-3/transformers/gemma-3-1b-it/1"
TOKENIZER_SHA256 = "7d4046bf0505a327dd5a0abbb427ecd4fc82f99c2ceaa170bc61ecde12809b0c"
ROOT = Path(__file__).resolve().parents[2]


def tokenize_recording(tokenizer, case):
    prompt = "<bos>"
    boundaries = []
    for turn in case["turns"]:
        role = "model" if turn["role"] == "assistant" else turn["role"]
        prompt += f"<start_of_turn>{role}\n"
        start = len(prompt)
        prompt += turn["text"]
        boundaries.append((start, len(prompt)))
        prompt += "<end_of_turn>\n"
    encoded = tokenizer.encode(prompt + "<start_of_turn>model\n", add_special_tokens=False)
    if encoded.ids != case["input_token_ids"]:
        raise ValueError(f"Tokenizer and rendered chat do not reproduce {case['case_id']}")
    spans = align_tokens(encoded.offsets, boundaries)
    for index, turn in enumerate(case["turns"]):
        positions = [position for position, span in spans.items() if span[0] == index]
        if positions != list(range(turn["span"]["start"], turn["span"]["end"])):
            raise ValueError(f"Token offsets do not reproduce the spans in {case['case_id']}")
    return {position: [encoded.ids[position], *span] for position, span in spans.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.tokenizer.read_bytes()).hexdigest() != TOKENIZER_SHA256:
        raise ValueError("Expected tokenizer.json from the original Gemma checkpoint")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    conversations = {}
    for path in sorted((ROOT / "backend/artifacts").glob("*/dataset-v1.json")):
        source = json.loads(path.read_text(encoding="utf-8"))
        if source["tokenizer"]["revision"] != TOKENIZER_REVISION:
            raise ValueError(f"Unexpected tokenizer revision in {path}")
        for case in source["cases"]:
            conversations[conversation_key(case["turns"])] = tokenize_recording(tokenizer, case)
    catalog = {"tokenizer": TOKENIZER_REVISION, "tokenizer_sha256": TOKENIZER_SHA256,
               "conversations": conversations}
    content = json.dumps(catalog, separators=(",", ":"))
    (ROOT / "graph/recorded_text.json").write_text(content + "\n", encoding="utf-8")
    print(f"Verified {len(conversations)} recorded conversations")


if __name__ == "__main__":
    main()
