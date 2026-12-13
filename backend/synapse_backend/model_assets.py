"""Pinned model assets shared by local and hosted Gemma workers."""

import os
from pathlib import Path

MODEL = "unsloth/gemma-3-1b-it"
MODEL_REVISION = "5b11413a10db4e486ef16a20101fd028f8f2499c"
MODEL_FILES = ("config.json", "generation_config.json", "model.safetensors",
               "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json")
TRANSCODER = ("mwhanna/gemma-scope-2-1b-it/transcoder_all/width_16k_l0_small"
              "@84d3897ff0782bb41d5b5f18adbed18711b23b2a")


def model_path():
    from huggingface_hub import hf_hub_download

    if override := os.environ.get("MODEL_DIR"):
        return Path(override).absolute()
    print(f"Preparing {MODEL} (about 2 GB on the first run).", flush=True)
    for name in MODEL_FILES:
        path = hf_hub_download(MODEL, name, revision=MODEL_REVISION, token=False)
    snapshot = Path(path).parent
    # Circuit Tracer uses the model name to recognize Gemma IT's prompt prefix.
    named = snapshot.parent.parent / "named-snapshots" / MODEL_REVISION / MODEL.rsplit("/", 1)[1]
    named.parent.mkdir(parents=True, exist_ok=True)
    try:
        named.symlink_to(snapshot, target_is_directory=True)
    except FileExistsError:
        if named.resolve() != snapshot.resolve():
            raise
    return named
