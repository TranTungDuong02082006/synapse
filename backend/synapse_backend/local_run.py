"""Prepare the release stores and serve Synapse from the local launcher."""

import argparse
import fcntl
import logging
import os
from pathlib import Path

import uvicorn

from graph import ctxdebug_build
from graph.importer import build_staging

from .api import create_app
from .model_assets import TRANSCODER, model_path

LOGGER = logging.getLogger(__name__)


def start_worker(requested):
    import torch

    from .live_worker import LiveWorker

    checkpoint = model_path()
    transcoder = os.environ.get("LIVE_TRANSCODER", TRANSCODER)
    if requested == "auto":
        candidates = [device for device, available in
                      (("cuda", torch.cuda.is_available()), ("mps", torch.backends.mps.is_available()))
                      if available]
        candidates.append("cpu")
    else:
        candidates = [requested]

    for device in candidates:
        os.environ["SYNAPSE_LIVE_DEVICE"] = device
        try:
            dtype = "float32"
            if device == "cuda":
                dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
            elif device == "mps":
                dtype = "bfloat16"
            os.environ["SYNAPSE_LIVE_DTYPE"] = dtype
            print(f"Loading Gemma on {device} ({dtype}).", flush=True)
            value = torch.ones((2, 2), dtype=getattr(torch, dtype), device=device)
            (value @ value).sum().item()
            worker = LiveWorker(str(checkpoint), transcoder, local_trace=True)
        except RuntimeError as error:
            if requested != "auto" or device == "cpu":
                raise
            LOGGER.warning("%s failed to initialize (%s). Trying another device.", device, error)
        else:
            return worker
        if device == "cuda":
            torch.cuda.empty_cache()
        elif device == "mps":
            torch.mps.empty_cache()


def prepare_stores():
    ctx_bundle = Path("backend/artifacts/ctxdebug").resolve()
    ctx_dir = Path("data/graphs/ctxdebug").resolve()
    ctx_dir.mkdir(parents=True, exist_ok=True)
    stamp = ctxdebug_build.verify(ctx_bundle)
    ctx_store = ctx_dir / f"ctxdebug-{stamp[:16]}.rl"
    with (ctx_dir / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ctxdebug_build.build(ctx_bundle, ctx_store, stamp)
        stage = build_staging("backend/artifacts/delay-expanded", "data/graphs/demo", max_hops=8, reuse_db2=True)
    os.environ.update(
        SYNAPSE_CTX_STORE=str(ctx_store),
        SYNAPSE_CTX_BUNDLE=str(ctx_bundle),
        SYNAPSE_DATASET_ID="synapse-update-delay-expanded-v1",
        SYNAPSE_STORE_FORMAT="db2",
        SYNAPSE_STORE_PATH=str(stage.resolve() / "atlas.rl"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--study", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    prepare_stores()
    worker = None if args.study else start_worker(args.device)
    entry = "/debug.html" if args.study else "/debug.html#try"
    app = create_app(analysis_worker=worker, landing_page=entry)
    print(f"Open http://127.0.0.1:{args.port}{entry}", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
