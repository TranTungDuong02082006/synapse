"""Deploy the Synapse live analysis API as a Modal T4 web function."""

import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
KEEP_WARM = os.environ.get("SYNAPSE_KEEP_T4_WARM") == "1"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu126")
    .uv_pip_install(
        "fastapi>=0.115,<1",
        "transformers==4.57.3",
        "circuit-tracer==0.5.4",
        "nnsight==0.8.3",
        "accelerate>=1.0",
    )
    .env({
        "HF_HOME": "/opt/synapse/models",
        "PYTHONPATH": "/opt/synapse",
        "SYNAPSE_LIVE_DEVICE": "cuda",
        "SYNAPSE_LIVE_DTYPE": "float16",
    })
    .add_local_file(
        ROOT / "backend/synapse_backend/model_assets.py",
        "/opt/synapse/model_assets.py",
        copy=True,
    )
    .run_commands("python -c 'from model_assets import model_path; model_path()'")
    .add_local_dir(
        ROOT / "backend/synapse_backend",
        "/opt/synapse/synapse_backend",
        ignore=["__pycache__", "*.pyc"],
    )
    .add_local_dir(
        ROOT / "graph",
        "/opt/synapse/graph",
        ignore=["__pycache__", "*.pyc", "tests"],
    )
)

app = modal.App("synapse-live")


@app.cls(
    image=image,
    gpu="T4",
    cpu=2.0,
    memory=12288,
    min_containers=int(KEEP_WARM),
    max_containers=1,
    scaledown_window=300,
    timeout=150,
)
@modal.concurrent(max_inputs=8)
class Gemma:
    @modal.enter()
    def load_model(self):
        import torch

        from synapse_backend.live_worker import LiveWorker
        from synapse_backend.model_assets import TRANSCODER, model_path

        self.worker = LiveWorker(
            str(model_path()), TRANSCODER, local_trace=True, trace_dtype=torch.float32
        )
        self.gpu_name = torch.cuda.get_device_name(self.worker.device)
        print(f"Gemma ready on {self.gpu_name}", flush=True)

    @modal.asgi_app(label="synapse-live", requires_proxy_auth=True)
    def api(self):
        from fastapi import FastAPI

        from synapse_backend.analysis import install_analysis_routes

        api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
        install_analysis_routes(api, self.worker)

        @api.get("/healthz")
        def health():
            return {"status": "ready", "gpu": self.gpu_name, **self.worker.runtime_status()}

        return api
