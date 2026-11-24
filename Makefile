UV ?= uv
RELATE ?= relate
STORE ?= data/graphs/demo/delay-v1.rl
ARTIFACT ?= backend/artifacts/delay
HOST ?= 127.0.0.1
PORT ?= 8000
DATASET_ID ?= synapse-update-delay-v1

.PHONY: demo demo-store
demo-store:
	RELATE="$(RELATE)" PYTHONPATH=.:backend $(UV) run --locked --project backend python -m graph.ingest "$(ARTIFACT)" "$(STORE)"

demo: demo-store
	RELATE="$(RELATE)" SYNAPSE_STORE_PATH="$(STORE)" SYNAPSE_DATASET_ID="$(DATASET_ID)" PYTHONPATH=.:backend $(UV) run --locked --project backend python -m uvicorn synapse_backend.api:create_app --factory --host "$(HOST)" --port "$(PORT)"
