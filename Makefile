# --- Measured demo with the verified Relate DB-2 release ---
UV ?= uv
ARTIFACT ?= backend/artifacts/delay-expanded
RELEASES ?= data/graphs/demo
STORE ?= data/graphs/demo/delay-expanded-v1.rl
HOST ?= 127.0.0.1
PORT ?= 8000
DATASET_ID ?= synapse-update-delay-expanded-v1
DB2_HOPS ?= 8

CTX_ARTIFACT ?= backend/artifacts/ctxdebug
CTX_STORE ?= data/graphs/ctxdebug/ctxdebug-v1.rl

MODEL_DIR ?= data/models/gemma-3-1b-it
LIVE_DEVICE ?= cuda
LIVE_DTYPE ?= $(if $(filter mps,$(LIVE_DEVICE)),bfloat16,float32)
LIVE_TRANSCODER ?= mwhanna/gemma-scope-2-1b-it/transcoder_all/width_16k_l0_small
RUN ?= data/ctxdebug/runs/study
PER_FAMILY ?= 120
EXPERIMENT = PYTHONPATH=.:backend $(UV) run --project backend --extra experiments --extra trace python -m synapse_backend.ctxdebug

DB2_STAGE = PYTHONPATH=.:backend $(UV) run --locked --project backend python -m graph.importer --db2 $(DB2_HOPS) --bundle "$(ARTIFACT)" --releases "$(RELEASES)"
SERVE_DEMO = SYNAPSE_CTX_STORE="$(CTX_STORE)" SYNAPSE_CTX_BUNDLE="$(CTX_ARTIFACT)" SYNAPSE_DATASET_ID="$(DATASET_ID)" PYTHONPATH=.:backend $(UV) run --locked --project backend python -m uvicorn synapse_backend.api:create_app --factory --host "$(HOST)" --port "$(PORT)"

.PHONY: demo demo-live demo-chat demo-store demo-ctx-store demo-legacy study release-bundle verify
demo-store: ## Build a verified DB-2 store and print its staging directory
	$(DB2_STAGE)

demo-ctx-store: ## Build the context-debugger Relate store from the release bundle
	RELATE="$(or $(RELATE),relate)" PYTHONPATH=.:backend $(UV) run --locked --project backend python -m graph.ctxdebug_build "$(CTX_ARTIFACT)" "$(CTX_STORE)"

demo: demo-ctx-store ## Build both stores and serve the demo on http://$(HOST):$(PORT) (default 8000)
	stage="$$($(DB2_STAGE))" && \
		RELATE="$(or $(RELATE),relate)" SYNAPSE_STORE_FORMAT=db2 SYNAPSE_STORE_PATH="$$stage/atlas.rl" $(SERVE_DEMO)

SERVE_LIVE = SYNAPSE_CTX_MODEL="$(MODEL_DIR)" $(subst run --locked --project backend,run --locked --project backend --extra experiments,$(SERVE_DEMO))

demo-live: demo-ctx-store ## Like demo, and also replay your own conversation (needs Gemma 3 1B IT in MODEL_DIR; see README)
	@test -f "$(MODEL_DIR)/config.json" || { echo "No model at $(MODEL_DIR). Download it first (README: Try your own conversation)."; exit 1; }
	stage="$$($(DB2_STAGE))" && \
		RELATE="$(or $(RELATE),relate)" SYNAPSE_STORE_FORMAT=db2 SYNAPSE_STORE_PATH="$$stage/atlas.rl" $(SERVE_LIVE)

demo-chat: demo-ctx-store ## Serve Try yours with live chat and attribution tracing (defaults to CUDA)
	@test -f "$(MODEL_DIR)/config.json" || { echo "No model at $(MODEL_DIR). Download it first (README: Try your own conversation)."; exit 1; }
	stage="$$($(DB2_STAGE))" && \
		RELATE="$(or $(RELATE),relate)" SYNAPSE_STORE_FORMAT=db2 SYNAPSE_STORE_PATH="$$stage/atlas.rl" \
		SYNAPSE_LIVE_MODEL_DIR="$(MODEL_DIR)" SYNAPSE_LIVE_TRANSCODER="$(LIVE_TRANSCODER)" \
		SYNAPSE_LIVE_DEVICE="$(LIVE_DEVICE)" SYNAPSE_LIVE_DTYPE="$(LIVE_DTYPE)" \
		$(subst --extra experiments,--extra experiments --extra trace,$(SERVE_LIVE))

demo-legacy: demo-ctx-store ## Run the demo with the original CLI importer and store adapter
	RELATE="$(or $(RELATE),relate)" PYTHONPATH=.:backend $(UV) run --locked --project backend python -m graph.ingest "$(ARTIFACT)" "$(STORE)"
	RELATE="$(or $(RELATE),relate)" SYNAPSE_STORE_FORMAT=legacy SYNAPSE_STORE_PATH="$(STORE)" $(SERVE_DEMO)

# Find the Relate CLI via $RELATE, PATH or ~/.local/bin.
RELATE := $(shell bash ops/scripts/find-relate.sh)
export RELATE

.DEFAULT_GOAL := help
.PHONY: help check-env

help: ## List targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-20s %s\n", $$1, $$2}'

check-env: ## Check uv and the pinned Relate CLI
	@$(UV) --version
	@test -n "$(RELATE)" || { echo "Install Relate CLI v1.2.0 (see README.md)."; exit 1; }
	@"$(RELATE)" --version | grep -F 'Relate v1.2.0' || { echo "Expected Relate CLI v1.2.0 (see README.md)."; exit 1; }

# --- Re-run the context-debugging study (Apple Silicon or CUDA; needs the Gemma 3 1B IT weights in MODEL_DIR) ---
study: ## Behaviour, removal test, attribution traces and repairs for RUN (hours; resumable)
	$(EXPERIMENT).behavior --model $(MODEL_DIR) --out $(RUN) --per-family $(PER_FAMILY)
	$(EXPERIMENT).diagnose --model $(MODEL_DIR) --run $(RUN)
	$(EXPERIMENT).trace_study --model $(MODEL_DIR) --run $(RUN)
	$(EXPERIMENT).repair --model $(MODEL_DIR) --run $(RUN) --traced-only

release-bundle: ## Package RUN as the release bundle, build its Relate store and the signature test
	$(EXPERIMENT).export_bundle $(RUN) $(CTX_ARTIFACT)
	RELATE="$(or $(RELATE),relate)" PYTHONPATH=.:backend $(UV) run --project backend python -m graph.ctxdebug_build $(CTX_ARTIFACT) $(CTX_STORE)
	RELATE="$(or $(RELATE),relate)" PYTHONPATH=.:backend $(UV) run --project backend python -m graph.ctxdebug_signature $(CTX_ARTIFACT) $(CTX_STORE)

verify: ## Unit tests, then the API smoke test against a running demo (PORT)
	PYTHONPATH=.:backend $(UV) run --locked --project backend python -m pytest backend/tests -q
	python3 ops/smoke/ctx_smoke.py --base http://$(HOST):$(PORT)
