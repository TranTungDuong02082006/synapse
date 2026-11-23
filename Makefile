# Synapse — build, run and smoke-test targets. Owner: deploy-server branch.
#
# Current stage: the stub API and the placeholder page from ops/ stand in for the real
# backend/, web/ and Relate store. When those land, swap WEB_DIR / the server command
# below, and keep the smoke targets as they are (they test the v1 contract, not the stub).

SHELL       := /bin/bash
PYTHON      ?= python3
PORT        ?= 8080
CHECK_PORT  ?= 18080
MISSING_PORT ?= 18081

FIXTURE     ?= ops/stub-api/fixtures/v1.json
WEB_DIR     ?= ops/web-placeholder
BUILD_DIR   := ops/build
BUILD_INFO  := $(BUILD_DIR)/build-info.json

SERVER_ARGS := --fixture $(FIXTURE) --web-dir $(WEB_DIR) --build-info $(BUILD_INFO)

.DEFAULT_GOAL := help
.PHONY: help check-env build-info demo smoke smoke-missing-data check clean

help: ## List targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-20s %s\n", $$1, $$2}'

check-env: ## Check required tools (Relate is optional until the real store lands)
	@ok=1; \
	for t in git curl $(PYTHON); do \
	  if command -v $$t >/dev/null 2>&1; then echo "  ok       $$t"; else echo "  MISSING  $$t"; ok=0; fi; \
	done; \
	$(PYTHON) -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' \
	  && echo "  ok       python >= 3.10" || { echo "  MISSING  python >= 3.10"; ok=0; }; \
	if command -v relate >/dev/null 2>&1; then echo "  ok       relate ($$(relate --version 2>/dev/null | head -n 1))"; \
	else echo "  warn     relate not installed (not needed for the stub stage)"; fi; \
	[ $$ok = 1 ] || { echo "Missing required tools, see ops/RUNBOOK.md"; exit 1; }

build-info: ## Write ops/build/build-info.json (git SHA, Relate version, dataset ID)
	@bash ops/scripts/build-info.sh $(FIXTURE) $(BUILD_INFO)

demo: check-env build-info ## Run the demo on http://127.0.0.1:8080 (override with PORT=...)
	@echo "Open http://127.0.0.1:$(PORT)"
	@$(PYTHON) ops/stub-api/server.py --port $(PORT) $(SERVER_ARGS)

smoke: build-info ## Start a server on CHECK_PORT and run the v1 contract smoke test
	@bash ops/scripts/with-server.sh $(CHECK_PORT) $(SERVER_ARGS) -- \
	  $(PYTHON) ops/smoke/smoke.py --base http://127.0.0.1:$(CHECK_PORT)

smoke-missing-data: ## Start a server with no data and check health and API return 503
	@bash ops/scripts/with-server.sh $(MISSING_PORT) --fixture $(BUILD_DIR)/does-not-exist.json --web-dir $(WEB_DIR) -- \
	  $(PYTHON) ops/smoke/smoke.py --base http://127.0.0.1:$(MISSING_PORT) --expect-unavailable

check: smoke smoke-missing-data ## Run all smoke tests

clean: ## Remove build outputs
	rm -rf $(BUILD_DIR)
