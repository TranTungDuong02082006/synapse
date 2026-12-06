# Synapse — Ops runbook

Owner: Mingpham (`deploy-server`). Tasks OPS-1 and OPS-2 in [the MVP roadmap](../docs/03-mvp-implementation-roadmap.md).

> **Stage: measured local demo.** `make demo` imports the eight-case release artifact into Relate and serves the real API and Timeline together. `make demo-stub` serves the development fixture.

## Supported environment

| | Stub stage (now) | Release (target) |
|---|---|---|
| OS | macOS arm64 (tested: macOS 15.5) | macOS arm64, Linux x86_64/arm64 — confirm at kickoff |
| Python | ≥ 3.10, standard library only | ≥ 3.11 with `uv` (backend `pyproject.toml`) |
| Node | not needed | not needed to serve the static Timeline |
| Relate | **v1.2.0** (optional at this stage) | `relate-db==1.2.0` via the Backend lockfile |
| GPU / model weights / API key | not needed | not needed |

## Install prerequisites

**Relate is not in this repo.** The binary and any local clones of the Relate source stay on each
machine (`.gitignore` excludes `/relate/`, `/relate-ideas/`, `*.rl` and `/atlas/`). For the CLI fallback, install Relate v1.2.0. The Makefile finds it in this order:

1. `RELATE=/path/to/relate` if you set it (for a custom CLI installation)
2. `relate` on your `PATH`
3. `~/.local/bin/relate`, where the official installer puts it. This works right after
   installing, even before you open a new terminal or edit your shell profile.

`make check-env` shows the path it found and warns when the version is not the pinned one.

```bash
# Relate CLI (macOS / Linux) — read the script before running it
curl -sSfLo /tmp/relate-install.sh https://relatedb.ai/install.sh
less /tmp/relate-install.sh
bash /tmp/relate-install.sh            # installs to ~/.local/bin/relate
export PATH="$HOME/.local/bin:$PATH"   # add to ~/.zshrc if not already there
relate --version                      # must print: Relate v1.2.0
```

**Pinned version: Relate v1.2.0** (installed and checked on 23/11/2026, macOS arm64).
Everyone on the team, the clean-checkout test and the release use this version.

- The installer always fetches the *latest* release. If `relate --version` prints anything other than v1.2.0, tell the team before you continue.
- Don't run `relate upgrade` on your own. Upgrading is a team decision; when it happens, update the pin here in the same PR.
- To get exactly v1.2.0, download `relate-<os>-<arch>` and `SHA256SUMS` from the [v1.2.0 release](https://github.com/relatedb/relate/releases/tag/v1.2.0), check the binary with `shasum -a 256 -c`, and put it at `~/.local/bin/relate`.
- Relate sends anonymous usage metrics by default. Turn them off with `relate telemetry off` if you prefer.

Then check the tools:

```bash
make check-env
```

## Commands

| Command | What it does |
|---|---|
| `make help` | List targets |
| `make check-env` | Check git, curl, Python ≥ 3.10, and find Relate (warn if it is missing or not v1.2.0). `REQUIRE_RELATE=1` makes a missing Relate an error; use this for the CLI fallback |
| `make build-info` | Write `ops/build/build-info.json` with the Git SHA, a dirty flag, the Relate version and the dataset ID |
| `make demo` | Build a verified DB-2 store and serve the web app and API at http://127.0.0.1:8000 |
| `make demo-store` | Build the same store and print its verified staging directory |
| `make demo-legacy` | Import and serve using the original CLI adapter |
| `make smoke` | Start the fixture server on port 18080 and run the v1 contract smoke test against it |
| `make smoke-missing-data` | Start a server with no data on port 18081 and check that `/healthz` and the API return `503` |
| `make check` | Both smoke tests |
| `make clean` | Remove `ops/build/` |

The smoke test also runs against any running server:

```bash
python3 ops/smoke/smoke.py --base http://127.0.0.1:8000 --release
```

It discovers case and feature IDs from `/api/v1/cases`, so it works on real data unchanged.

## What the stub implements (v1 contract)

The stub follows the backend's contract on the `ai-backend` branch (commit `60fe37b`):
`backend/contracts/http-v1.example.json` is copied verbatim as `ops/stub-api/fixtures/v1.json`, and
the ID and error rules mirror `backend/synapse_backend/api.py`. When the backend changes its
example, copy it again: `git show origin/ai-backend:backend/contracts/http-v1.example.json > ops/stub-api/fixtures/v1.json`.

| Request | Response |
|---|---|
| `GET /healthz` | `200 {"status":"ready","dataset_id"}` once data is loaded; `503 {code, message}` otherwise. The stub also returns `build` (see open items) |
| `GET /api/v1/cases` | `[{case_id, title, correct}]`, `[]` when empty |
| `GET /api/v1/cases/{case_id}` | `case_id, title, correct, actual_answer, expected_answer, turns[], old_fact, new_fact, eta, paths[], evidence[]` |
| `GET /api/v1/cases/{case_id}/features/{feature_id}/related` | Other cases with that feature on a published path, each once and excluding the source case. A known feature off the source paths returns `200 []`. Unknown cases or features return `404`. |
| Errors | `{code, message}`: `400 invalid_id` (IDs must match `[A-Za-z0-9_-]{1,128}`), `404 case_not_found` / `case_or_feature_not_found`, `503 store_unavailable`, `405` non-GET (stub only) |
| Anything else | Static files from `WEB_DIR`; unknown routes without a file extension fall back to `index.html` (stub only) |

## Smoke test modes

| Flags | Use |
|---|---|
| _(none)_ | Contract check. Missing MVP data (fail+correct pair, shared feature) is a warning |
| `--release` | Same, but missing MVP data fails. Use for the final gate |
| `--api-only` | Skip the same-origin web page check, for the backend running alone |
| `--expect-unavailable` | Check `/healthz` and the API return `503` |

Verified on 23/11 against the real FastAPI app from `ai-backend@60fe37b` with an in-memory adapter over
its example: `--api-only --release` passes; a missing store and a wrong `SYNAPSE_DATASET_ID` both give `503`.

## Real backend and the verified store

`make demo` launches FastAPI with the freshly verified `atlas.rl` and serves `web/` on the same origin. Use `make demo-store` to inspect a store and its manifest before pointing a deployment at it. The default eight-hop policy preserves the measured demo path. Use a distinct staging directory for each build and publish its verified store and manifest together.

To attach an existing verified store from that build, use the same dataset ID:

```bash
uv sync --locked --project backend
PYTHONPATH=.:backend SYNAPSE_STORE_PATH=path/to/atlas.rl \
  SYNAPSE_DATASET_ID=synapse-update-delay-expanded-v1 \
  uv run --locked --project backend python -m uvicorn synapse_backend.api:create_app \
  --factory --host 127.0.0.1
```

## Open items to raise with the team

- **Build stamp in `/healthz`:** ask AI/backend to add an optional `build` field (Git SHA, Relate version) to the `Health` model, or serve `build-info.json` as a static file, so a running release proves its revision.
- **Python:** the backend needs ≥ 3.11 and `uv`; the stub runs on ≥ 3.10.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `/healthz` returns 503, log says `fixture not found` | The data file path is wrong or the dataset was not fetched. Check `FIXTURE=` |
| `/healthz` returns 503, log says `fixture invalid` | The file is not in the `http-v1.example.json` shape (`dataset_id`, `cases`, `details`) |
| `Address already in use` | Check the port with `lsof -i :8000`, or run `PORT=9000 make demo` |
| `relate: command not found` | `~/.local/bin` is not on `PATH` (see Install) |
| `build-info.json` shows `"git_dirty": true` | Uncommitted changes. Release builds must be built from a clean commit |

## Release procedure (to fill in at the integration gate)

- [ ] Real data package: download URL, checksum, `dataset_id`
- [ ] Real start command: Relate store + `backend/` API + `web/` build on one origin
- [ ] Clean-checkout run by a reviewer (dk0z), with the log attached
- [ ] Hosting target and deploy command (not decided yet)
- [ ] Release SHA and dataset ID recorded in [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md)
