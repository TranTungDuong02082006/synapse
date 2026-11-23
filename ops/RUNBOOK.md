# Synapse — Ops runbook

Owner: Mingpham (`deploy-server`). Tasks OPS-1 and OPS-2 in [the MVP roadmap](../docs/03-mvp-implementation-roadmap.md).

> **Stage: stub.** `make demo` currently serves a placeholder page and a stub API from a synthetic fixture.
> The real `web/` build, `backend/` API and Relate store replace them at the integration gate.
> The fixture is dev/test only and must never ship as demo data.

## Supported environment

| | Stub stage (now) | Release (target) |
|---|---|---|
| OS | macOS arm64 (tested: macOS 15.5) | macOS arm64, Linux x86_64/arm64 — confirm at kickoff |
| Python | ≥ 3.10, standard library only | TBD by `backend/` (`uv` expected) |
| Node | not needed | TBD by `web/` |
| Relate CLI | optional | required, pinned version recorded in `build-info.json` |
| GPU / model weights / API key | not needed | not needed |

## Install prerequisites

```bash
# Relate CLI (macOS / Linux) — read the script before running it
curl -sSfLo /tmp/relate-install.sh https://relatedb.ai/install.sh
less /tmp/relate-install.sh
bash /tmp/relate-install.sh            # installs to ~/.local/bin/relate
export PATH="$HOME/.local/bin:$PATH"   # add to ~/.zshrc if not already there
relate --version
```

Then check the tools:

```bash
make check-env
```

## Commands

| Command | What it does |
|---|---|
| `make help` | List targets |
| `make check-env` | Check git, curl, Python ≥ 3.10; warn if Relate is missing |
| `make build-info` | Write `ops/build/build-info.json` with the Git SHA, a dirty flag, the Relate version and the dataset ID |
| `make demo` | Serve the web page and the API on one origin at http://127.0.0.1:8080 (`PORT=9000 make demo` to change it) |
| `make smoke` | Start a server on port 18080 and run the v1 contract smoke test against it |
| `make smoke-missing-data` | Start a server with no data on port 18081 and check that `/healthz` and the API return `503` |
| `make check` | Both smoke tests |
| `make clean` | Remove `ops/build/` |

The smoke test also runs against any running server:

```bash
python3 ops/smoke/smoke.py --base http://127.0.0.1:8080
```

It discovers case and feature IDs from `/api/v1/cases`, so it works on real data unchanged.

## What the stub implements (v1 contract, draft)

| Request | Response |
|---|---|
| `GET /healthz` | `200 {"status":"ok","dataset_id","build"}` once data is loaded; `503 {"status":"unavailable","code","message"}` otherwise |
| `GET /api/v1/cases` | `[{case_id, title, correct}]`, `[]` when empty |
| `GET /api/v1/cases/{case_id}` | Turns, `old_fact` / `new_fact`, `answer`, `eta`, `paths`, `evidence` |
| `GET /api/v1/cases/{case_id}/features/{feature_id}/related` | Other cases with that feature on a published path, each once, current case excluded |
| Errors | `{code, message}`: `400` malformed ID, `404` unknown ID, `503` store not ready, `405` non-GET |
| Anything else | Static files from `WEB_DIR`; unknown routes without a file extension fall back to `index.html` |

**Draft choices to confirm at kickoff** (change them in `ops/stub-api/server.py` and the fixture in the same PR as the contract doc):
- `case_id` format: `^[a-z0-9][a-z0-9_-]{0,63}$`, e.g. `update-001`
- `feature_id` format: `<transcoder>:<layer>:<index>`, e.g. `gs2-16k:18:877`. It is URL-safe, so it fits in the path.
- Field names inside the case response (`token_span`, `paths[].nodes[]`, `evidence[]`, `margin_before/after`, `delta`, `precomputed`, `run_log_ref`).
- Whether an unknown-but-well-formed `feature_id` on `/related` returns `404` (stub) or `[]`.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `/healthz` returns 503, log says `fixture not found` | The data file path is wrong or the dataset was not fetched. Check `FIXTURE=` |
| `/healthz` returns 503, log says `unsupported schema_version` | The data package is not v1 |
| `Address already in use` | Another process holds the port: `lsof -i :8080`, or run `PORT=9000 make demo` |
| `relate: command not found` | `~/.local/bin` is not on `PATH` (see Install) |
| `build-info.json` shows `"git_dirty": true` | Uncommitted changes. Release builds must be built from a clean commit |

## Release procedure (to fill in at the integration gate)

- [ ] Real data package: download URL, checksum, `dataset_id`
- [ ] Real start command: Relate store + `backend/` API + `web/` build on one origin
- [ ] Clean-checkout run by a reviewer (dk0z), with the log attached
- [ ] Hosting target and deploy command (not decided yet)
- [ ] Release SHA and dataset ID recorded in [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md)
