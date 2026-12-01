# Synapse

> **See what an LLM remembers, forgets, and reasons with — across every turn of a conversation.**

Synapse turns each answer of an open LLM into a causal map — *which earlier turn, through which internal features, produced this answer* — using attribution graphs over transcoder features. Hundreds of these maps are merged into one [Relate](https://github.com/relatedb/relate) graph database, where an investigator agent (over MCP) proposes hypotheses about the model's mechanisms, runs interventions on the real model, and records statistically-tested evidence back into the same graph.

Built for the **Relate by Neo4j Hackathon** (Nov 11 – Dec 11, 2026).

## Status

The local demo runs eight verified Update conversations. Core documents:

- [Research proposal](docs/01-research-proposal.md) — math core (temporal decomposition of attribution graphs, turn reliance, memory flow, cross-prompt aggregation, evidence protocol), hypotheses, experiments, gate experiments.
- [Product proposal](docs/02-product-proposal.md) — three pillars (Memory Timeline, Cross-prompt Atlas, Evidence Agent), architecture, Relate schema, MCP tools, UI, plan.
- [Hackathon MVP implementation roadmap](docs/03-mvp-implementation-roadmap.md) — four branches, handoff contracts, acceptance evidence, and submission gates.
- [Background literature review](reports/) and [research notes](research_notes/).

## Local demo

From the repository root, run `make demo` with Python 3.11 or newer and `uv`, then open `http://127.0.0.1:8000`. The lockfile installs Relate 1.2.0 on supported macOS arm64 and Linux hosts. The demo builds a verified read-only store from the [measured eight-case dataset](backend/artifacts/delay-expanded/) and serves Analyze and Timeline on the same origin. It requires no GPU, model weights or API key.

1. Open **Favorite color update 16**. The model answers Purple after the user corrects the color to blue.
2. Click **Feature 4532 · Layer 0** and select **Favorite color update 68** under Related conversations.
3. Select **Favorite color update 16** again and open its knockout evidence. The measured change in the corrected-minus-original logit margin is **+2.254**. The result is labeled inconclusive because it is a single intervention.

With the demo running, verify the release API with `python3 ops/smoke/smoke.py --base http://127.0.0.1:8000 --release`. [Kaggle source run](https://www.kaggle.com/code/mingphm/synapse-update-delay-expanded)

## Live Analyze

The homepage leads into the Analyze workspace. Use **Try an example** to explore a recorded trace, or **Update Timeline** for the eight-case Relate demo. Both work on CPU.

In Analyze, **Load pickup scenario** starts a chat about a fictional order. Ask for the pickup address, then use **Write a follow-up → Use address update** to test whether the assistant switches to the new location. **Check the reply** highlights literal address mentions. With Gemma configured, **Trace token** shows the feature paths for a selected reply token and links them to the original chat turns.

**Try an example** opens the recorded Relate circuit. Select a feature to inspect its incoming and outgoing edges, use **Open neighborhood** to load adjacent edges, or switch to **Strongest paths** to see the union of the available paths. Live traces retain up to two ranked paths per turn. **More relationships** adds branches to the displayed circuit, and **Wider canvas** fits the graph across the workspace. Choose **All turns** or a single source turn below the view controls. The selection stays active when switching views and highlights the branches that lead from that turn to the selected token. For a live trace, **Explain this neighborhood** gives Gemma the selected signed edges and their source coordinates.

**Load shipping scenario** starts a fictional routing decision with two services, a budget, a deadline and an eligibility rule. Ask Gemma for the first reply, send the shipment update, and trace the distinguishing answer token for each run. Expected task answers are Ground and Express respectively. Record the replies and inspect which source turns and features connect to their tokens. The scenario is a test input and has no recorded trace yet.

Open **Test a correction** to create your own case. Enter the original and updated values, ask the same question before and after the correction, and paste the two replies. Synapse highlights the exact matching text and saves a JSON report. This comparison runs in the browser. With a configured worker, you can ask Gemma for either reply or open the revised conversation in Analyze to trace a token.

For live tracing on your GPU host, use one Uvicorn worker and the environment below on that same host. Use a local **Gemma 3 1B IT Transformers** checkpoint and its matching Gemma Scope 2 transcoder. Live sessions keep conversation text in the server process for up to 30 minutes of access. Run on a private endpoint until you add authentication and a workload limit appropriate for your deployment.

```sh
uv sync --locked --project backend
uv pip install --python backend/.venv/bin/python -r backend/requirements-ai.txt
export SYNAPSE_LIVE_MODEL_DIR=/path/to/gemma-3-1b-it
export SYNAPSE_LIVE_TRANSCODER=mwhanna/gemma-scope-2-1b-it/transcoder_all/width_16k_l0_small
UV_NO_SYNC=1 make demo
```

Prepare a generated or pasted answer, pick one token and trace it. A pasted answer is scored using its earlier supplied tokens as context. The graph shows retained feature-bearing paths to the selected token. Gemma generates an explanation from the selected evidence, and the workspace links back to the evidence provided to it. Live analysis does not run knockout interventions. VRAM requirements and latency for this interactive worker still need a GPU smoke test.

### NVIDIA T4 smoke test

On a T4 with 16 GB of VRAM, start with the same 1B IT checkpoint and transcoder in `float32`. Verify that the server sees the T4, then set these variables before starting the worker:

```sh
nvidia-smi --query-gpu=index,name,memory.total --format=csv
export SYNAPSE_LIVE_DEVICE=cuda:0
export SYNAPSE_LIVE_DTYPE=float32
UV_NO_SYNC=1 make demo
```

Open Analyze, load the pickup scenario and use Gemma for both replies. Trace a token from the address Gemma gives after the correction and check that the graph and explanation appear. Monitor VRAM during the first trace with `nvidia-smi -l 1` because the worker loads the tracer on demand and keeps the original model resident. If `float32` runs out of memory, restart with `SYNAPSE_LIVE_DTYPE=float16` and rerun both replies, the trace and the explanation. Record the actual GPU, dtype, peak VRAM and first-trace latency.

## Interface and design system

The Timeline and component catalogue share a lightweight, English design system
with System, Light and Dark appearance. Open `/design-system.html` on the demo
server to explore foundations, controls, context/evidence patterns and interactive
states. The catalogue works without the model or Relate.

See [DESIGN.md](DESIGN.md) for the implementation plan, tokens, component rules,
accessibility, scientific copy and team handoff. For a catalogue-only local preview:

```sh
python -m http.server 8765 --bind 127.0.0.1 --directory web
```

Open `http://127.0.0.1:8765/design-system.html`. Use `make demo` for the actual
Timeline with the API and Relate; the static preview does not provide those APIs.

To preview both the Timeline and design system with synthetic contract data
on Windows, run this single-line command in PowerShell from the repository root:

```powershell
python ops/stub-api/server.py --host 127.0.0.1 --port 8765 --fixture backend/contracts/http-v1.example.json --web-dir web
```

Open `http://127.0.0.1:8765/timeline.html` for the Timeline, or
`http://127.0.0.1:8765/design-system.html` for the catalogue. Keep the terminal
running; press Ctrl+C to stop. This UI preview needs Python 3.10+ and no package
installation, GPU, API key or Relate. The fixture is for development only.
If port 8765 is occupied, use another port and update the URL accordingly.

## Planned stack

Relate (Python `relate-db`, `relate serve` Bolt/HTTP/MCP, `@relate/relate-wasm`) · circuit-tracer · Gemma 3 + Gemma Scope 2 transcoders · PyTorch · MCP · React + Vite · transformers.js

## AI tool disclosure

Research, documentation and code in this repository are developed with the help of AI coding tools (Claude Code). See the submission write-up for details.

## License

Apache-2.0 — see [LICENSE](LICENSE).
