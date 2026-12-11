<p align="center">
  <img src="docs/media/synapse-logo.gif" width="672" alt="Synapse logo with an animated wireframe tesseract">
</p>

# Synapse — a context debugger for LLM apps

<p align="center">
  <a href="https://github.com/TranTungDuong02082006/synapse/stargazers"><img src="https://img.shields.io/github/stars/TranTungDuong02082006/synapse?style=flat&amp;logo=github" alt="GitHub stars"></a>
  <a href="https://github.com/TranTungDuong02082006/synapse/releases/tag/hackathon-2026"><img src="https://img.shields.io/badge/release-hackathon--2026-8250df" alt="Hackathon 2026 release"></a>
  <a href="#run-the-judge-demo"><img src="https://img.shields.io/badge/demo-judge%20quickstart-238636" alt="Run the judge demo"></a>
  <a href="#how-synapse-uses-relate"><img src="https://img.shields.io/badge/graph-Relate%20v1.2.0-007b80" alt="How Synapse uses Relate v1.2.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-0969da" alt="Apache 2.0 license"></a>
</p>

> **When your assistant keeps using the old value after the user corrected it, which turn is to blame?**

Synapse reads the inside of an open model (Gemma 3 1B IT + Gemma Scope 2 transcoders) and traces a wrong answer back to the turn of the conversation that produced it. It then shows what to change. Hundreds of traced conversations are joined in a [Relate](https://github.com/relatedb/relate) graph, so the same failure can be recognised across conversations, and the repairs that worked on similar failures are shown next to it.

Built for the **Relate by Neo4j Hackathon** (Nov 11 – Dec 11, 2026).

An open model is used as a **diagnostic proxy**. You replay the failing conversation through it, and the diagnosis tells you which turn the open model relied on. It does not look inside a closed API model. Whether findings carry over to your production model is something to test, not assume.

## Run locally

From a checkout on Linux or macOS with Bash and curl, run:

```sh
./run.sh
```

Open the printed URL to chat with Gemma in **Try yours**. The launcher prepares uv, Python, Relate v1.2.0, and the locked dependencies, builds the bundled graph stores, and downloads the pinned Gemma checkpoint (about 2 GB). It prefers a working CUDA or Apple Metal device and uses CPU if acceleration is unavailable. CUDA requires a compatible NVIDIA driver. Linux CPU mode installs CPU-only PyTorch.

- `./run.sh --device cpu` forces CPU. Use `--device cuda` or `--device mps` to require that accelerator.
- `./run.sh --study` opens the recorded debugger without the model runtime or weights.
- `./run.sh --port 8001` selects a different localhost port.
- `./run.sh --offline` uses previously downloaded files. Models and downloaded tools are cached in `${XDG_CACHE_HOME:-$HOME/.cache}/synapse` by default. Set `SYNAPSE_CACHE_DIR` to choose another location.

The first **Trace token** action fetches the pinned Gemma Scope 2 weights (about 4 GB). For a Linux installation with tracing, allow roughly 8 GB of disk space in CPU mode or 12 GB in CUDA mode, plus room for temporary downloads. Trace a short reply first. If attribution exceeds GPU memory, the launcher worker retries on CPU while chat stays on its original device. Chat, generation, and attribution run locally without an API key.

## Run the judge demo

Install [uv](https://docs.astral.sh/uv/) and [Relate CLI v1.2.0](https://github.com/relatedb/relate/releases/tag/v1.2.0), and make sure `uv`, `relate`, and `make` are on your PATH. The study demo reads recorded results, so it runs without a GPU, model weights, or an API key.

```sh
git clone https://github.com/TranTungDuong02082006/synapse.git
cd synapse
git checkout hackathon-2026
make demo
```

1. Open the [shipping example](http://127.0.0.1:8000/debug.html#debugger?case=shipping_service-014). The user corrected Standard to Ground, and Gemma still answered Standard.
2. In **Diagnosis**, follow the highlighted path from a conversation turn through internal features to the reply. Compare the attribution with the recorded result of removing a turn.
3. Open **Repairs** to see what worked in this case and follow **Similar failures** to cases that share internal features. In this example, asking Gemma to use the most recent information worked.
4. Open **Study evidence** for the measured results and **Mechanism atlas** for features that recur across conversation families. For a new conversation, follow the [live setup](#try-your-own-conversation) below.

![Synapse demo opening the recorded shipping example and exploring the debugger](docs/media/synapse-demo.gif)

[View the still screenshot of the shipping case](docs/media/synapse-debugger.jpg).

Run the verification suite in a second terminal while the demo is up:

```sh
make verify
```

## How Synapse uses Relate

Synapse stores the study in a **persistent single-file Relate database**. One file keeps the synthetic conversations, model signals, and repair outcomes together so a judge can download and query them without starting a database server.

- `(:Conv)-[:HAS_TURN]->(:Turn)-[:USES]->(:Feature)` connects each conversation to the model features measured at its turns. The API follows shared features to find similar stale answers. The Mechanism atlas counts features that recur across different families.
- `(:Conv)-[:TRIED]->(:Policy)` records whether each prompt repair worked. The API reads those results for the selected and related cases.
- The backend queries the study store with Relate CLI and Cypher. It also builds a separate DB-2 store for the earlier measured atlas, accessible through the locked `relate-db` Python package.

`make demo` builds `data/graphs/ctxdebug/ctxdebug-v1.rl` from the [checksummed study bundle](backend/artifacts/ctxdebug/SHA256SUMS). The [hackathon release](https://github.com/TranTungDuong02082006/synapse/releases/tag/hackathon-2026) also contains the ready-to-query file and its SHA-256 checksum. Run this query against the local or downloaded file:

```sh
relate query -d data/graphs/ctxdebug/ctxdebug-v1.rl --read-only --mode markdown <<'CYPHER'
MATCH (c:Conv) RETURN count(c) AS traced_conversations;
MATCH (c:Conv {id: 'shipping_service-014'})-[:HAS_TURN]->(:Turn)-[a:USES]->(f:Feature)<-[b:USES]-(:Turn)<-[:HAS_TURN]-(d:Conv {chosen: 'old'})
WHERE d.id <> c.id AND a.pull < 0 AND b.pull < 0
RETURN d.id AS similar_case, count(DISTINCT f) AS shared_features
ORDER BY shared_features DESC, similar_case LIMIT 3;
CYPHER
```

The release store contains **450 traced conversations**. The query returns `shipping_service-089` first, with **eight shared features**.

## How it works

One question is asked of the model: **at the last position, does it lean toward the new value or the old one?** The score is the *margin*, `logit(first token of new) − logit(first token of old)`. Negative means it is about to answer with the old value. Everything below is a way of splitting that margin across the turns of the conversation.

```
conversation ──► Gemma 3 1B IT ──► margin (new − old)
      │                                  │
      │   ┌──────────────────────────────┴───────────────────────────────┐
      │   │ A. Synapse: attribution graph          B. Removal test       │
      │   │ replace the MLPs with transcoders,     drop one turn, replay,│
      │   │ trace every token × layer feature,     see how far the margin│
      │   │ chain the edges back to the margin,    moves. Forward passes │
      │   │ sum the influence inside each turn     only.                 │
      │   └──────────┬───────────────────────────────────┬───────────────┘
      │              ▼                                   ▼
      │      per-turn "leaned on" score         per-turn "if removed" effect
      │              └──────────── compared ─────────────┘
      ▼
 Relate graph: conversation ─HAS_TURN→ turn ─USES→ transcoder feature,  conversation ─TRIED→ repair
```

**A. Synapse's diagnosis** (`ctxdebug/synapse_trace.py`). The model's MLPs are swapped for Gemma Scope 2 transcoders (16k features per layer) with [circuit-tracer](https://github.com/safety-research/circuit-tracer), which gives an attribution graph: nodes are token embeddings and transcoder features at every layer and position, edges are how much one node contributed to another. We normalise each node's incoming edges, chain them back from the margin, and sum the resulting influence over the tokens inside each turn. That sum is the turn's “leaned on” score. The features that carry it are kept per turn. This is slow (about 2 hours for 450 conversations on an M-series laptop), so it runs once and ships in the bundle.

**B. The reference** (`ctxdebug/diagnosers.py`). Replace one turn with “(omitted)”, replay, and measure how far the margin falls. This needs only forward passes, so it is cheap, and it is the ground truth the study scores every method against. The replay API also exposes this measurement for a user-supplied conversation.

**C. What Relate adds.** Each traced turn's strongest transcoder features go into a graph (`USES` edges, signed by the direction they push the answer, never by the conversation's own outcome). Conversations that share features are neighbours, so a new failure is matched to older ones and to the repairs that worked on them, and features that keep showing up in stale answers across conversation types can be listed and tested.

What this is and is not:

- The unit is the **turn**, not the reply token. The graph has a node per token and layer, but there is one readout (the margin at the last position), and influence is summed up to turns. Only the first token of each value is read, so the two values must start with different tokens.
- It attributes the open model's answer. It is checked against removal, but a high score is not a proof of cause (attention picks the single top turn more often; see below).
- It reads **open** models that have transcoders. It cannot look inside a closed API model.
- Try yours traces a selected reply token with a configured model worker.

## What was measured

All numbers are produced by `make study` and shipped in [`backend/artifacts/ctxdebug/results.json`](backend/artifacts/ctxdebug/results.json). The model is Gemma 3 1B IT. The 1,080 conversations are synthetic: a user states a value, corrects it, and later asks for it, drawn from 9 template families. Three families were never used while tuning (held-out). Of 826 conversations where the model reads correctly in two control twins, **158 (19%) still answered with the superseded value**.

**Which turn is to blame?** The reference is a removal test: delete one turn, see how much the answer margin moves. On the 69 held-out stale answers, rank correlation between each method's per-turn scores and the removal effects:

| Method | Correlation [95% interval] | Top-1 turn agreement |
| --- | --- | --- |
| **Synapse (attribution graph)** | **+0.47 [+0.40, +0.53]** | 54% |
| Word match | +0.29 [+0.21, +0.35] | 46% |
| Attention | +0.11 [+0.02, +0.19] | 67% |
| Gradient × input (magnitude) | +0.05 [-0.01, +0.11] | 7% |
| Random | -0.04 [-0.11, +0.04] | 4% |
| Most recent turn | -0.15 [-0.22, -0.07] | 1% |

Synapse orders the turns better than every baseline. Its paired advantage over word match is +0.18 [+0.13, +0.24]. Conversations generated after the method was fixed (a confirmatory subset, n=50) give the same picture (+0.50 vs +0.30). **Attention picks the single top turn more often than Synapse** (67% vs 54%), and we say so in the app.

**What fixes it?** Held-out stale answers, share repaired when the conversation is edited and replayed:

| Edit | Fixed [95% interval] |
| --- | --- |
| Repeat the correction right before the question | 42% [31%, 54%] |
| Generic “use the latest information” note | 36% [26%, 48%] |
| Delete the turn Synapse blames | 20% [12%, 31%] |
| Delete every turn that mentions the old value (uses labels) | 16% [9%, 26%] |

Repeating the correction is the strongest edit (58% vs 37% on the tuning families, where the gap is clear; on held-out families the intervals overlap). **We do not claim that deleting the blamed turn is a fix.** Even deleting every old-value turn rarely works. The old fact is not too strong. The correction is too weak.

**Does Relate add something?** From the tuning families, Relate learns which transcoder features sit in old-value turns of stale answers. Scored on held-out families, that signature separates stale from updated conversations with **AUROC 0.71 [0.62, 0.78]** (permutation p < 0.001). The best structural predictor (distance between correction and question) reaches 0.67, so the edge is modest. Features are chosen by the direction they push the answer, never by the conversation's own outcome (an earlier version of this test leaked the outcome and reported 0.95; the leak is fixed).

Limits: one small model, synthetic conversations from 9 templates, bf16 on Apple MPS, 450 traced conversations. Details and the choices fixed before held-out evaluation are in [docs/05-study-design.md](docs/05-study-design.md).

## Try your own conversation

Open **Try yours** at `/debug.html#try` and send a message. Gemma streams its reply in the chat. Select **Analyze reply**, choose a reply token, then trace it to open the same 3D graph controls as Debugger. The flat view is available when WebGL is unavailable. You can also paste a transcript or JSON chat.

Choose **Edit**, **Insert before**, or **Insert after last prompt as variant** to test a different prompt while retaining the original. Synapse keeps the earlier replies and regenerates from the changed prompt onward. Use **Trace variant token** to inspect a token the variant generated. **Compare graphs** pairs the selected reply with the reply to the corresponding prompt. It traces the same token using the original reply prefix in both versions. For an inserted reply without a counterpart, **Compare latest replies** compares the latest completed reply in each version. Toggle between the graphs to inspect the paths, probability change, and retained signal changes. **Keep variant** continues the chat from the changed version.

Chat accepts up to 15 context messages and 4,096 context tokens per request. Gemma can generate up to 256 tokens per reply. Graph tracing accepts up to 768 tokens across the rendered history and the reply text before the selected token. For a longer chat, you can trace an earlier reply with a shorter history. The conversation and graph comparison live in the browser tab. Prepared traces are held temporarily by the server.

**New chat** discards the current chat's prepared traces and asks its running generation or trace to stop. You can type the next message while the worker finishes its current token or attribution batch. Sending is available once the worker releases that chat.

```sh
uv python install 3.12
uv run --project backend --extra experiments python -c \
  "from huggingface_hub import snapshot_download as d; d('unsloth/gemma-3-1b-it', local_dir='data/models/gemma-3-1b-it')"
make demo-chat LIVE_DEVICE=mps  # Apple Silicon
# make demo-chat               # CUDA
```

These are the manual setup commands. Stop any server on the same port before starting `make demo-chat`, then open [Try yours](http://127.0.0.1:8000/debug.html#try). Use `LIVE_DEVICE=cpu` for a local smoke test. Set `MODEL_DIR`, `LIVE_TRANSCODER`, or `LIVE_DTYPE` to override the defaults. `make demo-live` exposes the forward-pass-only replay API at `/api/ctx/replay`. The recorded study remains available with `make demo` when the live worker or WebGL is unavailable. Select **Flat** to explore the graph in 2D.

A container image is provided (`Dockerfile`): `docker build -t synapse . && docker run -p 8000:8000 synapse`. It builds both Relate stores at image build time.

## Reproduce the study

Needs Apple Silicon or CUDA. Roughly 2 hours of tracing for 450 conversations on an M-series laptop (no A100 required), resumable.

```sh
uv run --project backend --extra experiments python -c \
  "from huggingface_hub import snapshot_download as d; d('unsloth/gemma-3-1b-it', local_dir='data/models/gemma-3-1b-it')"
make study RUN=data/ctxdebug/runs/mine PER_FAMILY=120
make release-bundle RUN=data/ctxdebug/runs/mine     # bundle + Relate store + signature test
python -m synapse_backend.ctxdebug.readme_table backend/artifacts/ctxdebug   # tables above, from results.json
```

`unsloth/gemma-3-1b-it` is an ungated mirror of the same weights. The transcoder is `mwhanna/gemma-scope-2-1b-it`, `transcoder_all/width_16k_l0_small`. The release bundle carries a `SHA256SUMS` file that the store builder verifies.

## Repository map

| Path | What |
| --- | --- |
| `backend/synapse_backend/ctxdebug/` | The study: task generator, behaviour, removal test, diagnosers, attribution tracing, repairs, evaluation, bundle export |
| `backend/synapse_backend/ctx_api.py` | `/api/ctx/*` endpoints |
| `graph/ctxdebug_*.py` | Relate schema, queries (stale signature, similar failures, repair outcomes) and the signature test |
| `backend/synapse_backend/ctxdebug/live.py` | Replay one pasted conversation: answer, removal test, three repairs |
| `web/debug.*`, `web/try.js`, `web/ctx-panel.mjs` | The study debugger, live chat with prompt variants and shared graph controls |
| `backend/artifacts/ctxdebug/` | Release bundle: per-conversation traces, results, signature test, checksums |
| `docs/05-study-design.md` | Study design, definitions, what is and is not claimed |

The 3D influence map reuses the attribution-space viewer built on the frontend branch (three.js, MIT, vendored under `web/vendor/three`), fed by `web/ctx-scene.mjs` (what to draw) and `web/ctx-space.mjs` (the viewer). It shows every measured turn and its strongest internal signals, laid out left to right as the conversation, signals from early to late layers of the model, and the answer. Hover a node to preview the path through it, click to pin it, then step, isolate or travel the **pinned flow**. The viewer's tesseract room is switched off here (`environment: "clean"`); the tesseract is the logo, as on the Analyze page. A flat 2D map is the fallback when WebGL is unavailable.

`/analyze.html` opens **Try yours**.

## AI tool disclosure

Claude Code and OpenAI Codex assisted research, implementation, documentation, and testing. Gemma 3 1B IT generates study and live replies and writes explanations from selected trace evidence. The released study uses synthetic conversations. The measured study results and attribution data come from model runs and are included in the release bundle.

## License and third-party tools

Synapse code is licensed under [Apache-2.0](LICENSE). The model weights are downloaded separately. See the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) for Gemma 3 1B IT, distributed for this setup via the [Unsloth mirror](https://huggingface.co/unsloth/gemma-3-1b-it). The [Gemma Scope 2 transcoders from Google DeepMind](https://huggingface.co/google/gemma-scope-2-1b-it) are licensed under CC BY 4.0 and loaded in [circuit-tracer format](https://huggingface.co/mwhanna/gemma-scope-2-1b-it).

Synapse uses [Relate](https://github.com/relatedb/relate), [PyTorch](https://github.com/pytorch/pytorch), [Transformers](https://github.com/huggingface/transformers), [circuit-tracer](https://github.com/decoderesearch/circuit-tracer/blob/main/LICENSE), [NNsight](https://github.com/ndif-team/nnsight), and [FastAPI](https://github.com/fastapi/fastapi). The vendored assets include [Three.js (MIT)](web/vendor/three/LICENSE), [IBM Plex Sans (OFL 1.1)](web/vendor/ibm-plex-sans/LICENSE), and [Source Sans 3 (OFL 1.1)](web/vendor/source-sans/LICENSE).
