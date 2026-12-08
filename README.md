# Synapse — a context debugger for LLM apps

> **When your assistant keeps using the old value after the user corrected it, which turn is to blame?**

Synapse reads the inside of an open model (Gemma 3 1B IT + Gemma Scope 2 transcoders) and traces a wrong answer back to the turn of the conversation that produced it. It then shows what to change. Hundreds of traced conversations are joined in a [Relate](https://github.com/relatedb/relate) graph, so the same failure can be recognised across conversations, and the repairs that worked on similar failures are shown next to it.

Built for the **Relate by Neo4j Hackathon** (Nov 11 – Dec 11, 2026).

An open model is used as a **diagnostic proxy**. You replay the failing conversation through it, and the diagnosis tells you which turn the open model relied on. It does not look inside a closed API model. Whether findings carry over to your production model is something to test, not assume.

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

## Try it

Requires [`uv`](https://docs.astral.sh/uv/) and the [Relate CLI v1.2.0](https://github.com/relatedb/relate/releases/tag/v1.2.0) on your `PATH` (or `RELATE=/path/to/relate`). No GPU, model weights or API key are needed: the demo serves the precomputed study.

```sh
make demo            # http://127.0.0.1:8000
make verify          # unit tests, then the API smoke test (run while the demo is up)
```

1. Open the **Debugger** tab and pick a stale conversation. The model answered the old value after a correction.
2. Read the verdict: which turn the model relied on, whether the removal test agrees, and which edit repaired similar failures.
3. Use **Similar failures** to jump to conversations that share internal features, and compare which repairs worked there.
4. **Study evidence** shows every table above with its interval and the caveats. **Mechanism atlas** lists features that recur in stale answers across families.
5. **Try yours** is for your own conversation (next section).

### Try your own conversation

Open **Try yours** at `/debug.html#try` and send a message. Gemma streams its reply in the chat. Select **Analyze reply**, choose a reply token, then trace it to open the same 3D graph controls as Debugger. The flat view is available when WebGL is unavailable. You can also paste a transcript or JSON chat.

Choose **Edit**, **Insert before**, or **Insert after last prompt as variant** to test a different prompt while retaining the original. Synapse keeps the earlier replies and regenerates from the changed prompt onward. Use **Trace variant token** to inspect a token the variant generated. When both versions have a final reply, **Compare graphs** traces the same token with the same original answer prefix in each version. The comparison shows the generated replies, the probability change for that token, and the largest changes in retained signals. Toggle between the graphs to inspect their paths. **Keep variant** continues the chat from the changed version.

Chat accepts up to 15 context messages and 4,096 context tokens per request. Gemma can generate up to 256 tokens per reply. Graph tracing accepts up to 768 tokens across the rendered history and the reply text before the selected token. For a longer chat, you can trace an earlier reply with a shorter history. The conversation and graph comparison live in the browser tab. Prepared traces are held temporarily by the server.

**New chat** discards the current chat's prepared traces and asks its running generation or trace to stop. You can type the next message while the worker finishes its current token or attribution batch. Sending is available once the worker releases that chat.

```sh
uv run --project backend --extra experiments python -c \
  "from huggingface_hub import snapshot_download as d; d('unsloth/gemma-3-1b-it', local_dir='data/models/gemma-3-1b-it')"
make demo-chat       # http://127.0.0.1:8000/debug.html#try
```

Run the server on the machine with the GPU. `make demo-chat` defaults to CUDA. Set `LIVE_DEVICE=mps` for Apple Silicon when PyTorch reports MPS available, or `LIVE_DEVICE=cpu` for a local smoke test. The worker loads the Gemma Scope 2 transcoder on the first trace. Set `MODEL_DIR`, `LIVE_TRANSCODER`, or `LIVE_DTYPE` to override the defaults. `make demo-live` still exposes the forward-pass-only replay API at `/api/ctx/replay` without the tracing dependencies.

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
| `archive/` | Earlier explorations, kept for the record and not part of the product |

The 3D influence map reuses the attribution-space viewer built on the frontend branch (three.js, MIT, vendored under `web/vendor/three`), fed by `web/ctx-scene.mjs` (what to draw) and `web/ctx-space.mjs` (the viewer). It shows every measured turn and its strongest internal signals, laid out left to right as the conversation, signals from early to late layers of the model, and the answer. Hover a node to preview the path through it, click to pin it, then step, isolate or travel the **pinned flow**. The viewer's tesseract room is switched off here (`environment: "clean"`); the tesseract is the logo, as on the Analyze page. A flat 2D map is the fallback when WebGL is unavailable.

`/analyze.html` opens **Try yours**. The earlier `/timeline.html` prototype and its eight-case dataset are still available.

## AI tool disclosure

Research, documentation and code in this repository are developed with the help of AI coding tools (Claude Code).

## License

Apache-2.0 — see [LICENSE](LICENSE).
