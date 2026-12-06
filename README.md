# Synapse — a context debugger for LLM apps

> **When your assistant keeps using the old value after the user corrected it, which turn is to blame?**

Synapse reads the inside of an open model (Gemma 3 1B IT + Gemma Scope 2 transcoders) and traces a wrong answer back to the turn of the conversation that produced it. It then shows what to change. Hundreds of traced conversations are joined in a [Relate](https://github.com/relatedb/relate) graph, so the same failure can be recognised across conversations, and the repairs that worked on similar failures are shown next to it.

Built for the **Relate by Neo4j Hackathon** (Nov 11 – Dec 11, 2026).

An open model is used as a **diagnostic proxy**. You replay the failing conversation through it, and the diagnosis tells you which turn the open model relied on. It does not look inside a closed API model. Whether findings carry over to your production model is something to test, not assume.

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

Paste a chat where the assistant kept an old value, give the old and the new value, and press **Replay and test fixes**. The open model replays the conversation here and reports:

- what it answers now, and whether that is the old or the new value;
- which turns the answer depends on (take one turn out, replay, see how far the answer moves), with a warning when the model is so shaky that taking out almost any turn changes the answer;
- three edits, each replayed on your conversation: repeat the correction before the question, add a “use the most recent information” note, delete the turn whose removal helped most;
- a **Use this fix** box with the edited message and a Python or JavaScript helper to copy.

It uses only forward passes of Gemma 3 1B IT, so no transcoder or GPU is needed: about 1–3 s on Apple Silicon and 4–11 s on a laptop CPU for a 7–15 turn chat. It reproduces the study's own measurements: on 30 stale conversations from the bundle the live replay gave the same answer in 30, the same repair outcome for “repeat the correction” in 30, and the same top removal turn in 29.

```sh
uv run --project backend --extra experiments python -c \
  "from huggingface_hub import snapshot_download as d; d('unsloth/gemma-3-1b-it', local_dir='data/models/gemma-3-1b-it')"   # about 2 GB
make demo-live       # like make demo, plus replaying your own conversation
```

The container image and any host without the weights serve the precomputed study and two **recorded** examples for this tab (`backend/artifacts/ctxdebug/live-examples.json`, regenerated with `python -m synapse_backend.ctxdebug.live data/models/gemma-3-1b-it backend/artifacts/ctxdebug`). The tab says so instead of pretending to run. Input limits: 24 turns, 1,200 characters per turn. Conversations are processed in memory and not stored.

What it is not: it shows what the open model does with your conversation, not what your production model does. A fix that works here is a candidate to test on your model.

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
| `web/debug.*`, `web/try.js`, `web/fix-kit.mjs` | The Debugger UI, the “Try yours” tab and the copyable fix |
| `backend/artifacts/ctxdebug/` | Release bundle: per-conversation traces, results, signature test, checksums |
| `docs/05-study-design.md` | Study design, definitions, what is and is not claimed |
| `archive/` | Earlier explorations, kept for the record and not part of the product |

The 3D influence map reuses the attribution-space viewer built on the frontend branch (three.js, MIT, vendored under `web/vendor/three`), fed by `web/ctx-space.mjs`. A flat 2D map is the fallback when WebGL is unavailable.

Older pages (`/timeline.html`, the Analyze workspace and the eight-case dataset) are still served from the earlier prototype. They are not part of this study.

## AI tool disclosure

Research, documentation and code in this repository are developed with the help of AI coding tools (Claude Code).

## License

Apache-2.0 — see [LICENSE](LICENSE).
