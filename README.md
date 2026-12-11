<h1 align="center"><img src="docs/media/tesseract.svg" width="50" height="50" align="absmiddle" alt=""> Synapse</h1>

<p align="center"><strong>A context debugger for language models</strong></p>

The user corrected the order to **Ground**. Gemma still answered **Standard**. Synapse traces the reply back to conversation turns. **Relate** finds other failures that used the same internal features and shows which prompt edits repaired them.

[**Run the demo**](#run-the-shipping-case) · [Query Relate](#how-synapse-uses-relate) · [Study results](#what-was-measured)

<p><img src="docs/media/shipping-case.svg" width="100%" alt="Shipping service, case 014. User correction: Ground. Gemma reply: Standard."><br><a href="docs/media/synapse-debugger.jpg"><img src="docs/media/synapse-debugger.jpg" width="100%" alt="Debugger with a pinned 3D path from the correction through feature L0 F9621 to Standard, beside the diagnosis and recorded repair."></a></p>

*Reading the trace.* The attribution ranks turn 1, the original shipping instruction, first. Removing turn 11, an aside about learning guitar, changes the answer score more. The inspector puts both readings beside the same trace.

<a name="run-the-judge-demo"></a>

## Run the shipping case

From a Bash shell with Make, [uv](https://docs.astral.sh/uv/), and [Relate CLI v1.2.0](https://github.com/relatedb/relate/releases/tag/v1.2.0) on your path:

```sh
git clone https://github.com/TranTungDuong02082006/synapse.git
cd synapse
make demo
```

Open `http://127.0.0.1:8000` and choose **Explore this case**. The demo builds the local stores and serves the recorded study on your CPU. Model downloads and API keys are unnecessary for this path.

1. In **Transcript**, select turn 9, the correction. Pin its path in the **Tesseract** and follow the features toward the answer. **Flat** gives a 2D view of the graph.
2. Open **Diagnosis** to compare the attribution ranking with the removal test. Each measures how a turn bears on Gemma’s preference between the two answers.
3. In **Repairs**, look for the edit that worked in this case: adding a reminder to use the most recent information. Open **Similar failures** to see whether that edit also worked elsewhere.

<details>
<summary>Watch the shipping case in the Debugger</summary>

![Recorded Debugger session opening the correction turn, pinning its path, zooming the Tesseract, and opening a related shipping case through its shared features](docs/media/follow-the-case.gif)

</details>

<details>
<summary>Container, verification, and the hackathon release</summary>

With Docker, run `docker build -t synapse .` then `docker run --rm -p 8000:8000 synapse`. The image builds both stores. To verify a source checkout, run `make verify` in a second terminal with the demo running. The [runbook](ops/RUNBOOK.md) covers ports, store paths, and troubleshooting.

The [Relate by Neo4j Hackathon release](https://github.com/TranTungDuong02082006/synapse/releases/tag/hackathon-2026) includes the pinned submission and its ready-to-query study database.

</details>

## How Synapse uses Relate

![Study architecture. Gemma attribution and turn removal give two readings of one conversation. Relate connects shipping cases 014 and 089 through eight shared features and records repair outcomes for each case.](docs/media/from-trace-to-relate.svg)

**Within a case**, the readout is the difference between the first-token logits for the new and old values. Synapse traces contributions back through Gemma Scope 2 transcoder features, then sums them by turn. An independent replay replaces each turn with an omission marker and measures the change in support for the model’s answer. The two candidate values must start with different tokens. [Study design](docs/05-study-design.md)

**Across cases**, Relate stores `Conv → HAS_TURN → Turn → USES → Feature` and `Conv → TRIED → Policy` in one persistent file. The Debugger follows shared features to retrieve similar failures and their measured repairs. The **Mechanism atlas** uses the same store to find signals that recur across conversation families. [Store and query implementation](graph/ctxdebug_store.py)

<details>
<summary>Run the neighbour query for shipping case 014</summary>

After `make demo`, run this from the repository root:

```sh
relate query -d data/graphs/ctxdebug/ctxdebug-v1.rl --read-only --mode markdown <<'CYPHER'
MATCH (c:Conv {id: 'shipping_service-014'})-[:HAS_TURN]->(:Turn)-[a:USES]->(f:Feature)
      <-[b:USES]-(:Turn)<-[:HAS_TURN]-(d:Conv {chosen: 'old'})
WHERE d.id <> c.id AND a.pull < 0 AND b.pull < 0
RETURN d.id AS similar_case, count(DISTINCT f) AS shared_features
ORDER BY shared_features DESC, similar_case LIMIT 3;
CYPHER
```

The first result is `shipping_service-089`. Both cases used **eight** of the same features in support of the old value. The stored repair outcomes tell you which edits actually changed each answer.

</details>

## Try your own conversation

![Six turns from the recorded shipping case imported into Conversation Lab, from the original instruction through the correction to Gemma’s stale reply](docs/media/conversation-lab.jpg)

*Conversation Lab with an imported excerpt from case 014.* You can paste a transcript or load the example in **Try yours** with the recorded demo. Start the model worker for generation, token tracing, and prompt comparisons.

With the worker running, select **Analyze reply**, choose a token, and open its graph. Edit or insert a prompt to create a variant. **Compare graphs** measures the same token with the original reply prefix in both versions, so its probability and retained features can be compared even when the generated replies differ. **Keep variant** continues from the edited conversation.

<details>
<summary>Start the live worker</summary>

Download the Gemma weights from the repository root. Stop the recorded demo before starting the worker on the same port.

```sh
uv python install 3.12
uv run --project backend --extra experiments python -c \
  "from huggingface_hub import snapshot_download as d; d('unsloth/gemma-3-1b-it', local_dir='data/models/gemma-3-1b-it')"
make demo-chat                  # CUDA
# make demo-chat LIVE_DEVICE=mps  # Apple Silicon
```

Open `http://127.0.0.1:8000/debug.html#try`. The first trace downloads the Gemma Scope 2 transcoder if it is uncached. Set `MODEL_DIR`, `LIVE_TRANSCODER`, or `LIVE_DTYPE` to override defaults. Use `LIVE_DEVICE=cpu` for a smoke test. For forward-pass replay alone, `make demo-live` serves `/api/ctx/replay`.

Generation accepts up to 15 context messages and 4,096 context tokens, with up to 256 generated tokens per reply. A trace accepts 768 tokens across the rendered history and reply prefix. For longer conversations, select an earlier reply. The conversation and comparison stay in the browser tab. The server holds prepared traces temporarily. **New chat** releases those traces and requests cancellation of active work.

</details>

## What was measured

Gemma 3 1B IT saw **1,080 synthetic conversations** from nine template families. It passed both reading controls in **826** cases. Of those, **158 (19%)** still ended with the superseded value. The release includes **450 traced conversations**.

On **69 stale answers from three held-out families**, how closely did each method rank turns against the removal experiment?

| Method | Rank correlation [95% interval] | Same top turn |
| :--- | ---: | ---: |
| **Synapse attribution** | **0.47 [0.40, 0.53]** | 54% |
| Word match | 0.29 [0.21, 0.35] | 46% |
| Attention | 0.11 [0.02, 0.19] | **67%** |

Synapse had the closest overall ranking, with a paired advantage of 0.18 [0.13, 0.24] over word match. Attention more often picked the single turn whose removal had the largest effect. On the 50-case confirmatory subset, the rank correlations were 0.50 for Synapse and 0.30 for word match. [All methods, splits, and intervals](backend/artifacts/ctxdebug/results.json)

**What repaired the answer?** Repeating the correction before the question worked in **42%** of held-out failures [31%, 54%]. A generic reminder worked in **36%** [26%, 48%]. Those intervals overlap. Deleting the highest-attribution turn worked in **20%** [12%, 31%]. Deleting every turn labelled as mentioning the old value worked in **16%** [9%, 26%].

**Do the signals recur?** A feature signature learned on the tuning families separated stale from updated answers on held-out families with **AUROC 0.71** [0.62, 0.78]. The best structural predictor reached 0.67. This corrected analysis selects features by their signed contribution to the answer; the earlier 0.95 estimate used outcome information. [Signature test](backend/artifacts/ctxdebug/signature.json)

**Scope.** These experiments describe one open model on synthetic corrections. A removal test changes the prompt and can leave redundant copies of a fact intact. Feature IDs identify measured locations in the model. Their meanings require further investigation. Replaying a production transcript through Gemma measures Gemma’s behaviour. Transfer to another model requires a separate test.

## Reproduce the study

Print the shipped tables without running inference, starting at the repository root:

```sh
(cd backend && python -m synapse_backend.ctxdebug.readme_table artifacts/ctxdebug)
```

<details>
<summary>Regenerate the traces and build a separate study store</summary>

Download the weights as in the live-worker instructions. The released run used bf16 on Apple MPS. Tracing 450 conversations took about two hours on an M-series laptop. The study supports resumable runs on Apple Silicon or CUDA.

```sh
make study RUN=data/ctxdebug/runs/mine PER_FAMILY=120
make release-bundle RUN=data/ctxdebug/runs/mine \
  CTX_ARTIFACT=data/ctxdebug/runs/mine/bundle \
  CTX_STORE=data/ctxdebug/runs/mine/study.rl
```

The bundle builder exports the results, builds the Relate store, and runs the signature test. Compare your output with the [released bundle and checksums](backend/artifacts/ctxdebug/SHA256SUMS). [Experiment code](backend/synapse_backend/ctxdebug/) · [Study API](backend/synapse_backend/ctx_api.py) · [3D viewer adapter](web/ctx-space.mjs) · [Graph storage and the separate DB-2 atlas](graph/README.md)

</details>

## License and acknowledgements

Synapse was built for the **Relate by Neo4j Hackathon**. Project code is licensed under [Apache-2.0](LICENSE). Model weights are distributed separately under the [Gemma terms](https://ai.google.dev/gemma/terms) via the [Unsloth mirror](https://huggingface.co/unsloth/gemma-3-1b-it). Google DeepMind’s [Gemma Scope 2 transcoders](https://huggingface.co/google/gemma-scope-2-1b-it) use CC BY 4.0. The worker loads the [circuit-tracer conversion](https://huggingface.co/mwhanna/gemma-scope-2-1b-it).

Built with [Relate](https://github.com/relatedb/relate), [circuit-tracer](https://github.com/decoderesearch/circuit-tracer), [NNsight](https://github.com/ndif-team/nnsight), [PyTorch](https://github.com/pytorch/pytorch), [Transformers](https://github.com/huggingface/transformers), and [FastAPI](https://github.com/fastapi/fastapi). Vendored assets include [Three.js](web/vendor/three/LICENSE), [IBM Plex Sans](web/vendor/ibm-plex-sans/LICENSE), and [Source Sans 3](web/vendor/source-sans/LICENSE).

Claude Code and OpenAI Codex assisted with research, implementation, documentation, and testing. Gemma produced the study and live replies and can generate explanations from selected trace evidence. Reported measurements come from the bundled model runs.
