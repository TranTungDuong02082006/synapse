# Synapse submission for Relate by Neo4j Hackathon

Copy the English text below into the corresponding Devpost fields. The video field is reserved for the team's recording.

## Project name and tagline

**Synapse — A context debugger for LLM conversations**

Trace why an assistant used an outdated fact, find similar failures with Relate, and test a prompt change.

## Project description

When someone corrects a detail in a long chat, an assistant can still answer with the old value. Developers can read the transcript, but they need evidence about which turns influenced the answer and which changes have worked on similar failures. Synapse lets them inspect a reply, follow a graph from conversation turns through model features, and examine tested repairs.

The Debugger ships with 450 traced synthetic conversations. In the shipping example, the user changed Standard to Ground and Gemma answered Standard. The graph shows signals from the old instruction and from the correction. Synapse also shows the recorded result of removing a turn, so the developer can check where that intervention agrees or disagrees with the attribution. Relate finds other failures that share model features and retrieves their repair outcomes.

In Try yours, developers can chat with local Gemma, trace a selected reply token, then edit or insert a prompt and regenerate the affected suffix. The two graphs compare the same token under the original and revised contexts. The displayed probability and retained signal changes let the developer inspect the effect of the edit. Gemma can also describe the selected trace evidence.

The project uses Gemma as an open-model proxy for diagnosis. Results describe that model. The study covers synthetic conversations and reports held-out results and limitations in Study evidence.

## How the project uses Relate

Synapse uses the Relate CLI and Cypher to build and read a persistent single-file study database. Relationships connect conversations to turns, turns to model features, and conversations to the repair policies tested on them. The API traverses shared features to find similar stale answers, aggregates tested repairs, and counts recurring features for the Mechanism atlas.

For example, the released database connects `shipping_service-014` with `shipping_service-089` through eight shared features. The repository includes the read-only Cypher query that reproduces the result and the checksummed source bundle used to build the database.

## Repository, setup, and assets

- **Source code** · [GitHub](https://github.com/TranTungDuong02082006/synapse)
- **Judge setup** · [README](https://github.com/TranTungDuong02082006/synapse#run-the-judge-demo). Install uv and Relate CLI v1.2.0, check out `hackathon-2026`, and run `make demo`. Open `http://127.0.0.1:8000/debug.html#debugger?case=shipping_service-014`. The recorded study needs no GPU, model download, or API key.
- **Persistent graph** · [GitHub release](https://github.com/TranTungDuong02082006/synapse/releases/tag/hackathon-2026), containing `ctxdebug-v1.rl` and `SHA256SUMS`. Follow the README to inspect it directly or rebuild it.
- **Live worker** · [Optional setup](https://github.com/TranTungDuong02082006/synapse#try-your-own-conversation). Use `make demo-chat` on CUDA or `make demo-chat LIVE_DEVICE=mps` on Apple Silicon after downloading the documented model. Inference runs locally. The first trace downloads the transcoder if it is uncached.
- **Gallery image** · [Debugger screenshot](../docs/media/synapse-debugger.jpg), captured from the shipping case in the running study demo.
- **Demo video** · Add the team’s video URL in Devpost. Confirm it opens in a signed-out browser and is at most two minutes long.

## Built with and disclosures

Relate CLI and its `relate-db` Python package, Cypher, Python, FastAPI, PyTorch, Transformers, Gemma 3 1B IT, Gemma Scope 2, circuit-tracer, NNsight, JavaScript, and Three.js.

Claude Code and OpenAI Codex assisted project research, implementation, documentation, and testing. Gemma 3 1B IT generates replies and writes explanations from trace evidence. The recorded study uses synthetic conversations and outputs from model runs. Try yours runs locally, with no paid inference service or API key.

The team releases the Synapse code under Apache-2.0 and uses third-party libraries and assets under their own licenses. The README credits Gemma, Google DeepMind's Gemma Scope 2 transcoders, their circuit-tracer distribution, and the vendored JavaScript and fonts. Gemma model weights are downloaded separately.
