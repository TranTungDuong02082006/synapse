# Synapse

> **See what an LLM remembers, forgets, and reasons with — across every turn of a conversation.**

Synapse turns each answer of an open LLM into a causal map — *which earlier turn, through which internal features, produced this answer* — using attribution graphs over transcoder features. Hundreds of these maps are merged into one [Relate](https://github.com/relatedb/relate) graph database, where an investigator agent (over MCP) proposes hypotheses about the model's mechanisms, runs interventions on the real model, and records statistically-tested evidence back into the same graph.

Built for the **Relate by Neo4j Hackathon** (Nov 11 – Dec 11, 2026).

## Status

The local demo runs two verified Update conversations. Core documents:

- [Research proposal](docs/01-research-proposal.md) — math core (temporal decomposition of attribution graphs, turn reliance, memory flow, cross-prompt aggregation, evidence protocol), hypotheses, experiments, gate experiments.
- [Product proposal](docs/02-product-proposal.md) — three pillars (Memory Timeline, Cross-prompt Atlas, Evidence Agent), architecture, Relate schema, MCP tools, UI, plan.
- [Hackathon MVP implementation roadmap](docs/03-mvp-implementation-roadmap.md) — four branches, handoff contracts, acceptance evidence, and submission gates.
- [Background literature review](reports/) and [research notes](research_notes/).

## Local demo

From the repository root, run `make demo` with `uv` and Relate CLI v1.2.0 on your PATH, then open `http://127.0.0.1:8000`. It imports the bundled `delay` dataset and serves the Timeline. Open `update-16` to view the measured knockout. The two cases currently have no shared feature on their published attribution paths.

## Planned stack

Relate (Python `relate-db`, `relate serve` Bolt/HTTP/MCP, `@relate/relate-wasm`) · circuit-tracer · Gemma 3 + Gemma Scope 2 transcoders · PyTorch · MCP · React + Vite · transformers.js

## AI tool disclosure

Research, documentation and code in this repository are developed with the help of AI coding tools (Claude Code). See the submission write-up for details.

## License

Apache-2.0 — see [LICENSE](LICENSE).
