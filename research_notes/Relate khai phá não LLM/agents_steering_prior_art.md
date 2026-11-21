# Interpretability Agents, Steering, and Graph/KB Prior Art (2023–2026): the novelty gap for a Relate graph + agent project

Researched 2026-11-21. Items marked **[UNVERIFIED: from memory]** were not re-fetched this session and should be checked before anyone quotes them. Everything else was checked against the cited page in this session.

## (a) Interpretability agents: what tools they call, what they found, what memory they use

### Takeaway
The leading interpretability and auditing agents (MIT's MAIA, Anthropic's investigator agent, Transluce's investigators and Docent, the 2026 academic SAE agents) all get the same kind of toolbox: look up features, find nearest neighbours, get per-token activations, steer, and run semantic search. Their memory is flat at best. Anthropic's agent writes free-text memory files, and the documented failures come straight from that design: poor summaries, overconfidence, loops after losing track of earlier calls. None of them uses a structured, queryable, persistent graph of hypotheses, evidence and features. That is the clearest opening for this project.

### Cited Findings
- **FIND (Schwettmann et al., NeurIPS 2023)** introduced a function-description benchmark and the "Automated Interpretability Agent" (AIA) setup, in which an LM agent probes a system interactively to explain it. MAIA builds on this. — [MAIA arXiv 2404.14394](https://arxiv.org/abs/2404.14394); [project page](https://multimodal-interpretability.csail.mit.edu/maia)
- **MAIA (Rott Shaham, Schwettmann et al., ICML 2024)** uses a GPT-4V backbone and writes Python programs that combine interpretability subroutines to run experiments on vision models. Its descriptions match ground-truth labels about as well as human experts, and it can find and remove spurious features. — [arXiv 2404.14394](https://arxiv.org/abs/2404.14394); [MIT News, Jul 2024](https://news.mit.edu/index%2Ephp/2024/mit-researchers-advance-automated-interpretability-ai-models-maia-0723)
- **Anthropic, "Auditing language models for hidden objectives" (Mar 2025).** Anthropic trained a model with a hidden objective and ran a blind auditing game. Human teams used tools including SAEs. — [Anthropic research](https://www.anthropic.com/research/auditing-hidden-objectives)
- **Anthropic, "Building and evaluating alignment auditing agents" (Jul 24, 2025).** The investigator agent is Claude Sonnet 4 plus scaffolding. — [Alignment Science Blog](https://alignment.anthropic.com/2025/automated-auditing)
  - Chat tools: chat, multi-turn, system prompt, prefill, raw sampling. Data tools: grep over training data and embedding-based semantic search. Interpretability tools: top-activating SAE features, feature details, **nearest-neighbour features**, per-token feature activations, and **steering**. Support tools: **memory files (read/write/edit)**, a "think" tool, and a todo list. — [same](https://alignment.anthropic.com/2025/automated-auditing)
  - The SAE has 1M features on the middle-layer residual stream. An SAE trained on all three datasets did much worse, with 0 wins. — [same](https://alignment.anthropic.com/2025/automated-auditing)
  - Results:
    - A single investigator wins 13% of the time (17% when seeded with a behaviour).
    - Interpretability tools take the realistic setting from about 0% to roughly 10–20%.
    - A "super-agent" that **aggregates 10 investigator reports** reaches 42%.
    - The evaluation agent scores 88%. The breadth-first red-teamer finds 7/10 quirks.
    — [same](https://alignment.anthropic.com/2025/automated-auditing)
  - **Memory failures (key for positioning):**
    - When context is nearly full, the agent writes memory files and its context is reset.
    - The agent "often summarizes poorly and stays overconfident", and reading flawed notes gives it false confidence.
    - Grep and semantic-search results quickly use up its ~200K context.
    - One run looped for hundreds of turns after losing track of its earlier grep calls.
    - Task tracking is poor and the agent stops early.
    — [same](https://alignment.anthropic.com/2025/automated-auditing); also [LessWrong cross-post](https://www.lesswrong.com/posts/DJAZHYjWxMrcd2na3/building-and-evaluating-alignment-auditing-agents)
- **Anthropic Petri (Oct 2025)** is an open-source automated auditing tool. AuditBench (56 models with implanted behaviours) appears on the Alignment Science blog. — [Petri](https://anthropic.com/research/petri-open-source-auditing); [blog index](https://alignment.anthropic.com/2025/putting-up-bumpers/) (the AuditBench detail comes from a search snippet and was not fetched)
- **Transluce Docent (launched Mar 24, 2025)** analyses agent transcripts: it summarises, clusters and searches them, and supports counterfactual "modify and resume from checkpoint" experiments. Its current docs describe a "Docent Agent" that answers natural-language questions about runs and produces a verifiable report. Transluce used it to investigate why GPT-5.1 Codex underperformed GPT-5 Codex on Terminal-Bench. — [Docent docs](https://docs.transluce.org/analysis/docent-agent); [LessWrong intro](https://www.lesswrong.com/posts/Mj276hooL3Mncs3uv/analyzing-long-agent-transcripts-docent)
- **Transluce investigator agents** are trained with RL to elicit behaviours specified by a rubric. In the pre-release o3 study (Apr 2025), humans and investigator agents generated more than 1k conversations, and Docent surfaced cases where o3 fabricated actions it never took. — [Schwettmann FAR.AI talk](https://far.ai/events/sessions/sarah-schwettmann-scalable-oversight-and-understanding); [Docent summary](https://mbgsec.pages.dev/archive/2025-09-01-introducing-docent-transluce-ai). The paper is "Eliciting language model behaviors with investigator agents", arXiv 2502.01236 **[UNVERIFIED: from memory]**.
- **Transluce "Monitor"** (Oct 2024): an observability interface for Llama-3.1-8B-Instruct built on AI-generated neuron descriptions, with concept search and steering **[UNVERIFIED: from memory]**. This session's search did not find it. Docent is Transluce's current flagship.
- **Marin-Llobet & Ferrando, "Automated Interpretability and Feature Discovery in Language Models with Agents" (arXiv 2605.01555, May 2, 2026).** This is a multi-agent framework with two loops:
  - **Explanation refinement:** the agent tests competing hypotheses using prompt controls.
  - **Feature discovery:** the agent builds a **k-NN graph in activation space** and ranks candidates.
  It runs on Gemma-2 and claims auditable traces and more falsifiable explanations than one-shot labels. The abstract mentions no persistent store. — [arXiv abs](https://arxiv.org/abs/2605.01555)
- **SAEScientist-Bench (Tan et al., arXiv 2609.09113, Sep 2026).** Agents get a target concept and navigate Gemma Scope (131K+ features, Gemma-2-9B-IT). The benchmark covers 10 agent configurations and 20 tasks. Frontier agents remain "well behind the expert baseline", come close at contrastive selectivity, and "lag substantially in causal steering". They "often misread experimental measurements". — [arXiv abs](https://arxiv.org/abs/2609.09113)
- **Goodfire Ember** launched in Dec 2024 with Llama 3.3 70B and 3.1 8B, plus Auto Steer and feature search. The public SAE API and demo were **deprecated in Feb 2026**, and Ember is now partner-only. No Goodfire MCP server was found. — [Goodfire Llama page](https://www.goodfire.ai/papers/mapping-latent-spaces-llama); [Ember announcement](https://goodfire.ai/blog/announcing-goodfire-ember); [Goodfire steering blog](https://www.goodfire.ai/blog/feature-steering-for-reliable-and-expressive-ai-engineering)

### Inferences
- **What the agents call:** the common toolset is feature search, feature details, nearest neighbours, per-token activations, steering, attribution graph and semantic search. Neuronpedia already exposes almost all of it through a public API (see (c)), so the project does not need to build its own interpretability backend to look credible.
- **What the agents lack:** every agent above keeps findings as transcripts, free-text notes or a final report. Anthropic's best result (42%) came from **aggregating many independent agents' reports by hand**, which is a crude version of shared memory. A graph store of `(:Hypothesis)-[:SUPPORTED_BY]->(:Experiment)-[:USED]->(:Feature)` would turn that aggregation into a query. This is the strongest evidence-based pitch: it addresses a documented failure mode in Anthropic's own paper.
- **Weak spot to design around:** SAEScientist-Bench says agents misread measurements. If deterministic code, not the LLM, writes metric-bearing edges (for example `(:Experiment)-[:VALIDATES {delta_logit:...}]->(:Hypothesis)`), provenance is trustworthy. This also matches what Neo4j hackathon judges rewarded (see (d)).

### Gaps
- Exact tool list in SAEScientist-Bench and quantitative results in arXiv 2605.01555: only the abstracts were read.
- I did not find any OpenAI "agentic interpretability" product. OpenAI's 2023 automated neuron explanations ("Language models can explain neurons in language models", GPT-4 explaining GPT-2 neurons, plus a neuron viewer) is **[UNVERIFIED: from memory]**.
- The "Can language model agents be helpful circuit explainers…" paper (arXiv 2606.24026) appeared only as a bibliography entry and was not verified.

## (b) Steering and intervention methods a tool could expose

### Takeaway
Methods that work today on a Mac with 1–2B models:
- **Difference-of-means / contrastive activation addition** (ActAdd, CAA, RepE)
- **SAE feature clamping** via Gemma Scope on Gemma-2-2B
- **Feature-value interventions on attribution graphs**, using Anthropic's open-source circuit-tracer, demoed on Gemma-2-2B and Llama-3.2-1B

Be honest about the limits. AxBench (ICML 2025) found that prompting beats all steering methods and that SAE steering is not competitive. A 2026 rebuttal narrows that gap but does not close it. A Feb 2026 study found prompting beat Goodfire Auto Steer on MMLU. Present steering as a **causal test of a hypothesis** (recorded as evidence in the graph), not as a product feature that beats prompting.

### Cited Findings
- **AxBench (Wu et al., ICML 2025, arXiv 2501.17148)**, run on Gemma-2-2B and 9B:
  - For steering, "prompting outperforms all existing methods, followed by finetuning". SAEs are not competitive for either steering or concept detection.
  - For concept detection, difference-in-means is best.
  - The authors released ReFT-r1 and DiffMean dictionaries.
  — [arXiv](https://arxiv.org/abs/2501.17148v2); [PMLR](https://proceedings.mlr.press/v267/wu25a.html)
- **Rebuttal (Jørgensen & Hansen, arXiv 2605.31183, 2026):** SAEs steer substantially better when features are labelled with their method, but are "still not fully competitive with prompting" on AxBench. — [arXiv](https://arxiv.org/abs/2605.31183)
- **"Mind the Performance Gap" (arXiv 2602.04903, Feb 2026):** simple prompting beat Goodfire Auto Steer on MMLU for Llama-8B and 70B. It reports a capability–behaviour trade-off in feature steering. — [arXiv](https://arxiv.org/html/2602.04903)
- **Anthropic circuit-tracer (May 29, 2025):** an open-source library for attribution graphs with a Neuronpedia frontend. Users can "test hypotheses by modifying feature values and observing how model outputs change". The demos used Gemma-2-2B and Llama-3.2-1B. The page does not specify a graph file format. — [Anthropic](https://www.anthropic.com/research/open-source-circuit-tracing)
- **Neuronpedia steering:** steer with SAE latents or custom vectors on instruct and reasoning models, with adjustable strength, temperature and seed, all available via API. — [Neuronpedia](https://www.neuronpedia.org/)
- The classic methods below are **[UNVERIFIED: from memory, standard citations]**:
  - **ActAdd** (Turner et al. 2023, arXiv 2308.10248): add the activation difference between a contrasting prompt pair.
  - **CAA** (Rimsky et al. 2023, arXiv 2312.06681): average residual differences over many contrast pairs, then add that vector at all positions. Tested on Llama-2.
  - **Representation Engineering** (Zou et al. 2023, arXiv 2310.01405).
  - **Golden Gate Claude** (Anthropic, May 2024): clamped an SAE feature from the Claude 3 Sonnet "Scaling Monosemanticity" work.

### Inferences
- **Mac feasibility:** this is an inference and was not benchmarked. GPT-2-small, Llama-3.2-1B, Qwen-0.5B/1.5B and Gemma-2-2B run fp16/bf16 forward passes on Apple Silicon (MPS) in well under a second per short prompt. A residual-stream hook plus vector add costs almost nothing extra. Gemma Scope SAE encode/decode at one layer (16K–65K width) is cheap. Attribution graphs with circuit-tracer are the expensive part: they need transcoders and a backward pass per graph. Plan to precompute graphs, or pull them from the Neuronpedia API, rather than computing them live in the demo.
- **Safest demo stack:** Gemma-2-2B with Gemma Scope, plus Neuronpedia graphs and explanations. It has the most public assets: SAEs, explanations, attribution graphs and steering. Wrap any live steering as an `(:Intervention)` node with measured output deltas.
- **Browser (WASM):** running the model itself in-browser is not the point. The graph of features, explanations and findings in Relate-WASM is the in-browser part, and model calls go to the local Python or Neuronpedia.

### Gaps
- No measured Mac latencies for Gemma Scope or circuit-tracer were found. These need a quick local benchmark.
- I did not verify which models circuit-tracer officially supports beyond the two demo models.

## (c) Prior art: model internals in graph DBs, knowledge graphs, or MCP servers

### Takeaway
**No project found stores SAE features, circuits or attribution graphs in a graph database (Neo4j or other) as a persistent, agent-queryable knowledge base. No project combines that with an agent's hypothesis and evidence memory.**

The closest prior art:
- An academic paper that builds a *knowledge graph from SAE features* (arXiv 2604.23829, Apr 2026), with no DB, no agent and no memory.
- Cross-layer feature graphs used for analysis (arXiv 2410.08869).
- A handful of small community MCP servers that wrap Neuronpedia or TransformerLens as stateless tools.

Neuronpedia is the incumbent feature database, but it is a web app with an API. It has no graph-query layer, no MCP server of its own, and no agent memory.

### Cited Findings
- **Neuronpedia**, an open-source platform:
  - Search over 50M latents, by explanation semantic similarity or by running text through the model.
  - Attribution graphs and circuit tracer.
  - Steering.
  - Dashboards with top activations and logits.
  - Full API with Python/TS clients and OpenAPI.
  - S3 "Exports" bucket of activations and explanations.
  - Models include Gemma-2-2B, Gemma 3/4, Qwen3/3.5, Llama-3.1-8B, Llama-3.3-70B, Olmo 3 and GPT-OSS.
  The homepage does **not** mention agents or MCP. — [Neuronpedia](https://www.neuronpedia.org/)
- **Neuronpedia MCP: community-built only.** `manncodes/neuronpedia-mcp-python` (MIT licence) wraps the Neuronpedia API: attribution graphs on Gemma-2-2B, feature analysis, explanations, steering, custom vectors. A TS/Node variant also exists. No official server was found. — [GitHub](https://github.com/manncodes/neuronpedia-mcp-python); [LobeHub listing](https://lobehub.com/ja/mcp/manncodes-neuronpedia-mcp)
- **NeuronScope:** a CLI and MCP server over TransformerLens with tools `trace`, `activations`, `patch`, `circuit`. Pre-release. It explicitly leaves "SAE training, transcoder-based circuit graphs, hosted feature browsing" to other tools. — [PyPI](https://pypi.org/project/neuronscope-cli/0.1.4/); [Glama](https://glama.ai/mcp/servers/gl58df23lb)
- **chuk-mcp-lazarus:** an MCP server for activation extraction, probe training, steering and ablation. — [PyPI](https://pypi.org/project/chuk-mcp-lazarus/)
- **openinterp-mcp:** alpha v0.0.1, an MCP server plus Colab backend for Claude Code, Cursor and others. — [PyPI](https://pypi.org/project/openinterp-mcp/)
- **All of these MCP servers are stateless tool wrappers.** None persists findings, hypotheses or graphs across sessions. This is an inference from their listings and was not code-audited.
- **"Domain-Filtered Knowledge Graphs from Sparse Autoencoder Features" (Winnicki, Gnanasekaran, Darve; arXiv 2604.23829, Apr 2026)**, the closest academic prior art:
  - Filters an SAE inventory down to a domain concept set.
  - Builds a **co-occurrence graph** and a **transcoder-based mechanism graph** with evidence-labelled edges.
  - On a biology textbook, it recovers chapter structure.
  - Comparing these graphs against model reasoning is left to future work.
  - No graph DB, agent or MCP. — [arXiv](https://arxiv.org/abs/2604.23829)
- **"Evolution of SAE Features Across Layers" (arXiv 2410.08869)** builds a cross-layer feature graph, finds AND/OR-like communities, and uses the graph to catch wrong auto-explanations. — [arXiv](https://arxiv.org/pdf/2410.08869)
- **SAE Semantic Explorer** (NeurIPS 2025 MechInterp workshop) gives a mapper-graph topological view of SAE features. — [PDF](https://www.sci.utah.edu/~beiwang/publications/SAE_BeiWang_2025.pdf)
- **No Neo4j-for-interpretability work found.** A Konduit forum thread argues that "just because a neural network can be expressed as a graph doesn't mean a graph database is useful". Co-activation graphs of DNN neurons exist in the literature but are not stored in a graph DB. — [Konduit forum](https://community.konduit.ai/t/neo4j-graph-database/2531); [DCU co-activation paper](https://doras.dcu.ie/25855/1/1-s2.0-S0167739X21000613-main.pdf)
- **Other viz and attribution tools**, all visualisers or attribution libraries with no persistent KB or agent memory **[UNVERIFIED: from memory]**:
  - Meta's LM Transparency Tool (2024, arXiv 2404.07004): information-flow graph viewer.
  - Inseq (arXiv 2302.13942): attribution library.
  - Google's Patchscopes (arXiv 2401.06102): decoding hidden states with the model itself.
  - LLM-Microscope (2025).
  - Gemma Scope (DeepMind, Aug 2024), with Neuronpedia as its explorer.
  - OpenAI neuron viewer (2023).

### Inferences
- **The novelty claim to make:** "Neuronpedia is a feature *catalogue*. Existing MCP servers are stateless *tools*. Recent papers build feature graphs *offline* for analysis. Nobody has given an interpretability agent a **persistent, multi-hop-queryable graph memory** that unifies:
  1. model internals (Feature, Layer, Circuit edges from attribution graphs),
  2. semantic explanations (vector plus full-text index), and
  3. the agent's own research trail (Hypothesis, Experiment, Intervention, Evidence), with time-travel history."

  Each component has prior art. The combination, delivered as an embedded or browser DB over MCP, appears new. That is a combination novelty, and should be framed as such rather than as "first ever".
- **Capabilities a graph uniquely enables**, phrased as demo queries:
  1. **Multi-hop circuit queries across prompts.** For example: "Which features lie on paths from 'Texas' input features to 'Austin' logit features in ≥40 of 50 prompt graphs?" In Cypher: variable-length path, then aggregate over `(:Prompt)` subgraphs. This is impossible to do over Neuronpedia's per-prompt UI.
  2. **Hybrid retrieval.** Vector search over explanations ("deception-related") followed by a structural filter ("…that are upstream of refusal features in layer ≥ 12").
  3. **Shared memory across agent sessions and agents.** This directly addresses Anthropic's memory-file failure modes and replaces "aggregate 10 reports" with a graph merge. Relate's multi-agent transactions fit here.
  4. **Provenance and contradiction detection.** `(:Hypothesis)<-[:REFUTES]-(:Intervention)` edges, and queries such as "which hypotheses rest on a single experiment?"
  5. **History via WAL.** "How did the agent's belief graph change over time? Replay the investigation." This echoes the append-only history judges praised in Constructor (see (d)).
  6. **Explanation QA.** Use graph structure to flag inconsistent auto-explanations, as in arXiv 2410.08869.

### Gaps
- I did not search GitHub code or Devpost directly for "neo4j interpretability" or "SAE knowledge graph". A hackathon-scale project may exist that the web search did not index. Run a quick `gh search repos "neo4j sparse autoencoder"` / `"knowledge graph" neuronpedia` before claiming novelty publicly.
- Neuronpedia's GitHub README reportedly says it is "configured for AI agent development" (search snippet only). The exact meaning is unverified; it might be an AGENTS.md or Claude config rather than a product feature.

## (d) Neo4j hackathon winners and judge preferences

### Takeaway
Neo4j judges in 2026 consistently rewarded projects where **the graph is the intelligence, not a data dump**. Signs of that: typed and constrained schemas, verdicts and metrics written as edges by deterministic code, append-only run history, and real multi-hop traversal. An interpretability "lab notebook as graph" fits this well, especially with VALIDATES/REFUTES evidence edges and WAL replay. The Relate hackathon scores equally on creativity, usefulness, completeness and clarity, plus use of connected context and AI/agentic capabilities.

### Cited Findings
- **Relate by Neo4j Hackathon 2026:**
  - Hacking ran Nov 11. Submissions close **Dec 11, 2026**, judging closes Dec 16, and winners are announced Dec 17.
  - Prizes: Mac Studio, Mac mini ×2, plus a community-favourite award.
  - Scored "equally on creativity, usefulness, completeness, clarity", plus connected context and "how fully you leveraged AI and agentic capabilities".
  - Required: public repo with README, 1–2 minute video, working code or prompts, and new work.
  - Relate features listed: embedded (memory, directory or single file), WASM in-browser, vector search, CLI/Rust/Python, JSON with capped rows, multi-agent transactions, and a coding-agent skill. **The announcement does not mention MCP or WAL history**, so confirm those features in the Relate docs.
  — [Neo4j announcement](https://neo4j.com/?p=437515)
- **Aura Agent Hackathon (results Jul 7, 2026):**
  - 1st ConspiracyGraph Agent: a claims, frames, publishers and fact-check graph using real ClaimReview data.
  - 2nd RegulatoryRisk GraphAgent: contagion paths.
  - 3rd Korca Triage Agent: routing accuracy 72% → 93.4%.
  - Criteria: **Graph Matters** (most important), Useful Agent, Shows Thinking, Interesting Idea, Presentation. The top projects "treated the graph as the core intelligence rather than just a data store".
  — [Neo4j blog](https://neo4j.com/blog/developer/what-40-ai-agents-revealed-about-the-future-of-graph-intelligence/)
- **HackwithBay 3.0 (Jul 2026, about 50 submissions):**
  - 1st **VeriGraph**: turns papers into an evidence graph of claims, methods and conflicts. Methods run in a sandbox, and results are written back as **VALIDATES/REFUTES edges with metrics**. Only deterministic code writes to the graph.
  - 2nd **Constructor**: an autonomous research assistant that grows a Neo4j KG and runs simulations. It keeps every run (**append-only history**).
  - 3rd Social Passport: community detection plus variable-length Cypher.
  - Judges praised the graph as "a typed, constrained, queryable source of truth" that kept the agent honest.
  — [Neo4j blog](https://neo4j.com/blog/developer/graph-used-right-built-fast-neo4j-at-hackwithbay-3-0/)
- **Hack the Video Agent Context Graph (2026):** three winners, all recipe knowledge graphs built from a shared starter repo. — [Neo4j blog](https://neo4j.com/blog/developer/one-starter-repo-three-winners-neo4j-at-hack-the-video-agent-context-graph/)

### Inferences
- **The two top 2026 winners (VeriGraph, Constructor) are "autonomous research agent + evidence graph" projects.** That validates the pattern, and it also means a generic "research evidence graph" is no longer novel to these judges. The differentiator has to be the **domain**: the model's own internals as first-class graph nodes, with live causal experiments (steering or ablation) generating the evidence edges. That is VeriGraph's pattern applied to a domain where the "experiment" is a forward pass run in seconds on a laptop.
- To score on "Graph Matters" and "Shows Thinking":
  - Show a Cypher multi-hop query that answers a question no per-prompt viewer can.
  - Show the agent's hypothesis graph growing live in the WASM browser view.
  - Show a WAL time-travel replay.
- **"Creativity" risk:** if the demo is a Neuronpedia mirror in a graph, it reads as a data dump. The agent loop of hypothesis → intervention → evidence edge is the core of the project.

### Gaps
- No 2025 Neo4j GenAI hackathon or NODES winners were found in search. The 2026 events above are the best proxy for judge taste.
- The Relate hackathon judges are not named.
