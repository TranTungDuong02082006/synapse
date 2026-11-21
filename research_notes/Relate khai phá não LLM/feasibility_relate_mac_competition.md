# Feasibility: "Explore the brain of an LLM" on Relate (1 dev, ~3 weeks, Apple Silicon Mac) + hackathon competitive landscape

Context: today 2026-11-21, deadline 2026-12-11 (~20 days). Developer machine checked locally: **Apple M5, 16 GB unified memory** (`sysctl hw.memsize` = 17179869184), `relate` CLI not yet installed. Local Relate checkout is at v1.2.x (CHANGELOG top entry `[1.2.0] — 2026-11-20`; limitations.md says `1.2.1`).

## Relate capabilities and limits (what the engine can actually do)

### Takeaway
Relate is an embedded, single-process, **fully in-RAM** Cypher 25 engine with exact (non-ANN) vector search, Lucene-style fulltext, shortestPath + quantified path patterns, a 3-tool MCP server, a browser WASM build with OPFS persistence, and a `relate run` extension mechanism. It has **no graph-algorithm library (no PageRank/Louvain/centrality)** and **no time-travel query**. An attribution-graph-scale dataset (thousands of nodes, tens of thousands of edges) is trivial for it; a full 26-layer feature dictionary with 2304-d decoder vectors is the thing that will break the memory budget, especially in WASM.

### Cited Findings
**Memory model / size**
- "The live graph is **in RAM** ... **The working set must fit in memory.** There is no paging, buffer pool, or spill-to-disk." Size is "whatever fits", not a fixed node count. Optional cap `--logical-graph-size-limit` (default unlimited). — [relate/docs/limitations.md](https://github.com/relatedb/relate/blob/main/docs/limitations.md)
- Measured logical bytes (memory-shape loadtests): an unindexed node with one attribute = **276 bytes**; a relationship = **236 bytes** plus two adjacency entries of **104 bytes each** (ring shape = 720 B per node+edge); a dense ring of degree 20 = **6,697 bytes per node** incl. 20 edges (~330 B/edge). A range index on `id` adds ~62 B/node. — [relate/docs/testing/memory-testing.md](https://github.com/relatedb/relate/blob/main/docs/testing/memory-testing.md) (local lines ~335–395)
- Process RSS is higher than logical bytes; fraud loadtest baseline reports `rss_per_entity` ≈ 2,196 B at small scale (includes runtime overhead, so not linear). — local `relate/baselines/fraud-loadtest.json`
- Vector ADR: "The embedded memory envelope is ≤1M vectors (1M×1536 f32 = 6 GB just for ...)" — [ADR-0256](https://github.com/relatedb/relate/blob/main/docs/adr/0256-vector-search-flat-scan-rewrite.md)
- Other guard rails: query text max 4 MiB; per-expression allocation cap **256 MiB** (a 1M-row `UNWIND` materializes 48 MB); variable-length traversal bound default **500 hops** (max 2000; WASM stack 16 MiB is the tightest); 256 concurrent in-flight statements per process. — [limitations.md](https://github.com/relatedb/relate/blob/main/docs/limitations.md)
- Single process, single writer per directory store; one graph (`neo4j`) per store, no cross-graph queries; no nested transactions. — [limitations.md](https://github.com/relatedb/relate/blob/main/docs/limitations.md)

**Bulk import**
- Engine writes a node in ~0.06 ms. Measured 30k single-node autocommits: ~3,400 nodes/s (`full`, fast-fsync volume), ~80/s (12 ms fsync volume), **~18,000/s with `--durability-mode everysecond`** (engine floor). — [relate/docs/guides/import-csv.md](https://github.com/relatedb/relate/blob/main/docs/guides/import-csv.md)
- Fast paths: one `LOAD CSV` over a whole file = one statement/one fsync; or `UNWIND $rows AS row CREATE ...` in batches of "a few thousand rows" (the documented sweet spot); or `snapshot` durability mode for re-importable fresh loads. `LOAD CSV` file access is an opt-in capability (ADR-0081). The `.import` dot-command (json/graphml) is withdrawn. — [import-csv.md](https://github.com/relatedb/relate/blob/main/docs/guides/import-csv.md)
- Arrow is **export-side** in Python: `to_arrow()` returns a `pyarrow.Table` (optional `relate-db[arrow]` extra); no Arrow bulk-ingest API found in the docs. — local `relate/docs/api/python/description.md`
- Persistence: WAL + one snapshot codec per directory (Parquet shards or `graph.json`); single-file `.rl` bundle; markdown-vault codec also exists (used by relate-ideas). — [limitations.md](https://github.com/relatedb/relate/blob/main/docs/limitations.md), [relate-ideas README](https://github.com/relatedb/relate-ideas)

**Vector + fulltext**
- `CREATE VECTOR INDEX ... OPTIONS {indexConfig: {vector.dimensions, vector.similarity_function: 'cosine'|'euclidean'}}`; query via `SEARCH a IN (VECTOR INDEX idx FOR $q [WHERE a.prop = ...] LIMIT k) SCORE AS s` or `db.index.vector.queryNodes`. Pre-filter only on properties declared in the index's `WITH [...]`. — [relate/docs/guides/vector-similarity.md](https://github.com/relatedb/relate/blob/main/docs/guides/vector-similarity.md)
- **"A vector index is schema metadata, not an ANN structure: top-k search is an exact scan ... cost grows linearly with the number of indexed vectors (ADR-0256). The Neo4j HNSW tuning keys are accepted ... but do not change the scan."** Scan is SIMD-style f32 + bounded k-heap, "8-15x faster" than the prior path; vectors also carry a derived binary companion for exact pruning (ADR-0424); FLOAT16 coordinate type gated (ADR-0464). — [vector-similarity.md](https://github.com/relatedb/relate/blob/main/docs/guides/vector-similarity.md), [ADR-0256](https://github.com/relatedb/relate/blob/main/docs/adr/0256-vector-search-flat-scan-rewrite.md)
- Vector values: `vector(list, dims, FLOAT32|INT8|INT16|INT32)`; `vector_distance` metrics EUCLIDEAN, EUCLIDEAN_SQUARED, MANHATTAN, COSINE, DOT, HAMMING. — [vector-similarity.md](https://github.com/relatedb/relate/blob/main/docs/guides/vector-similarity.md)
- Hybrid = chaining `MATCH ... SEARCH` clauses (vector then fulltext, intersection semantics); RRF must be composed manually from `SCORE AS`. Fulltext supports analyzers, fuzzy `term~N`, wildcards, boosts, accent folding (ADR-0578/0583/0636). — [vector-similarity.md](https://github.com/relatedb/relate/blob/main/docs/guides/vector-similarity.md), local `relate/docs/reference/cypher-syntax.md` (~lines 220, 642–660)

**Paths / algorithms**
- Supported: `shortestPath()`, `allShortestPaths()` (bidirectional BFS, ADR-0025/0034; no hop cap, bounded by relationship count), Cypher 25 QPP with selectors `ANY SHORTEST`, `ALL SHORTEST`, `SHORTEST k`, `->+`, `{1,N}`. — local `relate/docs/reference/cypher-syntax.md` (lines 865–998)
- **No PageRank / community detection / centrality**: grep for pagerank|louvain|betweenness|gds. across docs/reference, limitations, engine-architecture, CHANGELOG returned nothing. README explicitly: Relate is "not ... an analytics engine". The organizers' own idea `gds-round-trip` proposes round-tripping subgraphs to Neo4j GDS for PageRank/communities — i.e., algorithms live outside Relate. — [README](https://github.com/relatedb/relate), local `relate-ideas/Project/gds-round-trip.md`
- Note: weighted shortest path (Dijkstra by edge weight) not documented; BFS is hop-count based (inference from ADR titles; unverified).

**MCP / extensions / WASM**
- MCP server exposes exactly 3 tools mirroring `mcp-neo4j-cypher`: `get_schema` (labels, rel types, sampled property types; `sample_size` default 1000), `read_cypher` (pure reads only; writes and DDL rejected), `write_cypher` (absent under `--read-only`). Transports: stdio and streamable HTTP (`relate serve --mcp PORT`), Basic auth on HTTP. Plan trees returned with each call. — [relate/docs/api/mcp/description.md + spec.md](https://github.com/relatedb/relate/tree/main/docs/api/mcp)
- `relate skill install` installs a CLI+Cypher+vector skill bundle into Claude Code, Cursor, Codex, Gemini CLI, etc. — [README](https://github.com/relatedb/relate)
- Extensions: a package dir under `~/.config/relate/extensions/` mounts as `relate run <name>`, speaking MCP stdio JSON-RPC to the host that owns the store; scaffold with `relate extension init` (sh/py/ts/rust); first-party examples `fs-to-graph`, `git-to-graph`, `relate-dungeon`, `relate-wire`, `relate-ideas`; install from GitHub pinned to tag/SHA. — [docs/api/extensions/description.md](https://github.com/relatedb/relate/tree/main/docs/api/extensions)
- WASM (`@relate/relate-wasm`): `wasm-bindgen --target web`, `new RelateDb()` = `:memory:`; `await RelateDb.open("opfs://<name>")` only in a dedicated Worker (OPFS sync access handles, **JSON snapshots**), **single-threaded**, no background checkpoint; IndexedDB not supported. — [docs/api/wasm/description.md](https://github.com/relatedb/relate/tree/main/docs/api/wasm)
- No documented WASM memory cap in the Relate docs (grep for 4 GiB/memory64 found nothing); wasm32 linear memory is architecturally ≤4 GiB and browsers often cap lower (general knowledge, not from Relate docs — unverified for this build).

**Versioning / time travel**
- WAL is redo for crash recovery + CDC replication slots (ADR-0045); no `AS OF`/point-in-time query was found. The organizers' `tiny-neural-nets-rendered` and `animated-graph-timelapse` ideas *assume* "time-travel to any epoch" via WAL/checkpoints, but that is an aspiration, not a documented query feature. Practical substitute: model versions explicitly (e.g., `step`/`epoch` properties or snapshot copies of `.rl` files). — [limitations.md](https://github.com/relatedb/relate/blob/main/docs/limitations.md), local `relate-ideas/Project/tiny-neural-nets-rendered.md`

**Organizer-published ideas (avoid duplicating)**
- `relate-ideas` vault: 180 Project notes; README graph has 384 nodes / 1,876 rels; top technologies by idea count: RelateDB 177, Cypher 167, WASM 101 (WASM is heavily favored). — [relate-ideas README](https://github.com/relatedb/relate-ideas)
- `tiny-neural-nets-rendered`: 2-layer MLP (≤ a couple dozen neurons) as weighted graph, animate training, Cypher over training history, WASM in a tab. Education, toy scale. — local `relate-ideas/Project/tiny-neural-nets-rendered.md`
- `connectome-explorer`: C. elegans (302 neurons, ~7k synapses) to FlyWire (~140k neurons), circuit-tracing Cypher queries. — local `relate-ideas/Project/connectome-explorer.md`
- `graph-native-agent-memory`: bi-temporal episode/entity/fact memory à la Zep/Graphiti, embedded, MCP. — local `relate-ideas/Project/graph-native-agent-memory.md`
- Others nearby: `gds-round-trip`, `animated-graph-timelapse`, `in-browser-knowledge-extraction` (WASM Relate + web-llm). **No idea about LLM interpretability / SAE features / attribution graphs exists** (grep for interpretab|sparse autoencoder|transformer|neuronpedia|circuit across Project/*.md matched only connectome/electrical-circuit uses). — local `relate-ideas/Project/`

### Inferences
- An "LLM brain" project is genuinely white space relative to the organizers' catalog, and it sits between three ideas they clearly like (tiny nets rendered, connectome explorer, agent memory) — a strong narrative fit ("connectome of a real LLM").
- Because there's no ANN, vector search over N features costs O(N·d). Rough estimate (unverified): 425k × 2304 f32 ≈ 3.9 GB of raw vector data — infeasible in browser WASM and tight on a 16 GB Mac alongside anything else. 26 layers × 16k = 425,984 features *without* vectors ≈ 425k × ~0.5–1 KB ≈ 0.2–0.4 GB logical (estimate from 276 B/node + text properties), which is fine natively and borderline in WASM.
- PageRank/"hub feature" metrics must be precomputed in Python (networkx/igraph) and written as node properties; this is acceptable and even matches the organizers' GDS-round-trip mental model.

### Gaps
- No published Relate benchmark for UNWIND batch throughput with large list/vector properties, nor exact bytes per stored `vector(..., FLOAT32)` property — must be measured in week 1.
- Actual WASM heap ceiling for `@relate/relate-wasm` not documented.
- relatedb.ai site and github.com/relatedb/relate issues were not separately fetched; findings rely on the in-repo docs (which the README says are the deep reference).

## Data volumes (attribution graphs, SAE/transcoder feature sets, decoder vectors) and bulk availability

### Takeaway
A single attribution graph is small (measured: **2.8 MB, 855 nodes, 34,801 links** for an 11-token Gemma-2-2B prompt), so dozens to hundreds of graphs fit comfortably in Relate even in WASM. Feature explanations for Gemma-2-2B GemmaScope SAEs are bulk-downloadable from a public S3 bucket (~94 MB for res-16k across all 26 layers), but **transcoder (the feature set circuit-tracer graphs reference) explanations are not in the bulk export** and full activation exports are 6–25 GB per SAE family.

### Cited Findings
- Measured: Neuronpedia featured graph `gemma-fact-dallas-austin` ("Fact: The capital of the state containing Dallas is", 11 tokens), source set `gemmascope-transcoder-16k`, generated by circuit-tracer 1.0.0 with `max_feature_nodes` 5000, pruning node_threshold 0.7 / edge_threshold 0.9 → JSON **2.8 MB**, **855 nodes** (697 transcoder features, 137 MLP error nodes, 11 embedding, 10 logit) and **34,801 links**. Node fields: `node_id, feature, layer, ctx_idx, feature_type, influence, activation, clerp`; link fields: `source, target, weight`. Metadata at `https://www.neuronpedia.org/api/graph/gemma-2-2b/<slug>` returns an S3 URL for the JSON. — [Neuronpedia graph API](https://www.neuronpedia.org/api/graph/gemma-2-2b/gemma-fact-dallas-austin), [graph JSON](https://neuronpedia-attrib.s3.us-east-1.amazonaws.com/user-graphs/cmao6p1xd0000ypedw0qhlhob/gemma-fact-dallas-austin.json)
- Less-pruned graphs are much bigger: on the same prompt a local circuit-tracer run produced a 7,397-node raw graph; after `create_graph_files` pruning, **1,596 nodes and ~399,406 links**. — [circuit-tracer PR #125](https://github.com/safety-research/circuit-tracer/issues/125)
- Neuronpedia's graph server README: "graph JSONs can be large (up to 100MB+ sometimes!)" so they're stored on S3. — [neuronpedia apps/graph README](https://github.com/hijohnnylin/neuronpedia/blob/main/apps/graph/README.md)
- Neuronpedia `/api/graph/generate` limits: prompt "Capped at 64 max tokens" (maxLength 10,000 chars), `maxNLogits` ≤ 15, `maxFeatureNodes` ≤ 10,000; returns public URL + node/link counts. — [neuronpedia webapp route.ts](https://github.com/hijohnnylin/neuronpedia/blob/main/apps/webapp/app/api/graph/generate/route.ts)
- Public bucket `neuronpedia-exports.s3.amazonaws.com` (listable, 424 objects): `explanations-only/` JSON per layer. Aggregated for Gemma-2-2B (26 files each): res-16k **94.1 MB**, mlp-16k 95.0 MB, att-16k 118.6 MB, res-65k 367.8 MB, mlp-65k 343.4 MB, att-65k 358.6 MB. Record format: `{"modelId","layer":"12-gemmascope-res-16k","index","description":"email addresses","explanationModelName":"gpt-4o-mini","typeName":"oai_token-act-pair"}`. — [S3 listing](https://neuronpedia-exports.s3.amazonaws.com/?list-type=2&prefix=explanations-only/), [sample file](https://neuronpedia-exports.s3.amazonaws.com/explanations-only/gemma-2-2b_12-gemmascope-res-16k.json)
- Full feature exports (activations + explanations + metadata) as zips: gemma-2-2b res-16k **7.28 GB**, mlp-16k 6.51 GB, att-16k 6.09 GB, res-65k 25.06 GB, mlp-65k 22.47 GB, att-65k 17.35 GB; gpt2-small res-jb 2.64 GB; pythia-70m res 1.41 GB; llama3.1-8b llamascope-res-32k 16.27 GB; `activation_density.zip` 0.4 GB. **No `gemmascope-transcoder-*`, CLT, or Qwen3 transcoder exports are in the bucket.** — [S3 listing](https://neuronpedia-exports.s3.amazonaws.com/?list-type=2)
- Neuronpedia scale: 60M+ latents, 50M+ explanations, 3B+ activations, 5+ TB; Neuronpedia is open source; the repo license is **Apache-2.0** (via GitHub API). — [Neuronpedia open-source blog](https://www.neuronpedia.org/blog/neuronpedia-is-now-open-source), [GitHub repo](https://github.com/hijohnnylin/neuronpedia)
- Transcoder weights are huge relative to the model: `mntss/clt-gemma-2-2b-2.5M` is **160 GiB**, `mwhanna/qwen3-4b-transcoders` 57 GiB; encoders per layer = width × d_model × 2 bytes. — [neuronpedia apps/graph README](https://github.com/hijohnnylin/neuronpedia/blob/main/apps/graph/README.md)
- circuit-tracer supports Gemma-2-2B PLTs/CLTs (426K and 2.5M features), Llama-3.2-1B, Qwen-3 PLTs 0.6B–14B, Gemma-3 PLTs (nnsight backend), GPT-OSS-20B CLT. — [circuit-tracer GitHub](https://github.com/safety-research/circuit-tracer)

### Inferences
- Decoder vectors as embeddings (estimate, unverified): Gemma-2-2B d_model = 2304. One f32 vector = 9.2 KB. One layer of 16k features = 151 MB; all 26 layers = ~3.9 GB; 65k width ×26 = ~15.7 GB. Practical options: (a) one or a few layers only (16k × 2304 f32 ≈ 151 MB per layer — fine natively, heavy for WASM); (b) PCA/random-project to 128–256 dims (16k × 256 × 4 B ≈ 17 MB/layer; all 26 layers ≈ 436 MB); (c) INT8 quantization via `vector(..., INT8)` (¼ size); (d) **embed the text explanations** with a small text model (e.g., 384-d) instead of decoder vectors — makes natural-language search ("features about deception") work and is much smaller (425k × 384 × 4 B ≈ 650 MB; 16k res features of a few layers ≈ tens of MB).
- Best "brain atlas" scope for 3 weeks: features **referenced by a curated set of 20–100 attribution graphs** (likely a few thousand to ~30k unique features), plus their explanations (from Neuronpedia per-feature API or graph `clerp`), plus graph edges. That keeps total graph < ~50 MB and works zero-install in WASM.
- Because transcoder explanations are not in the bulk export, the features in circuit-tracer graphs (gemmascope-transcoder-16k) need per-feature API fetches or self-generated autointerp labels; the graph JSON's `clerp` field may be empty (it was `""` in the sample node checked).

### Gaps
- Neuronpedia API rate limits and API-key quotas: docs.neuronpedia.org/api returned an empty page to the fetcher; not verified.
- Data license for explanations/activations (vs. Apache-2.0 code) not confirmed; GemmaScope weights are under Google's terms (not checked).
- Exact count of unique features across N graphs not measured.

## Compute on an Apple Silicon Mac (16 GB M5)

### Takeaway
circuit-tracer **runs on CPU** on Apple Silicon for Gemma-2-2B (confirmed on an M5 Max), but **MPS is not officially supported and currently broken on `main`** without open PRs (#120/#121/#122); with 16 GB RAM, local Gemma-2-2B attribution is marginal. Safest plan: generate graphs via **Neuronpedia's hosted generator/API** or a **free Colab/Kaggle GPU** (README says Gemma-2-2B works on Colab's 15 GB GPU), and keep the Mac for Relate, ingestion, UI and agent work.

### Cited Findings
- Maintainer reply (Oct 2026): "circuit-tracer doesn't actively support MPS at the moment, so I'm not surprised to hear this is broken." — [circuit-tracer issue #119](https://github.com/safety-research/circuit-tracer/issues/119)
- #119 (open): `ReplacementModel.from_pretrained("google/gemma-2-2b","gemma", device=mps)` + `attribute(...)` crashes on M1 with `lazy_decoder=True` (safetensors MPS slice indexing). Fix PR #120 open. — [issue #119](https://github.com/safety-research/circuit-tracer/issues/119), [PR #120](https://github.com/safety-research/circuit-tracer/issues/120)
- #121 (open): on MPS, loading Qwen3-0.6B transcoders silently produced **28/28 all-zero layers** (Metal dropped an oversized command buffer); the full data was "~26GB on my machine". — [PR #121](https://github.com/safety-research/circuit-tracer/issues/121)
- #122 (open): MPS einsum hits "MPSGraph does not support tensor dims larger than INT_MAX" at default batch_size 512; needs chunking. — [PR #122](https://github.com/safety-research/circuit-tracer/issues/122)
- #125 (open, 2026-11-14): on an **M5 Max**, torch 2.15, gemma-2-2b, `-t gemma`: `--device cpu` produced a 7,397-node graph with top logit " Austin"; `--device mps` works only with #120 applied and matches CPU (adjacency max abs diff 2.9e-4). The CLI currently has no `--device` flag (defaults to cuda else cpu). No timings given. — [PR #125](https://github.com/safety-research/circuit-tracer/issues/125)
- Contributor claims performance PRs could give "5-10x" speedup and 20–30% less memory (unmerged). — [issue #119 comments](https://github.com/safety-research/circuit-tracer/issues/119)
- circuit-tracer README: Gemma-2-2B is workable on limited GPUs; "Colab GPUs have 15GB of RAM"; defaults `max_feature_nodes` 7500, `batch_size` 256, node/edge thresholds 0.8/0.98. Neuronpedia offers on-demand Gemma-2-2B graph generation in the browser. — [circuit-tracer GitHub](https://github.com/safety-research/circuit-tracer), [Anthropic: open-source circuit tracing](https://www.anthropic.com/research/open-source-circuit-tracing)
- Neuronpedia graph server: peak memory driven by attribution backward pass; e.g., qwen3-4b OOMs at batch 128 on a 32 GiB card. Steering endpoint `/steer` exists (feature ablate/add at positions; returns default vs steered logits). — [neuronpedia apps/graph README](https://github.com/hijohnnylin/neuronpedia/blob/main/apps/graph/README.md)
- Existence proof: a paper ran Gemma-2-2B through TransformerLens on a **36 GB** Apple Silicon MacBook Pro via MPS in bfloat16. — [arXiv 2609.36265](https://arxiv.org/pdf/2609.36265)
- Gemma Scope SAEs for Gemma-2-2B are on HuggingFace and loadable via SAELens. — [google/gemma-scope-2b-pt-transcoders](https://huggingface.co/google/gemma-scope-2b-pt-transcoders)

### Inferences
- Memory estimate (unverified): Gemma-2-2B ≈ 2.6B params → ~10.5 GB fp32 / ~5.2 GB bf16. GemmaScope 16k transcoders: per layer W_enc + W_dec ≈ 2 × 16,384 × 2,304 ≈ 75M params → ~0.3 GB fp32, ~7.8 GB for 26 layers (lazy decoder loading reduces resident size). fp32 model + encoders alone ≈ 18 GB > 16 GB → swapping on this M5. **Local attribution on this Mac is not a reliable plan**; maybe feasible with bf16 + lazy encoders/decoders + small batch on CPU, slowly (minutes per prompt, unmeasured).
- SAE steering demo (model bf16 ~5 GB + 1–2 SAE layers ~0.3 GB each) is plausible on 16 GB via TransformerLens/SAELens on MPS or CPU, but unverified; Neuronpedia's hosted steering is the zero-risk fallback for a demo.
- Smaller-model path: Qwen3-0.6B has circuit-tracer PLTs, but #121 shows its transcoder set is ~26 GB on disk and MPS loading was buggy — CPU only.
- Recommended pipeline: precompute 30–100 graphs on Colab T4/L4 (or call Neuronpedia generate, ≤64 tokens/prompt), store JSONs in repo, import into Relate with a Python script (`UNWIND` batches of ~2–5k rows, `everysecond`/`snapshot` durability), export a `.rl`/JSON snapshot for the WASM demo.

### Gaps
- No measured wall-clock time per prompt for circuit-tracer on CPU/MPS on any Mac; no measured Colab T4 time found. Must benchmark day 1–2.
- SAELens/TransformerLens MPS issues not searched exhaustively.

## Competitive landscape of the Relate by Neo4j Hackathon

### Takeaway
At least **74 public repos** carry the `relate-neo4j-hackathon` topic (96 with topic `relate` created after 2026-11-10) as of 2026-11-21. The field is dominated by **agent memory / decision memory / code memory**, provenance/impact tracing, fraud/compliance, and browser-WASM explorers. **No entry about LLM interpretability, SAE features, attribution graphs or neural-network internals was found** — the closest is a "brain-network attention signals for product pitches" project (neuroscience-flavored marketing, not LLM internals).

### Cited Findings
- Hackathon: online, **Nov 11 – Dec 11, 2026**, on Devpost; build with Relate (open-source embedded DB for AI agents, launched at NODES 2026); prizes include a **Mac Studio or Mac mini**; submit description + public GitHub repo with setup README + **1–2 minute demo video**; solo allowed. Framing: connected data helps an agent "see how things relate instead of guessing". — [Neo4j announcement](https://neo4j.com/?p=437515), [Neo4j hackathon post](https://neo4j.com/?p=437988)
- Devpost page (relate-neo4j.devpost.com) returned HTTP 403 to the fetcher; participant count and exact judging-criteria wording not retrieved.
- GitHub topic `relate-neo4j-hackathon`: 74 repos (via `gh search repos --topic`). Representative entries (all created 2026-11-12 to 11-21):
  - Agent/team memory: `himanshu748/memory-pr` (agent memory as PRs), `coral-fox-12/codememory-relate`, `xXxTheDragonMasterxXx/codebase-memory-graph`, `roshameow/context-relay`, `1292215273loveseeker-dotcom/xiaoyuan-memory-graph`, `O1sumitkumar/clientgraph`, `cozion1/bezen-relate`, `SanjeeV-15/precedent`, `ZNLong2203/precedent`, `StartupBros-com/whygraph` (MCP), `juan-luca/hindsight`, `Tiannuryadins/knot`, `romangalaxys10-spec/warmpath`, `charlottebepbop/decision-ripple`, `Onlyaguest/yokoten-graph`.
  - GraphRAG/evidence: `gracelee087/handover-graphrag` (3 retrievers, 40-question eval, Claude tool-use agent), `Rebell-Leader/load-bearing` (retracted-science citation graph with CLI + MCP + browser viewer), `hkmpn9s6dh-commits/hackathon-2026-aftermath`, `cw20051219-commits/talent-graph-relate`, `arthcras/casefold` (KYC).
  - Fraud/security: `ikooq/dropnet` (296k real FTC reports, live WASM demo), `nimnusmik/echo-rings`, `kaustubh-darekar/GraphSentinel`, `georgeonweb3/aegis-graph`, `naplex666/auditgraph` (Solidity attack paths over MCP).
  - Impact/lineage/sim: `piecemakerz/Ripple`, `mhatipog/data-impact-graph`, `b33f/BOMvoyage` (temporal SBOM), `GGGODLIN/relate-chokepoint-lab` (WASM + CLI/MCP), `andwaller/faa-modernization-project-11389` (browser), `toskaman/unlock-accessibility-graph`, `SwinBle/Neo4jHackathon` (kidney exchange cycles).
  - ML-adjacent: `EastridgeAnalytics/subgraph-lab` (Neo4j subgraph → Relate → open-source graph models → push back; 4 stars, top-starred), `anjalisingh1818/brainprint` ("Predicted brain-network attention signals for product pitches").
  - Org/tooling: `relatedb/relate-mistral`, `ambystechcom/Ambystech.Relate` (.NET client), `johnymontana/relate-enola` (Neo4j DevRel author).
  — [GitHub topic search](https://github.com/topics/relate-neo4j-hackathon)
- Keyword searches (`relate interpretability`, `relate neural network graph`, `relate LLM attribution`, `relatedb transformer`, `relate sparse autoencoder`, `relate neo4j llm`, `relatedb embeddings`, created > 2026-11-10) returned **0 repos**. — [GitHub search](https://github.com/search?q=relate+interpretability&type=repositories)

### Inferences
- Agent memory is saturated (15+ entries); an LLM-interpretability "brain atlas" would stand out on novelty and pairs naturally with the organizers' AI-agent framing ("an agent that explains how another model thinks").
- Repos are only visible if public and tagged; many Devpost submissions may be private until the deadline, so true competitor count is likely higher (unverified).
- Strong competitors are already using the full stack (CLI + MCP + WASM viewer + evals) — e.g., load-bearing, handover-graphrag, dropnet — so the bar for "complete" is MCP + browser demo + real data.

### Gaps
- Devpost participant count, judging criteria and weights not retrieved (403). The user's phrase "effective use of connected context" could not be verified against the official rules page.

## Judging fit: demo formats likely to score on "connected context" (graph + retrieval + agent)

### Takeaway
The highest-leverage format, given Relate's actual strengths, is: **a zero-install WASM "LLM brain atlas" of curated attribution graphs + feature explanations, plus an MCP agent that answers "why did the model say X?" by hybrid retrieval (fulltext/vector over feature explanations) → graph traversal (shortest/QPP paths from token to logit) → cited path.** Keep vectors small, precompute algorithms, and show an agent query in the 1–2 min video.

### Cited Findings
- Organizers' framing: Relate is "embedded database for AI agents"; the hackathon is about agents seeing "how things relate instead of guessing". — [Neo4j announcement](https://neo4j.com/?p=437515)
- Relate's agent surface is MCP (`get_schema`, `read_cypher`, `write_cypher`) plus `relate skill install` for coding agents; `--safe` mode refuses unbounded scans for agent use. — [MCP docs](https://github.com/relatedb/relate/tree/main/docs/api/mcp), [limitations.md (Safe mode)](https://github.com/relatedb/relate/blob/main/docs/limitations.md)
- Organizer idea catalog weights WASM highly (101 of 180 ideas use WASM) and values "queryable pedagogy" (tiny-neural-nets-rendered) and circuit-tracing queries (connectome-explorer). — [relate-ideas README](https://github.com/relatedb/relate-ideas), local `relate-ideas/Project/*.md`
- Hybrid vector + fulltext + traversal is natively expressible: chained `MATCH ... SEARCH` clauses, then `MATCH p = SHORTEST 1 (t:Token)-[:INFLUENCES]->+(l:Logit)`. — [vector-similarity.md](https://github.com/relatedb/relate/blob/main/docs/guides/vector-similarity.md), local `cypher-syntax.md` (QPP section)

### Inferences
- Suggested schema: `(:Prompt)-[:HAS_TOKEN]->(:Token {pos})`, `(:Feature {layer, index, explanation, emb})`, per-graph `(:Activation {graph, ctx_idx, activation, influence})-[:OF]->(:Feature)`, `(:Activation)-[:ATTRIBUTES {weight}]->(:Activation|:Logit)`, plus `(:Feature)-[:CO_OCCURS {count}]->(:Feature)` aggregated across graphs → this "cross-prompt connectome" is the unique angle (Neuronpedia views one graph at a time).
- Demo beats: (1) type a concept ("Texas", "capital") → fulltext/vector hits on features; (2) jump to every prompt where that feature mattered; (3) agent over MCP answers "how does Gemma get from Dallas to Austin?" with the top-weight path; (4) optional: steering result (precomputed via Neuronpedia `/steer`) attached to the feature node.
- Scale for WASM safety: ≤ ~100 graphs × ~1k nodes/35k links ≈ 100k nodes / 3.5M links would be ~1.5 GB logical (estimate from ~440 B/edge) — too big; prune harder (edge_threshold ~0.8 or keep top-k edges per node) to stay ≲ 500k edges (~200–250 MB logical) for the browser, or keep the full set native and ship a subset to WASM.
- Risks to plan around: no ANN (keep vectors ≤ ~50k × 256-d), no PageRank (precompute in Python), MPS breakage (use Colab/Neuronpedia), WASM OPFS persists JSON snapshots only and is single-threaded (load a prebuilt snapshot at startup; measure load time early).

### Gaps
- Official judging criteria text not obtained; recommendations are inferred from organizer messaging and the ideas catalog.
- WASM load time for a ~100–250 MB graph snapshot not measured.
