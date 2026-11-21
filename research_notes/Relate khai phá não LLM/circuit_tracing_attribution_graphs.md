# Attribution Graphs, Circuit Tracing, Transcoders and CLTs (2023–2026): State of the Art and Open Artifacts for Loading into a Property-Graph DB

Research date: 2026-11-21. Primary sources checked this session: transformer-circuits.pub (methods, biology, index), the circuit-tracer GitHub repo (shallow clone, HEAD commit 2026-10-14, "fix: preserve inactive token positions in CLT reconstruction (#118)"), the Neuronpedia monorepo (`apps/graph`, `apps/webapp/app/api/graph/graph-schema.json`, real fixture graph JSONs), Neuronpedia's "Circuits Research Landscape" post, arXiv abstract pages, and Hugging Face dataset pages. Items marked **[unverified]** come from memory or search snippets and were not checked against a primary source this session.

---

## Q1. What do Anthropic's "Circuit Tracing" and "Biology of an LLM" (Mar 2025) actually do?

### Takeaway
They swap the model's MLPs for a cross-layer transcoder (CLT). For a single prompt they then build a "local replacement model" that reproduces the original exactly: attention patterns and normalization are frozen, and error terms are added. This turns the forward pass into a linear DAG of features, error nodes, token embeddings and logits. The DAG is pruned by influence on the logits, grouped by hand into supernodes, and checked by intervention. It gives satisfying insight on about 25% of prompts tried, and it does not explain attention (QK).

### Cited Findings
**Publication and authors**
- "Circuit Tracing: Revealing Computational Graphs in Language Models" was published 2025-03-27. Core contributors are Ameisen, Lindsey, Pearce, Gurnee, Turner, Chen and Citro, with Batson as correspondence author. — [Methods paper](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)

**CLT architecture and scale**
- Each layer's features read the residual stream through a linear encoder plus JumpReLU. Each feature writes to the MLP outputs of its own layer *and all later layers*, with a separate decoder per target layer. Training minimizes summed MSE plus a tanh sparsity penalty. — [Methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)
- Scale: 300K–10M features on an 18-layer model, and 300K–30M on Claude 3.5 Haiku. The largest Haiku CLT has 21.7% normalized reconstruction error at an average L0 of 235. The largest 18L CLT has 11.5% error at L0 88. The replacement model matches the original's top token on about 50% of prompts (18L). — [Methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)

**Local replacement model**
- For one prompt, attention patterns and LayerNorm denominators are frozen and an error term is added at each (token, layer). Activations and logits then match the original exactly on that prompt. — [Methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)

**Node types**
- **Output (logit) nodes:** candidate tokens covering 95% of probability mass, capped at 10.
- **Feature nodes:** active CLT features per (token position, layer), about 100 active per position.
- **Embedding nodes:** one per prompt token.
- **Error nodes:** the part of each MLP output the CLT fails to explain. They have no incoming edges.
- Source: [Methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)

**Edge semantics**
- An edge is a direct linear attribution: source activation × "virtual weight", computed with backward Jacobians and stop-gradients on nonlinearities. A feature's preactivation equals the sum of its incoming edges. Frozen attention means OV paths appear in edges but QK effects do not. — [Methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)

**Pruning**
- Indirect influence is computed as B = (I − A)⁻¹ − I on the unsigned, row-normalized adjacency matrix. Nodes and edges are kept until cumulative influence on the logits reaches a threshold (default 0.8 for nodes).
- Pruning cuts node count about 10× and loses about 20% of the explained behavior.
- Acronym example at different thresholds: 236 nodes at p95 (completeness 0.87), 137 at p90, 55 at p80 (0.70), 27 at p70.
- Unpruned graphs can have millions of edges. Pruned graphs usually have hundreds of nodes and tens of thousands of edges.
- Source: [Methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)

**Metrics, CLT vs per-layer transcoders (PLTs), 10M features**
- Replacement score: CLT 0.61 vs PLT 0.37.
- Completeness score: CLT 0.80 vs PLT 0.78, so about 20% of incoming edge weight comes from error nodes.
- Average path length: CLT 2.3 vs PLT 3.7.
- Source: [Methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)

**Supernodes and validation**
- Supernodes are *manual* groupings of (feature, position) nodes that share a role. The authors judged automated clustering insufficient. — [Methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)
- Validation uses "constrained patching": a supernode is steered, often to a negative value, and the changes in downstream nodes and logits are compared against the graph's prediction. Results were "largely consistent". Per-layer faithfulness is about 0.8 cosine and about 0.4 normalized MSE after one layer, and errors compound with depth. — [Methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)

**Key findings from "Biology" (Claude 3.5 Haiku, 2025-03-27)**
- **Two-hop reasoning:** Dallas → Texas → Austin, alongside a direct shortcut. Swapping the Texas features for California yields "Sacramento". — [Biology](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
- **Poem planning:** the model picks the rhyme word ("rabbit"/"habit") at the newline, *before* writing the line. Injecting "rabbit" made the line end with that word in 70% of 25 poems. — [Biology](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
- **Multilingual:** a language-independent core (antonym and size features) plus language-specific input and output features. The shared fraction is higher in Haiku than in a smaller model, and English looks like the default pathway. — [Biology](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
- **Addition (36+59):** a coarse-magnitude path (~92) runs in parallel with an exact ones-digit path (ends in 5). The model's own verbal explanation (carry the one) does not match this internal mechanism. — [Biology](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
- **Medical diagnosis:** the model forms an internal preeclampsia hypothesis that drives its follow-up question. Inhibiting it shifts the question toward biliary disease. — [Biology](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
- **Hallucination:** a default "can't answer" circuit is suppressed by "known entity" features (e.g., Michael Jordan). When those features misfire on a familiar name (Karpathy), the model fabricates. — [Biology](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
- **Refusal:** generic "harmful request" features, which the authors suggest are assembled during fine-tuning. — [Biology](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
- **BOMB acrostic jailbreak:** the model spells out the word without "recognizing" it. It refuses only at a sentence boundary ("However"), partly through attention that the method does not capture. — [Biology](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
- **CoT faithfulness and hidden goals:** the paper separates genuine, fabricated and backward-motivated reasoning. Hidden-goal mechanisms sit inside the "Assistant" persona. Only the introduction was read here; details are **[partially verified]**. — [Biology](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)

**Stated limitations of the Biology paper**
- Satisfying insight on only about 25% of prompts tried.
- Highlighted examples are a biased sample of successes.
- Intervention strengths were often large relative to the original activations.
- Source: [Biology](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)

### Inferences
- In a graph DB the natural model is a DAG with a layer/position "coordinate system". Every edge points forward in layer and from earlier or equal positions. Pruning keeps tokens and logits as anchors.
- "Supernode" is the human-labeled abstraction layer. It is exactly the kind of overlay (e.g., `(:Supernode)-[:CONTAINS]->(:Feature)`) that a DB can persist and share across graphs.

### Gaps
- Exact edge counts for Anthropic's published Haiku graphs: Anthropic's own graph JSONs are served from transformer-circuits.pub, but their size was not measured here.
- The full CoT and hidden-goal sections were not read (page truncated).

---

## Q2. Open-source tooling: circuit-tracer, Neuronpedia, supported models and transcoders, JSON schema, sizes, Mac/MPS, bulk datasets

### Takeaway
`circuit-tracer` (MIT) and Neuronpedia's graph server produce one JSON file per prompt with a simple, stable schema: `metadata`, `qParams`, and flat `nodes[]` and `links[]` lists keyed by string `node_id`. It maps almost 1:1 onto a property graph. Models run from Gemma-2-2B up to GPT-OSS-20B and Gemma-3-27B.

The binding constraint is transcoder size, not model size: CLT sets run to 57–160 GiB. The code has no MPS path, only CUDA or CPU. Public bulk datasets are thin. There are thousands of user graphs on Neuronpedia, but I found no single bulk dump; small HF datasets exist.

### Cited Findings
**Provenance and license**
- circuit-tracer was released 2025-05-29 by Anthropic Fellows (Michael Hanna, Mateusz Piotrowski) with Decode Research, and Neuronpedia hosts the frontend. — [Anthropic announcement](https://anthropic.com/research/open-source-circuit-tracing); [Neuronpedia blog](https://www.neuronpedia.org/blog/circuit-tracer)
- License is MIT, copyright 2024 Michael Hanna and Mateusz Piotrowski. The repo is under `safety-research/circuit-tracer`. Neuronpedia's generator metadata now points to `github.com/decoderesearch/circuit-tracer`, which suggests a move or mirror. — [circuit-tracer repo](https://github.com/safety-research/circuit-tracer); Neuronpedia fixture JSONs in [neuronpedia repo](https://github.com/hijohnnylin/neuronpedia) (`apps/graph/tests/fixtures/graphs/`)

**Supported models and transcoders (Hugging Face repos, per README, Nov 2026)** — [circuit-tracer README](https://github.com/safety-research/circuit-tracer)

| Model | Transcoder type | HF repo(s) | Notes |
|---|---|---|---|
| Gemma-2-2B | PLT (GemmaScope) | `mntss/gemma-scope-transcoders` | |
| Gemma-2-2B | CLT | `mntss/clt-gemma-2-2b-426k`, `mntss/clt-gemma-2-2b-2.5M` | |
| Llama-3.2-1B | PLT | `mntss/transcoder-Llama-3.2-1B` | |
| Llama-3.2-1B | CLT | `mntss/clt-llama-3.2-1b-524k` | |
| Qwen3 0.6B / 1.7B / 4B / 8B / 14B | PLT | `mwhanna/qwen3-*-transcoders(-lowl0)` | |
| GPT-OSS-20B | CLT | `mntss/clt-131k` | |
| Gemma-3 270M–27B (PT and IT) | PLT (GemmaScope-2) | collection `mwhanna/gemma-scope-2-transcoders-circuit-tracer` | requires nnsight backend |
| Llama-3.1-8B-Instruct | TopK PLT | `facebook/crv-8b-instruct-transcoders` | |

**Backends and pruning defaults**
- Backends: TransformerLens (default) and nnsight (experimental, slower). Neuronpedia's server adds an `interp_engine` backend that hooks any HF `AutoModelForCausalLM`. — [README](https://github.com/safety-research/circuit-tracer); [Neuronpedia graph server README](https://github.com/hijohnnylin/neuronpedia/tree/main/apps/graph)
- Attribution and pruning defaults:
  - `max_n_logits=10`
  - `desired_logit_prob=0.95`
  - `max_feature_nodes=7500`
  - `batch_size=256`
  - `node_threshold=0.8`
  - `edge_threshold=0.98`
  - Source: [README](https://github.com/safety-research/circuit-tracer)
- The CLI writes a raw `.pt` graph (`-o`) and/or a pruned JSON (`--slug`, `--graph_file_dir`), and can serve a local viewer on port 8041. — [README](https://github.com/safety-research/circuit-tracer)

**Exact exported JSON schema (verified in source and on real files)**

Top level: `{metadata, qParams, nodes[], links[]}`, plus optional `qk_only_nodes`. Defined in `circuit_tracer/frontend/graph_models.py` and `create_graph_files.py` ([repo](https://github.com/safety-research/circuit-tracer)), and in the canonical JSON Schema at `apps/webapp/app/api/graph/graph-schema.json` ([Neuronpedia](https://github.com/hijohnnylin/neuronpedia)).

`metadata` fields:
- Required: `slug`, `scan` (Neuronpedia model id, e.g. `"gemma-2-2b"`), `prompt_tokens[]`, `prompt`.
- Optional:
  - `transcoder_list`, `node_threshold`, `schema_version` (=1)
  - `feature_details{feature_json_base_url, neuronpedia_source_set, neuronpedia_lorsa_source_set}`
  - `info{description, creator_name, creator_url, source_urls[], generator{name, version, url}, create_time_ms}`
  - `generation_settings{max_n_logits, desired_logit_prob, batch_size, max_feature_nodes}`
  - `pruning_settings{node_threshold, edge_threshold}`

`qParams` (saved UI state, which is where human supernode labels live): `{pinnedIds[], supernodes[[...]], linkType, clickedId, sg_pos}`. Each supernode is a list whose first element is the label and whose remaining elements are node ids **[label-first convention unverified; type is `list[list[str]]`]**.

`nodes[]` fields: `node_id`, `feature` (int|null), `layer` (str|int), `ctx_idx`, `feature_type`, `jsNodeId`, `clerp` (label), `influence`, `activation`, `token_prob`, `is_target_logit`, `run_idx`, `reverse_ctx_idx`, and optional `qk_tracing_results`. `node_id` encodes the node type:
- **Feature:** `node_id = "{layer}_{feat_idx}_{pos}"`, `feature_type = "cross layer transcoder"` (also used for PLTs), `feature = cantor(layer, feat_idx)`, `activation` set, `influence` = cumulative-influence rank score.
- **Error:** `node_id = "{layer}_-1_{pos}"`, `feature_type = "mlp reconstruction error"`, `feature = -1`.
- **Embedding:** `node_id = "E_{vocab_id}_{pos}"`, `layer = "E"`, `feature_type = "embedding"`.
- **Logit:** `node_id = "{n_layers+1}_{vocab_id}_{last_pos}"`, `feature_type = "logit"`, `token_prob`, `is_target_logit`, `clerp = 'Output "tok" (p=…)'`.
- **CRM backend only:** `feature_type = "lorsa"` (attention features), with `qk_tracing_results{pair_wise_contributors[[q,k,attr]], top_q_marginal_contributors, top_k_marginal_contributors}`.

`links[]` fields: `{source, target, weight}`. `weight` is the signed direct-effect attribution from the adjacency matrix, `A[target, source]`. Only edges that survive pruning are written, and nodes with no surviving edges are dropped except embeddings and logits.

`graph-metadata.json` is an index file `{graphs:[metadata...]}` that is appended per slug. — [create_graph_files.py / frontend/utils.py](https://github.com/safety-research/circuit-tracer)

Feature-detail JSON (the "Anthropic feature format", served per feature) has these fields: `transcoder_id`, `index`, `examples_quantiles[{quantile_name, examples[{tokens[], tokens_acts_list[], train_token_ind, is_repeated_datapoint}]}]`, `top_logits[]`, `bottom_logits[]`, `act_min`, `act_max`, `quantile_values[]`, `histogram[]`, `activation_frequency`. — [feature_models.py](https://github.com/safety-research/circuit-tracer)

**Real example records (from Neuronpedia test fixtures, prompt "<bos>123", 2026)**
- Feature node: `{"node_id":"0_18753_3","feature":175865634,"layer":"0","ctx_idx":3,"feature_type":"cross layer transcoder","influence":0.405,"activation":5.59,...}`
- Link: `{"source":"E_2_0","target":"0_18753_3","weight":-2.39}`
- Source: [Neuronpedia repo fixtures](https://github.com/hijohnnylin/neuronpedia)

**Graph sizes**
- Tiny fixtures with aggressive pruning (node_threshold 0.5, edge_threshold 0.8, `max_feature_nodes` 3000, 4 tokens):
  - Gemma-2-2B CLT-2.5M: 24 nodes / 75 links, 12 KB.
  - Gemma-2-2B GemmaScope-16k PLT: 49 / 238, 29 KB. The PLT has more error nodes (10 vs 2).
  - Qwen3-4B PLT: 122 / 877, 88 KB.
  - Source: measured locally from [Neuronpedia fixtures](https://github.com/hijohnnylin/neuronpedia)
- Neuronpedia's README example "1 2 " on Gemma-2-2B (node_threshold 0.8, edge_threshold 0.85, `max_feature_nodes` 5000) is "a large text response (2MB)". — [graph server README](https://github.com/hijohnnylin/neuronpedia/tree/main/apps/graph)
- Anthropic: pruned graphs usually have hundreds of nodes and tens of thousands of edges, and unpruned graphs can have millions of edges. — [Methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)
- The raw `.pt` file holds the full adjacency matrix. Its size is (n_features_selected + n_layers·n_pos + n_pos + n_logits)², with up to 7,500 features by default. This is derived from `graph.py` and `create_graph_files.py`; an exact file size was not measured. — [repo](https://github.com/safety-research/circuit-tracer)

**Compute, disk and Mac**
- Transcoder downloads dominate: `mwhanna/qwen3-4b-transcoders` is **57 GiB**, `mntss/clt-gemma-2-2b-2.5M` is **160 GiB** (Neuronpedia pods get 250 GB disk).
- Resident memory with lazy encoders and decoders on a 32 GiB card: about 8.9 GiB (qwen3-4b) and 6.3 GiB (2.5M CLT). Peak memory comes from the backward pass: qwen3-4b OOMs at batch 128 but runs at 48.
- Source: [Neuronpedia graph server README](https://github.com/hijohnnylin/neuronpedia/tree/main/apps/graph)
- Gemma-2-2B "works with limited GPU resources", e.g. a 15 GB Colab GPU. The Llama demo is not supported on Colab. — [README](https://github.com/safety-research/circuit-tracer)
- MPS: the code selects `"cuda" if torch.cuda.is_available() else "cpu"` (`utils/__init__.py`, `create_graph_files.py`), and the source contains no `mps` string. Offload options are `cpu` and `disk`. So there is no official Apple-GPU path; a Mac would run on CPU. Whether manually passing an `mps` device works is **[unverified]**. — [repo source](https://github.com/safety-research/circuit-tracer)
- The OpenMOSS CRM (Lorsa + transcoders) backend on Qwen3-1.7B needs about 24 GB VRAM for 8x/k64 and 40 GB+ for 32x. — [graph server README](https://github.com/hijohnnylin/neuronpedia/tree/main/apps/graph)

**Neuronpedia hosting and steering**
- Neuronpedia hosts generation, the UI (pin, supernodes, subgraph save), and steering.
- Usage: "almost 5000" user graphs by June 2025 and "over 7,000" by August 2025. Steering and intervention support plus Qwen3-4B generation were added in August 2025. — [Neuronpedia landscape post](https://www.neuronpedia.org/graph/info); search summary of the [Neuronpedia blog](https://www.neuronpedia.org/blog/circuit-tracer)
- The Neuronpedia API includes `GET /api/graph/{modelId}/{slug}` (returns graph metadata), plus `generate`, `save-to-db`, `subgraph/save|list|list-featured` and `signed-put` routes. Graph JSON is uploaded to S3 via presigned URLs. — [Neuronpedia webapp routes](https://github.com/hijohnnylin/neuronpedia)
- Neuronpedia is open source; the license was not checked here **[unverified]**.

**Bulk datasets**
- I found **no official bulk dump of Neuronpedia's user graphs**.
- HF datasets from `siddharthmb` ("2026.TA.*", tied to arXiv 2602.20904 "Transcoder Adapters for Reasoning-Model Diffing") hold Gemma-2-2B base-vs-adapter "fused" graphs. Example: `attribution_big_graphs` has 12 graphs, 849 MB total, no stated license, an undocumented file schema, and a broken HF viewer. Other sets in the series hold 48–70 graphs each. — [HF dataset](https://huggingface.co/datasets/siddharthmb/2026.TA.attribution_big_graphs); search snippets for sibling sets
- Patel, Zhang and Hu (2026) automatically annotated 1,000 graphs from Wikipedia completions. Whether that data was released is **[unverified]**. — [arXiv 2608.02632](https://arxiv.org/abs/2608.02632)

### Inferences
- **Mapping to Relate/Cypher:**
  - `(:Prompt {slug, prompt, scan, transcoder_set})`
  - `(:Token {pos, text})`
  - `(:FeatureNode {layer, feat_idx, ctx_idx, activation, influence})` as an *instance* of `(:Feature {model, transcoder_set, layer, feat_idx, label})`. The global feature identity is (scan, transcoder_set, layer, feat_idx). It is *not* `node_id`, which is position-specific.
  - `(:ErrorNode)`, `(:Logit {token, prob})`
  - `-[:ATTRIBUTES {weight}]->` edges
  - Separating instance nodes from global Feature nodes is the key design choice: it lets you query across prompts.
- 849 MB for 12 fused graphs (8,192 max feature nodes) shows that large-budget graphs can run 50–100 MB each. For a hackathon, generate at `max_feature_nodes` around 1–3k with pruned JSON so a graph stays at 10³ nodes and 10⁴ edges.
- On a Mac, the practical route is to (a) download existing graph JSONs from Neuronpedia or HF, or (b) generate on a cloud GPU (Colab T4/L4 with Gemma-2-2B and GemmaScope PLTs). Downloading a 160 GiB CLT to a laptop is impractical.

### Gaps
- Is there a public "list all graphs" endpoint or bulk export on Neuronpedia? Only `list-owned` and featured subgraphs were seen.
- The exact semantics of `qParams.supernodes` element order.
- Neuronpedia and GemmaScope transcoder licenses (Gemma weights carry Gemma terms) were not verified.

---

## Q3. Follow-up research 2024–2026

### Takeaway
The field has (i) extended graphs to attention: Anthropic's QK attributions (Jul 2025) and OpenMOSS's Lorsa/CRM, now in Neuronpedia; (ii) shown that transcoders, especially CLTs, beat SAEs and PLTs for circuits; (iii) built scaling and automation tooling in 2026 (CLT-Forge, LLM supernode annotation, hierarchical decomposition); and (iv) at Anthropic, moved toward complementary lenses (introspection, NLAs, J-lens/global workspace) rather than new attribution-graph papers.

### Cited Findings
**Precursors**
- *Sparse Feature Circuits* (Marks et al., 2024; arXiv 2403.19647) builds SAE-feature circuits via attribution patching. *Transcoders Find Interpretable LLM Feature Circuits* (Dunefsky, Chanin, Nanda, 2024; arXiv 2406.11944) introduced transcoders for input-invariant weight-based circuit analysis. *Transcoders Beat Sparse Autoencoders for Interpretability* (Paulo, Shabalin, Belrose, EleutherAI, 2025; arXiv 2501.18823) proposed skip transcoders. — **[unverified this session; from memory]**

**Collaborative landscape (Aug 2025)**
- Anthropic, Decode, EleutherAI, Goodfire and Google DeepMind (Lindsey, Ameisen, Nanda, Shabalin, Piotrowski, McGrath, Hanna, Lin et al.) published a joint landscape report. It covers implementations: circuit-tracer, EleutherAI's "Attribute" library (CLT support), and Goodfire's version (GPT-2 greater-than).
- Replications covered: Dallas→Texas→Austin in Gemma-2-2B; language-agnostic multilingual reasoning; clause-boundary features in Llama-3.2-1B. The "rabbit/bent" rhyme result may instead be a feature-splitting artifact.
- Source: [The Circuits Research Landscape, Aug 2025](https://www.neuronpedia.org/graph/info)
- Transcoder comparisons:
  - CLTs beat PLTs even at matched parameter count.
  - JumpReLU works best for CLTs; TopK needs less tuning.
  - Skip PLTs show no significant gain on GPT-2 but a net advantage on Llama-3.2-1B.
  - KL finetuning cut KL from 0.33 to 0.20 but reduced replacement score from 0.723 to 0.705.
  - Advice: train with L0 about 5–10× above the target post-pruning sparsity, then prune.
  - Source: [Landscape](https://www.neuronpedia.org/graph/info)

**Attention**
- Anthropic, Jul 2025: "Tracing Attention Computation Through Feature Interactions" (Kamath et al.) adds QK attributions, which treat head scores as bilinear in query-side and key-side features, and attaches per-head contributions to edges. — [transformer-circuits.pub index](https://transformer-circuits.pub/); [attention-qk](https://transformer-circuits.pub/2025/attention-qk/)
- Earlier: "Progress on Attention" (Apr 2025). — [index](https://transformer-circuits.pub/)
- Lorsa (OpenMOSS, arXiv 2504.20938) is a sparse attention replacement. Neuronpedia's graph server ships an `lm-saes-crm` engine ("Complete Replacement Model", transcoders + Lorsa) with `enable_qk_tracing`, `qk_top_fraction` and `qk_topk` request params. Checkpoints exist only for `OpenMOSS-Team/Llama-Scope-2-Qwen3-1.7B`. — [graph server README and schemas.py](https://github.com/hijohnnylin/neuronpedia/tree/main/apps/graph)
- ACC++ (arXiv 2602.13483) builds prompt-specific attention circuits without replacement models. — search snippet **[abstract not read]**

**Other Anthropic 2025–2026 work** — [index](https://transformer-circuits.pub/)
- 2025:
  - "Sparse mixtures of linear transforms" (MOLT), a new transcoder variant, Jul 2025.
  - "A Toy Model of Mechanistic (Un)Faithfulness" (how transcoders mislead), Jul 2025.
  - "Toy Model of Interference Weights", Jul 2025.
  - Persona update, Aug 2025.
  - "Emergent Introspective Awareness" (Lindsey), Oct 2025.
  - Counting-manifold geometry, Oct 2025.
  - Activation Oracles cross-post, Dec 2025.
- 2026:
  - Emotion concepts in Sonnet 4.5, Apr 2026.
  - HeadVis (attention visualization tool), May 2026.
  - Natural Language Autoencoders, May 2026.
  - "Understanding features through their downstream connections" update, May 2026.
  - "Verbalizable Representations Form a Global Workspace" (Gurnee et al.), Jul 2026: the J-lens. It builds attribution graphs from J-lens vectors, which are "much less complete" than dictionary graphs.
  - Interference weights in a tiny LM, Aug 2026.
  - J-lens extension, Oct 2026.
  - No article in the index is specifically about CLTs.
- Anthropic's NLA page says SAEs and attribution graphs need trained researchers to interpret. Claude Opus 4.6's system card reportedly used attribution graphs built on "weakly causal crosscoders". — search snippets of [Anthropic NLA](https://www.anthropic.com/research/natural-language-autoencoders) and the [Opus 4.6 system card](https://assets.claude.com/0dd865075ad3132672ee0ab40b05a53f14cf5288.pdf) **[snippet-level]**

**2026 open-source and academic work**
- CLT-Forge (Draye, …, Jin, Schölkopf; arXiv 2603.21014, v1 2026-03-22, v2 2026-07-21) offers distributed CLT training with sharding, compressed activation caching, auto-interp, Circuit-Tracer attribution, and a viz UI. Code is at github.com/LLM-Interp/CLT-Forge (code license not stated). — [arXiv](https://arxiv.org/abs/2603.21014)
- "LLMs Can Annotate Attribution Graphs" (Patel, Zhang, Hu; arXiv 2608.02632, 2026-07-28, ICML MI workshop) uses LLM supernode grouping from feature descriptions. It reaches parity with human supernodes on auto-interp metrics, recovers the intermediate hop in 97/100 two-hop Capitals prompts, and annotated 1,000 Wikipedia graphs with LLM-judge triage. — [arXiv](https://arxiv.org/abs/2608.02632)
- Titles seen in search results only, abstracts not read **[unverified]**:
  - "Hierarchical Sparse Circuit Extraction … Scalable Attribution Graph Decomposition" (arXiv 2601.12879)
  - "Cross-Layer TopK" transcoders (arXiv 2611.09233)
  - "Circuit-Diff" (arXiv 2609.23892)
  - "How Do Linear Probes Emerge? A Circuit-Tracing Framework" (arXiv 2608.27510)
  - "Transcoder Adapters for Reasoning-Model Diffing" (arXiv 2602.20904)
  - openCLT (github etredal)
  - Source: [search results](https://arxiv.org/pdf/2601.12879)

### Inferences
- The newest schema features (`lorsa` nodes, `qk_tracing_results`, `qk_only_nodes`) mean a DB loader should treat `feature_type` as an open enum and store QK triples as extra relationship types, e.g. `[:QK_PAIR {attr}]`.
- Momentum in 2026 is toward automation and scale (auto-annotation, many-graph triage, model diffing via fused graphs), which fits a graph-DB "explore many graphs" product.

### Gaps
- No Anthropic 2026 paper dedicated to attribution-graph methodology was found; the May 2026 "downstream connections" update was not read.
- The EleutherAI "Attribute" repo and its output format were not checked.

---

## Q4. Known limitations and critiques

### Takeaway
Graphs explain a simplified, prompt-local replacement model. Attention is frozen (QK is missing unless extended). Roughly 20% (CLT) or more (PLT) of the graph's input weight is error "dark matter". Inhibition and absent features are hard to see. Graphs are complex and need manual labeling. Faithfulness to the real MLPs is not guaranteed.

### Cited Findings
- Anthropic's seven stated limitations:
  1. Missing QK/attention circuits.
  2. Reconstruction error / "dark matter".
  3. Inactive features and inhibitory circuits.
  4. Graph complexity.
  5. Features at the wrong abstraction level (splitting, absorption).
  6. Difficulty with global circuits.
  7. Mechanistic unfaithfulness.
  - Source: [Methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)
- Error fraction: CLT completeness 0.80 (about 20% error input) vs PLT 0.78, and replacement score 0.61 vs 0.37. — [Methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)
- On open models: "Error nodes are simply too prevalent in graphs and block us from tracing the important circuits". Graphs are "execution traces" rather than algorithms. Transcoders "shatter" geometry (the addition helix is not recovered). Graphs do not explain why an alternative did not happen. Small-model results are less striking than Haiku's. — [Landscape](https://www.neuronpedia.org/graph/info)
- Only about 25% of prompts give satisfying insight, and showcased examples are biased. — [Biology](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
- Anthropic's own toy model shows how transcoders can be mechanistically unfaithful (Jul 2025). — [index](https://transformer-circuits.pub/)
- J-lens attribution graphs are much less complete than dictionary graphs. — [Global workspace, Jul 2026](https://transformer-circuits.pub/2026/workspace/index.html) (snippet-level)
- bf16 attribution is reproducible only to about 0.3 relative error within a backend; compare in fp32. — [graph server README](https://github.com/hijohnnylin/neuronpedia/tree/main/apps/graph)

### Inferences
- A DB loader should keep error nodes, not drop them, and expose per-graph "error share" metrics (sum of |weights| from error nodes). That makes faithfulness visible and lets users filter for "clean" graphs.
- Edge weights depend on precision and pruning settings. Store `generation_settings` and `pruning_settings` on the Prompt node so graphs can be compared fairly.

### Gaps
- No quantitative cross-model table of error fraction for the open transcoders (GemmaScope vs CLT-2.5M vs Qwen3) was found, beyond the tiny fixture counts above (error nodes: CLT 2/24, PLT 10/49, Qwen3 PLT 28/122).

---

## Q5. Where researchers say tooling is lacking: the novelty gaps a graph DB could fill

### Takeaway
The repeated asks are: merge and aggregate graphs across prompts into global circuits; make supernode grouping, pathway finding and validation systematic or automated; find suppressive edges; scale to long contexts; target non-logit quantities; and triage many graphs. Today each graph is an isolated JSON file viewed one at a time. Cross-graph search and comparison is essentially unaddressed by public tools.

### Cited Findings
- The landscape report's future-work list:
  - merging graphs from multiple prompts into a more global picture
  - systematizing or automating supernode grouping, pathway identification and validation
  - identifying suppressive edges
  - scaling to long contexts
  - targeting probe readouts or feature activations instead of logits
  - Goodfire specifically suggests studying graphs across many inputs for a global view.
  - Source: [Landscape](https://www.neuronpedia.org/graph/info)
- Anthropic: global circuits are a stated limitation. Supernode grouping is manual and automated clustering "insufficient". Graph complexity is a limitation. CLT "global weights" exist but were harder to interpret than local graphs. — [Methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html); [Biology](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
- The manual supernode step is "time-intensive". LLM annotation plus an LLM judge was proposed to triage 1,000 graphs. The authors note their grouping ignores spatial information, attribution flow and backward-from-output search. — [arXiv 2608.02632](https://arxiv.org/abs/2608.02632); search summary
- Anthropic (May 2026, NLA): attribution graphs need trained researchers to interpret. — [Anthropic NLA page](https://www.anthropic.com/research/natural-language-autoencoders) (snippet-level)
- The current tooling is a per-graph viewer. Neuronpedia stores graph JSON blobs (S3 presigned upload) plus saved subgraphs. The circuit-tracer `graph-metadata.json` is just a list of per-slug metadata. Neither has cross-graph query. — [Neuronpedia webapp routes](https://github.com/hijohnnylin/neuronpedia); [circuit-tracer](https://github.com/safety-research/circuit-tracer)

### Inferences (hackathon opportunities for Relate)
1. **Cross-prompt feature index.** Promote each `(scan, transcoder, layer, feat_idx)` to a global `:Feature` node. Each graph's feature nodes become `:ACTIVATES_IN` instances. Cypher can then answer "in which prompts does feature X lie on a high-influence path to logit Y?" and "which features recur across all capital-city prompts?". This is the cheapest form of "global circuit" aggregation.
2. **Aggregated circuit graph.** Sum or average edge weights between global features across N graphs to get an empirical prompt-family circuit, a data-driven counterpart to Anthropic's hard-to-read "global weights".
3. **Graph diffing.** Compare a prompt with a counterfactual, base vs IT, or base vs adapter (cf. fused graphs in arXiv 2602.20904) via set and path differences in Cypher.
4. **Path queries.** Variable-length paths `(:Token)-[:ATTRIBUTES*]->(:Logit)` with weight products, top-k paths, and inhibitory (negative-weight) paths. This directly targets the "suppressive edges" gap.
5. **Persistent, shareable supernodes and labels.** Store human or LLM supernode labels as first-class nodes reusable across graphs. Neuronpedia keeps them only in per-graph `qParams`.
6. **Faithfulness dashboard.** Per-graph error-share and replacement or completeness scores (`compute_graph_scores` exists in `graph.py`) for filtering.
- Recommended data plan: start from the small Neuronpedia fixtures, a few Neuronpedia-hosted graphs, and HF `siddharthmb` sets. Generate more on a cloud GPU with Gemma-2-2B + GemmaScope PLTs (`--transcoder_set gemma`) at modest `max_feature_nodes`.

### Gaps
- I could not confirm whether any existing project already loads attribution graphs into Neo4j or another graph DB. No such project surfaced in the searches run.
- Neuronpedia's bulk access policy and rate limits are unknown.
