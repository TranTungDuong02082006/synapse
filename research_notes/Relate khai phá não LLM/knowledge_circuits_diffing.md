# How knowledge and computation are organized inside LLMs, as graphs (2022–2026)

Scope: factual recall circuits, knowledge graphs latent in or extracted from models, automated circuit discovery, model diffing, training dynamics, and novelty gaps. The goal is to inform "Relate: explore the brain of an LLM", a property-graph (Cypher + vector) atlas of LLM internals.

Verification legend: items marked **[V]** were checked against a primary source (arXiv abstract, GitHub, or official page) during this session (2026-11-21). Items marked **[M]** are canonical papers cited from the researcher's background knowledge, with arXiv IDs given so they can be spot-checked. They were not re-fetched this session. Items marked **[S]** are known only from search snippets: the full text was not read.

---

## 1. Factual recall mechanisms: where facts live and how they are retrieved

### Takeaway
Factual recall in decoder LMs is best described as a multi-stage pipeline. Early and mid MLPs at the last subject token enrich the subject representation. Attention then moves that information to the last token. Relation-specific attention heads extract the attribute. Much of the relation decoding is roughly linear (an affine map). The pipeline maps naturally onto a typed graph: (Entity) -[enriched_by]-> (MLP layer/feature) -[read_by]-> (Head) -[outputs]-> (Attribute). The big caveat is that "where a fact is stored" (localization) does not reliably predict where editing works best, and multi-hop composition is often not done latently.

### Cited Findings
- **ROME** (Meng et al., NeurIPS 2022) used causal tracing to find that mid-layer MLPs at the last subject token are decisive for factual associations. It edits a single fact through a rank-one update to one MLP, treating the MLP as a key-value store. **[M]** — [arXiv 2202.05262](https://arxiv.org/abs/2202.05262)
- **MEMIT** (Meng et al., ICLR 2023) scales this to thousands of edits spread across a range of MLP layers. **[M]** — [arXiv 2210.07229](https://arxiv.org/abs/2210.07229)
- **Knowledge neurons** (Dai et al., ACL 2022) use integrated-gradients attribution to find individual FFN neurons whose activation correlates with expressing a specific fact. **[M]** — [arXiv 2104.08696](https://arxiv.org/abs/2104.08696)
- **Dissecting Recall of Factual Associations** (Geva et al., EMNLP 2023) describes a three-step flow:
  1. MLPs enrich the subject representation at the subject position.
  2. Relation information propagates to the last token.
  3. "Attribute extraction" attention heads pull the attribute from the subject representation. Many such heads encode subject-attribute mappings in their parameters.

  **[M]** — [arXiv 2304.14767](https://arxiv.org/abs/2304.14767)
- **Linearity of Relation Decoding** (Hernandez et al., ICLR 2024) finds that, for many relations, decoding the attribute from the subject representation is well approximated by a single affine transformation, the "linear relational embedding" (LRE), obtained from the model's Jacobian. Faithfulness varies by relation: some relations, especially commonsense or less factual ones, are not linear. **[M]** — [arXiv 2308.09124](https://arxiv.org/abs/2308.09124)
- **Do LLMs latently perform multi-hop reasoning?** (Yang et al., ACL 2024) found evidence of latent first-hop recall (the bridge entity becomes more salient). Evidence for the full two-hop composition was weaker and depended on relation type. **[M]** — [arXiv 2402.16837](https://arxiv.org/abs/2402.16837)
- **Hopping Too Late** (Biran et al., EMNLP 2024) finds that the bridge entity is resolved in early-to-mid layers, but the second hop starts in later layers. Those layers may no longer hold the needed knowledge, which explains two-hop failures. "Back-patching" earlier hidden states into later positions fixes some failures. **[M]** — [arXiv 2406.12775](https://arxiv.org/abs/2406.12775)
- **The Two-Hop Curse** (Balesni et al., 2024/25) shows that models fine-tuned on A→B and B→C facts fail to answer A→C without chain-of-thought when the facts were learned separately. They succeed when both facts appear in context or when CoT is allowed. **[M]** — [arXiv 2411.16353](https://arxiv.org/abs/2411.16353)
- **Critique: Does Localization Inform Editing?** (Hase et al., NeurIPS 2023) found that causal-tracing localization results are essentially uncorrelated with which layer gives the best ROME/MEMIT edit success. "Where the fact is stored" according to tracing is not a good guide to "where to intervene". **[M]** — [arXiv 2301.04213](https://arxiv.org/abs/2301.04213)
- **2026 edit-diffing:** *Circuit-Diff* rebuilds attribution graphs through the same frozen cross-layer transcoder before and after a factual knowledge edit on Gemma-2-2B (CLT `mntss/clt-gemma-2-2b-426k`). It aligns the two graphs node-for-node and edge-for-edge and labels features as appeared, disappeared, or reweighted. It ranks nodes by six "node-movement" scores and causally verifies them through ablation and patching. Outputs are parquet node/edge tables plus viewer JSON, with edges capped at 1,500 per graph. The repo says "NeurIPS 2026 paper code", but its citation reads "Under review, 2026". **[V]** — [GitHub edwardF8/Circuit-Diff](https://github.com/edwardF8/Circuit-Diff); paper [arXiv 2609.23892](https://arxiv.org/pdf/2609.23892) **[S]**

### Inferences
- A practical graph schema for facts:
  - `(:Entity)-[:SUBJECT_OF]->(:Prompt)`
  - `(:Prompt)-[:ACTIVATES {act}]->(:Feature {layer, type:MLP|attn|transcoder})`
  - `(:Head {layer, idx})-[:EXTRACTS {relation}]->(:Attribute)`
  - `(:Relation)-[:HAS_LRE {faithfulness}]->(:Matrix)`, with the matrix stored as a vector or blob.

  LRE faithfulness per relation is a cheap, queryable property.
- Hase et al. argue for storing *both* "localization" evidence edges (causal tracing) and "intervention efficacy" edges (edit success per layer), and showing where they disagree. That disagreement is an interesting thing to visualize in its own right.
- Multi-hop failures ("hopping too late") make a good demo query: show the layer at which the bridge entity is resolved, and whether the second-hop relation heads fire after it.

### Gaps
- I did not re-verify the ROME, MEMIT, Geva, Hernandez, Yang, Biran, or Balesni details this session, so numbers were left out deliberately.
- I did not check whether Circuit-Diff was accepted at NeurIPS 2026. The repo and citation disagree.
- I found no 2025–2026 work giving a consolidated, released "per-fact circuit dataset" across thousands of facts.

---

## 2. Extracting knowledge graphs from models: black-box versus white-box

### Takeaway
Two very different lines of work exist:
1. **Black-box materialization.** The LLM is prompted to emit triples (LAMA, then GPTKB). This yields a real entity-relation KG with entities and literals as nodes and relations as edges, but it says nothing about internals.
2. **White-box representations.** Probes, world models, knowledge circuits, and SAE feature graphs yield graphs over *model components or features*, not over named-world entities.

The 2026 literature still largely stops at feature or concept graphs. Bridging the two, by linking each GPTKB-style triple to the internal circuit or features that produce it, appears to be open.

### Cited Findings
- **LM-as-KB origin:** LAMA (Petroni et al., EMNLP 2019) probes cloze-style factual knowledge. **[M]** — [arXiv 1909.01066](https://arxiv.org/abs/1909.01066)
- **GPTKB** (Hu, Ghosh, Nguyen, Razniewski; MPI-Inf) prompted GPT-4o-mini recursively:
  - It elicits triples for a subject and enqueues newly encountered named entities.
  - The result is about 101M triples over more than 2.9M entities in later arXiv versions. Version 2 and the website say 105M.
  - Cost is about 1% of previous KB construction projects.
  - Access is a 3.8 GB TTL download, a browsing UI, and SPARQL.
  - Its stated purpose is analyzing the model's knowledge: scale, accuracy, bias, cutoff, and consistency.

  The paper title changed across versions, ending as "Enabling LLM Knowledge Analysis via Extensive Materialization". **[V/S]** — [arXiv 2411.04920 v4](https://arxiv.org/html/2411.04920v4); [gptkb.mpi-inf.mpg.de](https://gptkb.mpi-inf.mpg.de)
- **Othello-GPT** (Li et al., ICLR 2023) found that a GPT trained only on move sequences develops an internal board-state representation, which nonlinear probes recover and interventions can edit. Nanda et al. (2023) showed the representation is *linear* when encoded as "mine/theirs" rather than "black/white". **[M]** — [arXiv 2210.13382](https://arxiv.org/abs/2210.13382); [arXiv 2309.00941](https://arxiv.org/abs/2309.00941)
- **Language Models Represent Space and Time** (Gurnee & Tegmark, ICLR 2024): linear probes on Llama-2 activations recover the latitude/longitude of places and the dates of events/people, and individual "space/time neurons" were found. This gives coordinates, not a graph. **[M]** — [arXiv 2310.02207](https://arxiv.org/abs/2310.02207)
- **Knowledge Circuits in Pretrained Transformers** (Yao et al., NeurIPS 2024) apply ACDC-style edge pruning to factual-recall prompts in GPT-2 and TinyLlama. The resulting computation subgraphs have attention heads and MLPs as nodes and residual connections as edges. They identify "mover", "relation", and "mix" heads, and analyze how knowledge editing (ROME, fine-tuning) changes the circuits and how hallucination and in-context learning appear in them. **[M]** — [arXiv 2405.17969](https://arxiv.org/abs/2405.17969)
- **Sparse Feature Coactivation Reveals Causal Semantic Modules** (arXiv 2506.18141; snippet says ACL 2026) uses SAE feature co-activation to find connected components representing concepts and relations such as country→capital. Ablating the components causally changes answers. This is the closest work to "entity-relation structure read from activations". **[S]** — [arXiv 2506.18141](https://arxiv.org/pdf/2506.18141)
- **Domain-Filtered Knowledge Graphs from SAE Features** (arXiv 2604.23829, 2026, under review) builds an internal graph over SAE features, with a co-occurrence view and a transcoder-based "mechanism" view, then adds automated, evidence-backed edge labels. The authors say explicitly that they are *not* extracting an external world-knowledge graph over named entities. **[S]** — [arXiv 2604.23829](https://arxiv.org/html/2604.23829)
- **Automatically Identifying Local and Global Circuits with Linear Computation Graphs** (Ge et al., 2024) uses skip-SAEs/transcoders so that feature-to-feature edges become linear, and derives both prompt-local and global circuits. **[S]** — [arXiv 2405.13868](https://arxiv.org/pdf/2405.13868)

### Inferences
Which approaches produce explicit graphs?

| Approach | Graph? | Nodes | Edges |
|---|---|---|---|
| GPTKB | Yes, an RDF KG | entities, literals | relations |
| Knowledge Circuits | Yes, a DAG | heads, MLPs | residual edges, per prompt or task |
| SAE coactivation / domain-filtered KGs | Yes | SAE features | coactivation or mechanism edges |
| Space/time and Othello probes | No | — | — |

Space/time and Othello probes yield vectors and coordinates, which would be stored as node properties or vector indexes, not edges.

- **Hackathon opportunity:** load a GPTKB slice (TTL to property graph) for entities a small model knows. For each triple, run a cloze prompt on an open model (for example Gemma-2-2B or Gemma 3), compute an attribution graph, and link `(:Triple)-[:EXPLAINED_BY]->(:Circuit)`. This joins the two lines. Caveat: GPTKB reflects GPT-4o-mini's knowledge, not the open model's. A fair version would re-materialize a small KB from the same open model.

### Gaps
- I found no 2025–2026 paper that extracts named-entity triples directly from activations at scale, as opposed to via prompting. This matches the snippet-level search result, but it was not exhaustively verified.
- I did not verify the ACL 2026 venue of 2506.18141.

---

## 3. Automated circuit discovery: methods, outputs, tooling, Mac feasibility

### Takeaway
Circuit discovery outputs a **computational DAG**. It evolved in two stages:
- **2022–2024:** component-level circuits over heads, MLPs, and residual edges, built with ACDC, attribution patching, EAP, EAP-IG, and edge pruning.
- **2025–2026:** feature-level attribution graphs over transcoder/CLT features, built with Anthropic's circuit tracing, the open-source `circuit-tracer`, and Neuronpedia.

MIB (ICML 2025) found attribution-based and mask-optimization methods strongest for circuit localization. Everything below runs on GPT-2-small or Pythia-70M, and plausibly Gemma-2-2B, on a Mac, with caveats.

### Cited Findings
- **Canonical circuits:**
  - IOI circuit in GPT-2 small (Wang et al., ICLR 2023): about 26 heads in classes such as name movers, S-inhibition, and duplicate-token heads. **[M]** — [arXiv 2211.00593](https://arxiv.org/abs/2211.00593)
  - Greater-than circuit in GPT-2 small (Hanna et al., NeurIPS 2023). **[M]** — [arXiv 2305.00586](https://arxiv.org/abs/2305.00586)
  - Induction heads (Olsson et al., 2022). **[M]** — [arXiv 2209.11895](https://arxiv.org/abs/2209.11895)
- **Discovery methods:**
  - **ACDC** (Conmy et al., NeurIPS 2023) iteratively prunes edges whose patching changes the metric by less than a threshold τ. It is accurate but slow, needing many forward passes. **[M]** — [arXiv 2304.14997](https://arxiv.org/abs/2304.14997)
  - **Attribution patching** (Nanda, 2023) is a gradient-based linear approximation of activation patching. AtP* (Kramár et al., 2024) fixes its failure modes. **[M]** — [arXiv 2403.00745](https://arxiv.org/abs/2403.00745)
  - **EAP** (Syed et al., 2023) applies attribution patching to edges. **[M]** — [arXiv 2310.10348](https://arxiv.org/abs/2310.10348)
  - **EAP-IG / "Have Faith in Faithfulness"** (Hanna, Pezzelle, Belinkov, COLM 2024) shows that overlap with gold circuits is a poor metric and faithfulness matters. EAP-IG, which adds integrated gradients, gives more faithful circuits than EAP. **[M]** — [arXiv 2403.17806](https://arxiv.org/abs/2403.17806)
  - **Edge Pruning** (Bhaskar et al., NeurIPS 2024) learns edge masks by gradient descent and scales to CodeLlama-13B. **[M]** — [arXiv 2406.16778](https://arxiv.org/abs/2406.16778)
  - **Sparse Feature Circuits** (Marks et al., ICLR 2025) are circuits over SAE features rather than components. **[M]** — [arXiv 2403.19647](https://arxiv.org/abs/2403.19647)
  - Miller et al. (2024), "Transformer circuit faithfulness metrics are not robust", releases the **auto-circuit** library and shows that faithfulness scores depend heavily on ablation choices. **[M]** — [arXiv 2407.08734](https://arxiv.org/abs/2407.08734)
- **MIB: A Mechanistic Interpretability Benchmark** (Mueller et al., ICML 2025):
  - It has two tracks, circuit localization and causal variable localization, covering four tasks and five models.
  - In the circuit track, attribution and mask-optimization methods performed best.
  - The circuit metric is area under the faithfulness curve across circuit sizes.
  - A follow-up BlackboxNLP 2025 shared task found that ensembling and regularization that filter unstable components helped most.

  **[V/S]** — [ICML poster](https://icml.cc/virtual/2025/poster/43836); [arXiv 2504.13151](https://arxiv.org/abs/2504.13151); [BlackboxNLP 2025 findings, arXiv 2511.18409](https://arxiv.org/html/2511.18409v1). I could not retrieve EAP-IG's specific scores.
- **Anthropic circuit tracing** (March 2025, transformer-circuits.pub: "Circuit Tracing: Revealing Computational Graphs in Language Models" and "On the Biology of a Large Language Model"):
  - It replaces MLPs with a cross-layer transcoder.
  - It builds a per-prompt **attribution graph** whose nodes are active features, token embeddings, error nodes, and output logits, and whose edges are linear direct effects.
  - It prunes the graph, groups features into "supernodes", and validates by intervention.
  - It demonstrates multi-hop reasoning (Dallas→Texas→Austin), planning in poems, and more.

  **[M]** — [Methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html); [Biology](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
- **Open-source `circuit-tracer`** (released May 29, 2025) came out of the Anthropic Fellows program (Hanna & Piotrowski) with Decode Research's Neuronpedia integration. Neuronpedia can generate graphs with no install, initially on Gemma-2-2B with GemmaScope transcoders. Later support reportedly covers Llama-3.2-1B and Qwen3-4B (secondary source) and cross-layer transcoders. EleutherAI has a separate library, "Attribute". **[V]** — [Anthropic announcement](https://anthropic.com/research/open-source-circuit-tracing); [PyPI circuit-tracer](https://pypi.org/project/circuit-tracer/); [Neuronpedia blog](https://www.neuronpedia.org/blog/circuit-tracer); [Neuronpedia graph info](https://neuronpedia.org/graph/info)
- **Gemma Scope 2** (Google DeepMind, December 19, 2025) adds SAEs and transcoders, including skip-transcoders and cross-layer transcoders, on every layer of every Gemma 3 size from 270M to 27B, including chat-tuned versions, with a Neuronpedia demo. No crosscoders were mentioned. **[V/S]** — [DeepMind blog](https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior); [Gemma Scope docs](https://ai.google.dev/gemma/docs/gemma_scope)
- **Automating graph interpretation (2025–2026):**
  - Probe prompting groups features into concept-aligned supernodes using cross-prompt activation signatures. **[S]** — [arXiv 2511.07002](https://arxiv.org/html/2511.07002v2)
  - ADAG uses an LLM to describe supernodes, on Llama 3.1 8B. **[S]** — [arXiv 2604.07615](https://arxiv.org/pdf/2604.07615)
  - "LLMs Can Annotate Attribution Graphs" checks against 15 human-annotated graphs, then annotates 1,000 Wikipedia-prompt graphs. **[S]** — [arXiv 2608.02632](https://arxiv.org/html/2608.02632)

### Inferences
- **Output formats map directly to a property graph.**
  - Component circuits: `(:Head|:MLP {layer, idx})-[:EDGE {score, method}]->(...)`.
  - Attribution graphs: `(:Feature {layer, id, pos})-[:ATTR {weight}]->(:Feature|:Logit)`, plus `(:Error)` and `(:Embedding)` nodes.
  - `circuit-tracer` and Neuronpedia already emit graph JSON, which is the easiest ingestion path. Circuit-Diff emits parquet node/edge tables.
- **Mac feasibility** (inference, not benchmarked):
  - ACDC, EAP, and EAP-IG on GPT-2-small or Pythia-70M/160M are fine on CPU or Apple MPS with TransformerLens or nnsight.
  - Attribution graphs for Gemma-2-2B with a 426k-feature CLT are memory-heavy. A 32GB+ Mac might manage them, but GPU or cloud is safer.
  - Recommended plan: precompute graphs offline (Colab or GPU), or download them from Neuronpedia, then load them into Relate.
  - Gemma 3 270M with Gemma Scope 2 transcoders is a promising small target for a laptop demo. I did not verify that circuit-tracer supports it.
- Faithfulness is method- and ablation-dependent (Miller et al.; Hanna et al.). The graph should store method, ablation type, metric, and threshold as edge/run provenance.

### Gaps
- I could not confirm current circuit-tracer model support from official documentation. The Qwen3-4B claim rests on a single secondary page.
- I have no measured Mac runtimes.
- I could not retrieve per-method MIB leaderboard numbers.

---

## 4. Model diffing: crosscoders, persona features, and diffs as graph changes

### Takeaway
Model diffing has matured from crosscoders (Anthropic, October 2024) to BatchTopK crosscoders with Latent Scaling (NeurIPS 2025), diff-SAEs, SAE-based diffing at OpenAI (persona features, ICLR 2026), persona vectors (Anthropic, 2025), and in 2026 *attribution-graph-level* diffing (transcoder adapters, Circuit-Diff). The last of these is exactly "diffs as graph changes".

### Cited Findings
- **Crosscoders** (Anthropic, October 2024): one sparse dictionary is trained jointly over activations from two models or layers. Each latent has per-model decoder norms, so latents can be classed as shared, model-A-only, or model-B-only. This is the basis for model diffing. **[M]** — [transformer-circuits.pub/2024/crosscoders](https://transformer-circuits.pub/2024/crosscoders/index.html)
- **Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning** (Minder, Dumas, Juang, Chughtai, Nanda; NeurIPS 2025; arXiv 2504.02922, revised to v4 in February 2026):
  - L1 crosscoders misattribute shared concepts as chat-only through two failure modes, "complete shrinkage" and "latent decoupling".
  - **Latent Scaling** diagnoses these spurious latents.
  - **BatchTopK** crosscoders largely fix the problem and find genuinely chat-specific latents such as false information, personal questions, and refusal-related latents, on Gemma-2-2B base versus chat.
  - A LessWrong follow-up reports that diff-SAEs outperform crosscoders and chat-SAEs at recovering behavioral differences.

  **[V/S]** — [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/115169); [arXiv 2504.02922](https://arxiv.org/abs/2504.02922v2); [LessWrong](https://www.lesswrong.com/posts/xmpauEXEerzYcJKNm/)
- **Persona Features Control Emergent Misalignment** (Wang, Mossing et al., OpenAI; arXiv 2506.19823; ICLR 2026):
  - SAE-based diffing on GPT-4o's base model found "misaligned persona" features. A "toxic persona" latent mediates emergent misalignment, discriminates misaligned from aligned models, and can be used for steering.
  - Fine-tuning on a few hundred benign samples restores alignment.
  - A 2026 follow-up (arXiv 2608.11025) does data attribution of emergent misalignment via persona features.

  **[V/S]** — [arXiv 2506.19823](https://arxiv.org/abs/2506.19823v1); [ICLR 2026](https://iclr.cc/virtual/2026/poster/10006528); [OpenAI blog](https://openai.com/index/emergent-misalignment/); [arXiv 2608.11025](https://arxiv.org/pdf/2608.11025) **[S]**
- **Persona Vectors** (Chen et al., Anthropic Fellows, 2025): directions for traits such as evil, sycophancy, and hallucination are extracted automatically from contrastive prompts. They are used to monitor and steer persona shifts during fine-tuning and to flag problematic training data. **[M/S]** — [arXiv 2507.21509](https://arxiv.org/abs/2507.21509)
- **Transcoder Adapters for Reasoning-Model Diffing** (Hu, Ward, Icard, Potts; February 24, 2026):
  - Adapters learn an interpretable approximation of how fine-tuning changes MLP computation, on Qwen2.5-Math-7B versus DeepSeek-R1-Distill-Qwen-7B.
  - They recover 50–90% of the accuracy gains.
  - Only about 8% of adapter features relate to reasoning. Hesitation tokens such as "wait" trace to about 2.4% of features, which are necessary and sufficient for hesitation.
  - Attribution graphs are used to trace the behavior.

  **[V]** — [arXiv 2602.20904](https://arxiv.org/abs/2602.20904)
- **Circuit-Diff (2026):** a node/edge-aligned diff of attribution graphs before and after an edit, with a frozen shared CLT as the common "lens". See section 1. **[V]** — [GitHub](https://github.com/edwardF8/Circuit-Diff)

### Inferences
- **Diff representation in a property graph:**
  - Crosscoder latents become `(:Latent {norm_A, norm_B, class: shared|A_only|B_only, latent_scaling_beta})`.
  - Attribution-graph diffs become edge properties `w_base`, `w_ft`, and `delta`, with node labels `:Appeared` and `:Disappeared`.
  - A frozen shared dictionary (CLT or crosscoder) is the key enabler: without one, nodes from two models cannot be aligned.
- Caution from Minder et al.: naive "model-only" latents are often artifacts. Any diff UI should display Latent-Scaling-style evidence rather than raw decoder-norm ratios.
- Persona vectors and features are directions, so they fit Relate's vector index. Queries like "which features have cosine > 0.5 with the toxic-persona direction, and which circuits use them" combine vector search and graph traversal, which is a natural fit.

### Gaps
- I did not verify whether any public crosscoder or diff-SAE weights exist for Gemma 3 or Gemma Scope 2. Gemma Scope 2 mentions no crosscoders.
- I did not fetch the persona-vectors paper this session. Details come from memory.

---

## 5. Training dynamics: circuit formation over checkpoints (versioned graphs)

### Takeaway
Pythia's 154 public checkpoints per model make "time-travel" over circuits feasible. Circuit *algorithms* (IOI, greater-than, induction) are stable across training and scale, but the *component membership* of circuits drifts, sometimes late in training. A versioned graph would show that drift directly.

### Cited Findings
- **Induction heads** form in a phase change early in training, coinciding with a bump in the loss curve and the emergence of in-context learning (Olsson et al., 2022). **[M]** — [arXiv 2209.11895](https://arxiv.org/abs/2209.11895)
- **Pythia** releases models from 70M to 12B parameters with 154 checkpoints each, trained on identical data order. **[M]** — [arXiv 2304.01373](https://arxiv.org/abs/2304.01373)
- **LLM Circuit Analyses Are Consistent Across Training and Scale** (Tigges, Hanna, Yu, Biderman; NeurIPS 2024):
  - Covers Pythia 70M–2.8B over 300B tokens.
  - Task abilities and their functional components emerge at similar token counts across scales.
  - The IOI algorithm stays consistent even when individual heads change.
  - Circuit membership mostly stabilizes after emergence but can shift late in training.
  - Circuit size grows with model scale.

  **[V/S]** — [arXiv 2407.10827](https://arxiv.org/abs/2407.10827)
- **2026 follow-ups (snippets only):**
  - A Findings of EMNLP 2026 paper reports that Pythia's IOI accuracy falls substantially *below chance* within the first ~3,000 steps before recovering. **[S]** — [ACL Anthology 2026.findings-emnlp.2052](https://aclanthology.org/2026.findings-emnlp.2052.pdf)
  - "When Do Attention Circuits Form?" studies developmental trajectories of capability and attention-sink emergence across three 1B-class architectures. **[S]** — [arXiv 2606.02378](https://arxiv.org/pdf/2606.02378)

### Inferences
- Versioned schema: `(:Checkpoint {step})-[:HAS_CIRCUIT]->(:Circuit {task})-[:CONTAINS {score}]->(:Head)`. Alternatively, put validity intervals on edges, `[:EDGE {from_step, to_step, score}]`.
  - For component circuits, alignment across checkpoints is trivial, because head L.H means the same slot in every checkpoint.
  - For feature-level graphs, alignment needs either a shared dictionary across checkpoints or feature matching (for example by decoder-vector cosine, which suits the vector index).
- An achievable hackathon demo: run EAP-IG for IOI on about 10–20 Pythia-160M checkpoints, load the results as a temporal graph, and animate the emergence of name-mover heads.

### Gaps
- I found no released dataset of circuits per Pythia checkpoint in graph format, and did not check whether the Tigges et al. repo releases one.
- Feature-level (SAE/CLT) circuit tracking across checkpoints with a *shared* dictionary was not found in this search. It is possibly open.

---

## 6. Novelty gaps: what has not been done (as of November 2026, with limited search depth)

### Takeaway
Pieces exist: per-prompt attribution graphs (Neuronpedia), feature catalogs (Gemma Scope 1/2), black-box KGs (GPTKB), graph diffs (Circuit-Diff, transcoder adapters), and checkpoint-level circuit studies (Tigges et al.). What appears not to exist is a **unified, queryable, versioned "brain atlas"**. Such an atlas would link entities and facts, prompts, features, circuits, models, and checkpoints in one database, with cross-prompt aggregation and an agent-accessible query interface (MCP + Cypher + vector).

### Cited Findings
- Existing cross-prompt aggregation is analytic and paper-specific, not a database:
  - Concept-targeted attribution (Gemma-2-2B; about 10,400 graphs, 100 prompts per concept and layer) finds a shared feature core with prompt-specific periphery. **[S]** — [arXiv 2608.27510](https://arxiv.org/html/2608.27510)
  - LLM annotation of 1,000 Wikipedia-prompt graphs. **[S]** — [arXiv 2608.02632](https://arxiv.org/html/2608.02632)
  - "Global" circuits via linear computation graphs. **[S]** — [arXiv 2405.13868](https://arxiv.org/pdf/2405.13868)
- Feature-graph KGs explicitly disclaim world-entity KGs. **[S]** — [arXiv 2604.23829](https://arxiv.org/html/2604.23829)
- Neuronpedia hosts graphs and features for browsing, but per-prompt. **[V]** — [Neuronpedia graph info](https://neuronpedia.org/graph/info)

### Inferences (candidate novel contributions for Relate)
1. **Atlas schema.** Unify node types `Model`, `Checkpoint`, `Layer`, `Head`, `Feature` (with decoder vector and autointerp label), `Prompt`, `Entity`, `Relation`, `Triple`, and `Circuit`. Edges carry provenance: method, ablation, and faithfulness.
2. **Cross-prompt aggregation as a graph query.** `MATCH` attribution edges across N prompts sharing a relation (such as "capital_of") and aggregate weights. This creates a "relation circuit" and tests whether the shared core matches the 2608.27510 finding.
3. **Triple ↔ circuit grounding.** Re-materialize a small GPTKB-style KB from the *same* open model, then attach attribution graphs per triple. No paper found does both.
4. **Graph diff as a first-class operation.** Run base versus chat (Gemma 3 with Gemma Scope 2 chat transcoders), pre versus post edit (Circuit-Diff style), or checkpoint t versus t+1. Diffs are stored as delta edges and queried via Cypher ("features that appeared in chat and feed refusal logits").
5. **Vector + graph hybrid queries.** Answer "nearest features to the persona-vector direction, and the circuits they participate in", combining Relate's vector index with traversal.
6. **Agent-facing (MCP) exploration.** An LLM agent queries another LLM's "brain" (or its own family's). I found no prior MCP-based interpretability atlas, though this was not exhaustively checked.

Risks and critiques to state honestly:
- Attribution graphs explain the *replacement model*, which includes error nodes, so they are not the model itself.
- Faithfulness depends on ablation choices.
- Localization is not the same as an editing target (Hase et al.).
- Crosscoder "unique" latents may be artifacts (Minder et al.).
- GPTKB reflects a different model from any open model used for circuits.

### Gaps
- Search depth was limited (about 14 tool calls). Some 2026 work on "interpretability databases" or "feature knowledge graphs" may have been missed. In particular, I did not search Neuronpedia's API or export features, Transluce tooling, or Goodfire's offerings.
- Several 2026 arXiv items (2608.x, 2609.x, 2604.x) are known only from snippets. Their claims should be checked before the final report cites them as fact.
