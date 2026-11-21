# SAE Feature Dictionaries, Feature Graphs and the Critical Literature (2023–Nov 2026)

Scope: sparse autoencoders (SAEs), transcoders and related "feature dictionary" methods treated as the vocabulary of an LLM; how features relate to each other (graphs); the strongest critiques. Written for a hackathon that loads LLM internals into Relate (embedded Cypher property-graph DB with vector search).

How the sources were checked (2026-11-21). These were fetched or inspected this session: the GDM negative-results post, Gemma Scope 2 (blog and HF page), Llama Scope HF, EleutherAI sparsify README, the Neuronpedia open-source blog, the **Neuronpedia S3 bucket (listed and sampled directly)**, arXiv 2602.14111, 2604.23829, 2605.06494, 2511.06048, and search excerpts of the 2026 Transformer Circuits updates. Items marked **[not re-verified this session]** come from well-known primary sources cited from prior knowledge. Their URLs and arXiv IDs are standard, but specific numbers should be spot-checked before publication.

---

## 1. Core works and openly downloadable SAE dictionaries

### Takeaway
SAE work went from a 1-layer toy model (Oct 2023) to frontier-model dictionaries (Claude 3 Sonnet, 34M features; GPT-4, 16M latents), and then to very large open releases. The biggest by far is Gemma Scope 2 (Dec 2025), which covers SAEs and transcoders for every layer of Gemma 3 from 270M to 27B under CC-BY-4.0. For a hackathon, the practical route is SAELens plus the Neuronpedia public S3 exports. The exports already include labels, label embeddings, top-activating examples and nearest-neighbour feature lists.

### Cited Findings
**Foundational papers**
- *Towards Monosemanticity* (Anthropic, Oct 2023). A dictionary-learning SAE on a 1-layer, 512-neuron transformer produced features far more monosemantic than neurons. It introduced "feature splitting": larger dictionaries split one feature into finer ones. [not re-verified this session] — [transformer-circuits.pub/2023/monosemantic-features](https://transformer-circuits.pub/2023/monosemantic-features)
- *Scaling Monosemanticity* (Anthropic, May 2024). SAEs with ~1M, 4M and 34M features on a middle-layer residual stream of Claude 3 Sonnet. Features were multilingual and multimodal, and included safety-relevant ones (deception, sycophancy, bioweapons). Steering demos included "Golden Gate Claude". The weights are not released. [not re-verified this session] — [transformer-circuits.pub/2024/scaling-monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/)
- Gao et al. (OpenAI, Jun 2024), *Scaling and evaluating sparse autoencoders*. Introduces TopK SAEs (sparsity set directly, no L1 penalty), scaling laws, and a 16M-latent SAE on GPT-4. Only the GPT-2 small SAEs were released. [not re-verified this session] — [arXiv 2406.04093](https://arxiv.org/abs/2406.04093), [openai/sparse_autoencoder](https://github.com/openai/sparse_autoencoder)
- JumpReLU SAEs (Rajamanoharan et al., GDM, Jul 2024). A thresholded activation trained with straight-through estimators to target L0 directly. Gemma Scope 1 uses this architecture. [not re-verified this session] — [arXiv 2407.14435](https://arxiv.org/abs/2407.14435)
- BatchTopK (Bussmann, Leask, Nanda, Dec 2024). Applies TopK across a batch instead of per token, which gives a variable number of active latents per token. [not re-verified this session] — [arXiv 2412.06410](https://arxiv.org/abs/2412.06410)
- Matryoshka SAEs (Bussmann et al., Mar 2025; also Nabeshima, LW Dec 2024). Nested dictionaries in which the first k latents must reconstruct on their own. This produces a coarse-to-fine hierarchy and reduces absorption and splitting. [not re-verified this session] — [arXiv 2503.17547](https://arxiv.org/abs/2503.17547). Gemma Scope 2 adopted Matryoshka training, saying it "resolves certain flaws discovered in Gemma Scope" — [DeepMind blog, 19 Dec 2025](https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/)
- Transcoders and cross-layer transcoders (CLTs) are now the main unit for circuit work. Anthropic's *Circuit Tracing* (Mar 2025) uses a CLT "replacement model" to build attribution graphs. [not re-verified this session] — [transformer-circuits.pub/2025/attribution-graphs/methods.html](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)

**Open artifacts**

| Release | Model(s) | What | Arch | License | Notes |
|---|---|---|---|---|---|
| Gemma Scope (Aug 2024) | Gemma 2 2B, 9B (some 27B) | 400+ SAEs on residual, MLP and attention at every layer; widths 16k to 1M; >30M features | JumpReLU | CC-BY-4.0 | [arXiv 2408.05147](https://arxiv.org/abs/2408.05147) [counts not re-verified] |
| **Gemma Scope 2 (19 Dec 2025)** | Gemma 3 270M, 1B, 4B, 12B, 27B, each in -pt and -it | SAEs plus skip-transcoders and cross-layer transcoders on every layer, with chat-tuned variants | Matryoshka-trained | **CC-BY-4.0** | "Largest ever open-source release of interpretability tools by an AI lab"; ~110 PB of data stored, >1T total parameters trained. Weights are split across 10 HF repos (one per size and variant), tagged for SAELens. Per-site widths and L0 are only in the tech report. — [DeepMind blog](https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/), [HF google/gemma-scope-2](https://huggingface.co/google/gemma-scope-2) |
| Llama Scope (Oct 2024) | Llama-3.1-8B base | 256 SAEs: residual, attention output, MLP and transcoders at every layer; 32K (8x) and 128K (32x) | TopK | Apache-2.0 | Trained on SlimPajama. LXA-32x is marked "not recommended" because of many dead features. In SAELens (yaml v5.4.1) and on Neuronpedia. — [HF fnlp/Llama-Scope](https://huggingface.co/fnlp/Llama-Scope), [arXiv 2410.20526](https://arxiv.org/abs/2410.20526) |
| EleutherAI sparsify SAEs | e.g. Llama 3 8B residual 32x, Pythia-160m 32x | TopK SAEs and transcoders (`--transcode`) | TopK (Gao recipe) | Library is MIT | The README lists only examples, not a full catalogue — [github EleutherAI/sparsify](https://github.com/EleutherAI/sparsify) |
| OpenAI GPT-2 small SAEs | GPT-2 small | Residual TopK SAEs | TopK | MIT (repo) | [openai/sparse_autoencoder](https://github.com/openai/sparse_autoencoder) [not re-verified] |

- **SAELens** is the de facto loader and trainer (`SAE.from_pretrained(release, sae_id)`). Its `pretrained_saes.yaml` maps each release to a Neuronpedia ID. Gemma Scope 2 ships SAELens examples. — [HF Gemma Scope 2](https://huggingface.co/google/gemma-scope-2), [Llama Scope card](https://huggingface.co/fnlp/Llama-Scope)
- The Neuronpedia public bucket now has model folders well beyond the 2025 set. A direct listing on 2026-11-21 shows gemma-2 (2b, 9b, 27b, plus -it), gemma-3 (270m to 27b, plus -it), **gemma-4 (e2b, e4b, 12b, 31b, plus -it)**, gpt-oss-20b, **deepseek-v4-flash**, deepseek-r1-distill-llama-8b, llama3.1-8b(-it), llama3.2-1b, llama3.3-70b-it, olmo-3 7b and 32b, qwen2.5-7b-it, qwen3-1.7b, gpt2-small, pythia-70m-deduped and others. Source sets include `gemmascope-res/mlp/att/transcoder-16k/65k`, `clt-hp`, `res-matryoshka-dc` and `icalens-res`. — [Neuronpedia S3 index](https://neuronpedia-datasets.s3.us-east-1.amazonaws.com/index.html?prefix=v1). I did not check which SAE families back the gemma-4 and deepseek-v4 folders.

### Inferences
- If the demo needs one coherent, complete, permissively licensed dictionary, pick **Gemma Scope (Gemma 2 2B)**. It has the deepest Neuronpedia coverage: labels from several explainer models, UMAP, and nearest-neighbour lists. **Gemma Scope 2 (Gemma 3)** is the right choice for a "newest, with transcoders" story. Both are CC-BY-4.0, so attribution is required.
- Matryoshka or hierarchical dictionaries suit a graph database well, because the nesting (coarse latent to finer latents) is a natural parent-child edge.

### Gaps
- Exact Gemma Scope 2 widths, L0s and total download size were not on the HF landing page. They are in the tech report, which I did not read.
- I did not determine which dictionaries back Neuronpedia's gemma-4 and deepseek-v4-flash folders, or their release dates.

---

## 2. Relationships between features: what a "feature graph" can mean

### Takeaway
At least eight distinct edge semantics appear in the literature. They range from cheap, static ones (decoder cosine, which needs only weights) to expensive, input-dependent causal ones (attribution graphs). No paper offers a unified, queryable multi-relation graph across layers and models. That gap is exactly what a property-graph framing could fill. But each edge type has its own validity problems, which should be carried as edge properties.

### Cited Findings
**Phenomena that shape the graph**
- **Feature splitting**: one feature in a small dictionary becomes a family of finer features in a larger one. [not re-verified] — [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features)
- **Feature absorption** (Chanin et al., Sep 2024): a general feature (e.g. "starts with S") fails to fire on tokens where a more specific feature ("short") absorbs it. This makes the parent feature unreliable as a classifier, and it gets worse with width and sparsity. [not re-verified] — [arXiv 2409.14507](https://arxiv.org/abs/2409.14507)
- **Non-atomicity and non-canonical units** (Leask et al., ICLR 2025): "SAE stitching" shows that larger SAEs contain both novel latents and latents that reconstruct smaller-SAE latents. **Meta-SAEs** decompose SAE decoder directions into sparser "meta-latents", e.g. "Einstein" = scientist + Germany + famous person. Conclusion: no single SAE width yields canonical units. [not re-verified] — [arXiv 2502.04878](https://arxiv.org/abs/2502.04878)
- **Geometry of concepts** (Li, Michaud, Baek, Engels, Sun, Tegmark, Oct 2024). Three scales in SAE point clouds. "Atomic": parallelogram and trapezoid "crystals" such as man:woman::king:queen, clearer once distractor directions are projected out. "Brain": functional "lobes" (math/code etc.) found by clustering on co-occurrence, spatially modular. "Galaxy": a power-law eigenvalue spectrum, steepest in middle layers. [not re-verified] — [arXiv 2410.19750](https://arxiv.org/abs/2410.19750)
- **Universality** (Lan et al., Oct 2024). SAE feature spaces from different LLMs are similar after pairing features by activation correlation, measured with SVCCA and RSA. [not re-verified] — [arXiv 2410.06981](https://arxiv.org/abs/2410.06981). Crosscoders (Anthropic, Oct 2024) learn one shared dictionary across layers or models, giving "shared vs. model-specific" features for model diffing. [not re-verified] — [transformer-circuits.pub/2024/crosscoders](https://transformer-circuits.pub/2024/crosscoders/index.html)

**Papers that explicitly build graphs of SAE features, and what their edges mean**

| Paper (date) | Nodes | Edge meaning | Directed? | Input-dependent? |
|---|---|---|---|---|
| Sparse Feature Circuits, Marks et al. (Mar 2024; ICLR 2025) [not re-verified] — [arXiv 2403.19647](https://arxiv.org/abs/2403.19647) | SAE features (resid, attn, MLP) plus error nodes | Linear-approximation (attribution patching) **indirect effect** of upstream on downstream feature w.r.t. a metric | Yes (DAG over layers) | Yes, task-averaged |
| Circuit Tracing / attribution graphs, Ameisen, Lindsey et al. (Mar 2025) [not re-verified] — [methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html); open-sourced as `circuit-tracer` with Neuronpedia graph UI (May 2025) [not re-verified] | CLT features, embeddings, error nodes, logits | **Direct linear attribution** in a replacement model with frozen attention; pruned; features grouped into human-labelled "supernodes" | Yes | Yes, per prompt |
| Anthropic "Downstream connections predict which features will steer" (May 2026 update; Goel, Kauvar, Turner) | CLT features | Downstream connectivity (ranked with a method called TWERA) separates look-alike features, e.g. two "green" features, by causal role | Yes | Partly |
| Evolution of SAE features across layers, Balcells, Heimersheim et al. (Oct 2024) | SAE features in adjacent layers | **Activation correlation** between features in layer L and L+1. Finds pass-through features, quasi-boolean combinations, specialisation | Yes (layer order) | Statistical over a corpus |
| Mechanistic Permutability, Balagansky, Maksimov, Gavrilov (Oct 2024; ICLR 2025) — [arXiv 2410.07656](https://arxiv.org/pdf/2410.07656) | SAE features per layer (Gemma 2 / Gemma Scope) | **Data-free matching** of features across layers via permutation of folded SAE weights | Layer order | No (weights only) |
| Analyze Feature Flow, Laptev, Balagansky et al. (Feb 2025) — [arXiv 2502.03032](https://arxiv.org/html/2502.03032v3) | SAE features at resid, MLP and attn of each layer | **Decoder/encoder cosine similarity** linking features to predecessors. Gives "flow graphs" where features emerge, carry forward or vanish. Used for multi-feature steering | Yes | No (weights only) |
| Geometry of Concepts (Oct 2024) — [arXiv 2410.19750](https://arxiv.org/abs/2410.19750) | SAE features | **Co-occurrence affinity** (e.g. phi coefficient) used for spectral clustering into "lobes" | No | Corpus-statistical |
| SAE Semantic Explorer, Yan, Liu, Thopalli, Wang (8 Nov 2025) — [arXiv 2511.06048](https://arxiv.org/html/2511.06048) | Ball Mapper "balls" (neighbourhoods of features) | Overlap of neighbourhoods (shared data points), a topological graph. Paths trace concept transitions such as CS to Math | No | No |
| Domain-Filtered Knowledge Graphs from SAE Features, Winnicki, Gnanasekaran, Darve (Stanford; v2 28 Apr 2026) — [arXiv 2604.23829](https://arxiv.org/html/2604.23829) | Gemma Scope res-65k features (L20, L21), filtered to a biology domain; supernodes via an abstraction tree | (a) **Jaccard co-occurrence** at sentence, paragraph and chapter level, sparsified, with **LLM-generated relation labels** grounded in evidence sentences. (b) **Directed transcoder "mechanism" edges** from L20 to L21 features (weight projections, not attribution) | (a) No, (b) Yes | (a) corpus, (b) per sentence |
| WL graph-kernel analysis of SAE features, Fernandez-Boullon et al. (7 May 2026) — [arXiv 2605.06494](https://arxiv.org/abs/2605.06494) | Each feature becomes its own *token co-occurrence graph* | Feature-to-feature similarity via a Weisfeiler-Lehman kernel over those graphs. Recovers motif families (punctuation, script, code) that **decoder-cosine clustering did not**. A token-histogram baseline had higher purity | No | Corpus |
| Neuronpedia per-feature fields (verified in export) | Features | `topkCosSimIndices/Values` (25 nearest decoder-cosine neighbours **within the same SAE**), `neuron_alignment_*`, `correlated_neurons_*`; UMAP coordinates on sources with `hasUmap` | No | No |

- Virtual weights: the connection between an upstream feature's decoder vector and a downstream feature's encoder vector (W_enc,j · W_dec,i, possibly through the MLP or transcoder path) is the input-independent analogue of an attribution edge. Anthropic's CLT and attribution-graph work discusses "global weights" against per-prompt attributions and notes that global weights suffer from interference. [not re-verified] — [Circuit Tracing methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)
- The May 2026 Anthropic note shows that look-alike features with the same top activations and top logits can have different causal downstream roles. So semantic similarity edges do not imply functional similarity. — [Circuits Updates May 2026](https://transformer-circuits.pub/2026/may-update/index.html) (introduction only; TWERA details not read)

### Inferences
- A practical Relate schema: `(:Feature {model, layer, site, sae_id, index, label, label_embedding, frac_nonzero, max_act})`, `(:Token)`, `(:Prompt)`. Edge types, each with provenance and score properties:
  - `SIMILAR_DECODER` (cosine, static)
  - `MATCHES_NEXT_LAYER` (feature-flow cosine, or permutation matching)
  - `CO_OCCURS` (Jaccard or phi over a corpus)
  - `VIRTUAL_WEIGHT` (enc·dec, static, directed)
  - `ATTRIBUTES_TO {prompt_id}` (circuit-tracer graphs, per prompt)
  - `PARENT_OF` (Matryoshka prefix, or meta-SAE)
  - `ABSORBED_BY` (detected absorption)
  - `ACTIVATES_ON` (feature to token or prompt, with value)
  - `PROMOTES_LOGIT` (top positive and negative logits)
  - `UNIVERSAL_WITH` (cross-model correlation, or crosscoder-shared)
- The 2604.23829 paper is the closest prior art to "LLM brain as a knowledge graph". It uses no graph DB (it ships an interactive web browser artifact) and covers only a single domain and two layers. A general, queryable store is a real differentiator.
- 2605.06494 suggests decoder-cosine neighbours, which are cheap and available in Neuronpedia, miss behavioural similarity. Hybrid edges (activation-based plus weight-based) are justified.

### Gaps
- I found no paper that builds a single graph combining weight, co-occurrence and attribution edges across layers *and* models in a graph database. This absence is my finding; I did not prove it exhaustively.
- I did not read the details of TWERA or the June 2026 "turn-averaged SAE features" update beyond search excerpts.

---

## 3. Auto-interpretability: labels, quality, cost, bulk availability

### Takeaway
Feature labels are LLM-written summaries of top-activating examples, optionally with top logits. They are scored by simulation or detection tests. They are cheap and good enough for search and navigation, but they are lossy. Neuronpedia's complete dataset (labels **with 256-d label embeddings**, top activations, logit lists, histograms, neighbour lists) is publicly downloadable from S3 as gzipped JSONL, with no API needed.

### Cited Findings
- OpenAI, Bills et al. (May 2023), *Language models can explain neurons*. GPT-4 explains GPT-2 neurons and is scored by simulating activations. Most explanations scored poorly, and the method was explicitly called a proof of concept. [not re-verified] — [openaipublic neuron-explainer](https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html)
- EleutherAI delphi (Paulo, Mallen, Juang, Belrose, Oct 2024), *Automatically Interpreting Millions of Features*. Open pipeline with cheaper scoring methods (detection, fuzzing, surprisal, embedding), aimed at labelling millions of features with open-weight explainers at low cost. [not re-verified] — [arXiv 2410.13928](https://arxiv.org/abs/2410.13928), [github EleutherAI/delphi](https://github.com/EleutherAI/delphi)
- GDM recommends **frequency-weighted** autointerp scores, because uniform averages hide uninterpretable high-frequency latents. — [GDM negative-results post, 26 Mar 2025](https://www.lesswrong.com/posts/4uXCAJNuPKtKBsi28/negative-results-for-saes-on-downstream-tasks)
- Random-baseline sanity check: autointerp-style interpretability scored **0.87 for random baselines against 0.90 for trained SAEs**, so the score barely separates real from random dictionaries. — [Korznikov et al., arXiv 2602.14111 (v1 15 Feb 2026, v2 2 Nov 2026)](https://arxiv.org/abs/2602.14111)
- **Neuronpedia bulk data (verified by direct listing and sampling on 2026-11-21):**
  - Bucket: `https://neuronpedia-datasets.s3.us-east-1.amazonaws.com/index.html?prefix=v1`, layout `v1/<model>/<layer-source>/`. Public listing via the S3 `list-type=2` API works anonymously. — [Neuronpedia S3](https://neuronpedia-datasets.s3.us-east-1.amazonaws.com/index.html?prefix=v1)
  - Per source: `features/batch-N.jsonl.gz`, `explanations[-<explainer>]/batch-N.jsonl.gz`, `activations/v2/batch-N.jsonl.gz` plus `prompts.json`, `source.jsonl` (includes the full SAELens config, dataset, num_prompts and `hasUmap`), `model.jsonl`, `release.jsonl`, and `config/*.jsonl` for explanation and score type enums.
  - **Feature record** fields: `index`, `maxActApprox`, `frac_nonzero`, activation and logit histograms, `pos_str/pos_values` and `neg_str/neg_values` (top 10 promoted and suppressed tokens), `topkCosSimIndices/Values` (25 neighbours), `neuron_alignment_*`, `correlated_neurons_*`, plus steering-vector fields.
  - **Explanation record** fields: `description` (e.g. "words starting with Z"), **`embedding` (256 floats)**, `typeName` (e.g. `np_acts-logits-general`), `explanationModelName`, `createdAt`.
  - **Activation record** fields: `tokens[]` plus per-token values for a top example.
  - Several explainer generations coexist for gemma-2-2b/20-gemmascope-res-16k: gpt-4o-mini, gemini-flash-2.0, gemini-2.5-flash and gemini-2.5-flash-lite (config: 12 top activations shown, low reasoning effort). Size for this one 16k-feature source: activations/v2 is 16 files of about 2.2 MB, explanations are about 0.34 MB per batch, and the legacy activations are about 16 MB per batch.
  - Whole corpus (as of Mar 2025): "4+ TB", 11 models, 60M+ features, 50M+ explanations, 3B+ activations, importable into a self-hosted (open-source) Neuronpedia. The import was marked WIP. — [Neuronpedia open-source blog, 31 Mar 2025](https://www.neuronpedia.org/blog/neuronpedia-is-now-open-source). The bucket has since grown to ~40 model folders (see §1).
  - The API docs say exports exist for some SAEs, and others can be requested by email (~48 h turnaround). — [docs.neuronpedia.org/api](https://docs.neuronpedia.org/api) (search excerpt; the page did not render on fetch)
- AxBench (Wu et al., Jan 2025): for concept detection and steering, SAEs underperform simple baselines (prompting, finetuning, linear probes / difference-in-means). [not re-verified] — [arXiv 2501.17148](https://arxiv.org/abs/2501.17148)

### Inferences
- For a hackathon, load one or a few `features` plus `explanations` files directly. Use the ready-made 256-d `embedding` for Relate vector search, and create `SIMILAR_DECODER` edges from `topkCosSimIndices`. One 16k-feature layer is only a few MB, so all 26 layers of a Gemma 2 2B 16k residual set is very manageable. The embedding model behind the 256-d vectors was not identified (it is likely an OpenAI text-embedding-3 truncation, but that is unverified). Re-embed the descriptions if consistency with query embeddings matters.
- Treat labels as a search aid, not ground truth. Store `explanationModelName`, `typeName` and any score as properties, and keep several labels per feature.

### Gaps
- License of the Neuronpedia dataset itself: no explicit license was found in the bucket or blog excerpt. The underlying SAEs are CC-BY-4.0 or Apache-2.0, but the explanation text is LLM-generated. Check with Neuronpedia before redistributing.
- No reliable recent per-feature cost figure for auto-interp was found this session.
- The source of the 256-d embedding model is unconfirmed.

---

## 4. Critiques and negative results, and what remains useful

### Takeaway
The critical consensus as of 2025–26 is clear. SAEs are not a canonical, faithful decomposition. They lose task-relevant information, and they lose to linear probes and prompting on downstream tasks. Several metrics barely beat random baselines. What survives is their value as an unsupervised **exploration and hypothesis-generation** tool: dataset and behaviour debugging, auditing, model diffing, and circuit tracing via transcoders. That is precisely the "explore the brain" use case, as long as it is framed honestly.

### Cited Findings
- **GDM, "Negative Results for SAEs on Downstream Tasks and Deprioritising SAE Research"** (26 Mar 2025; Smith, Rajamanoharan, Conmy, McDougall, Lieberum, Kramár, Shah, Nanda). — [LessWrong/AF](https://www.lesswrong.com/posts/4uXCAJNuPKtKBsi28/negative-results-for-saes-on-downstream-tasks)
  - Task: detect harmful intent OOD (HarmBench against Alpaca, plus jailbreaks).
  - Dense linear probes reached AUROC ≈1.0 in-distribution and 0.999 OOD. 1-sparse SAE probes failed to fit even the training set. k≈20 SAE probes fit but were clearly worse OOD. Chat-finetuned SAEs closed about half the gap.
  - Probes on the SAE *reconstruction* lost 0.048 (Gemma Scope) and 0.039 (finetuned) AUROC OOD, meaning SAEs discard relevant information.
  - Conclusions: the field is "over-invested" in SAEs, and they are unlikely to be a "game changer". They remain useful for exploratory debugging; an SAE latent revealed a spurious "question mark" feature separating the datasets. Matryoshka is noted as hopeful.
  - The team pivoted to model diffing, deception model organisms and thinking models. They framed it as deprioritising, not abandoning.
- Kantamneni, Engels, Rajamanoharan, Tegmark, Nanda (Feb 2025), *Are Sparse Autoencoders Useful? A Case Study in Sparse Probing*. Across many datasets and regimes, SAE probes occasionally win on a single dataset but don't beat baseline ensembles. — [arXiv 2502.16681](https://arxiv.org/abs/2502.16681)
- **Random baselines** (Korznikov et al., Feb/Nov 2026). On synthetic data with known features, SAEs recover only **9%** of true features despite 71% explained variance. On real models, random-direction or random-activation baselines match trained SAEs: interpretability 0.87 vs 0.90, sparse probing 0.69 vs 0.72, causal editing 0.73 vs 0.72. Verdict: SAEs "do not reliably decompose models' internal mechanisms". — [arXiv 2602.14111](https://arxiv.org/abs/2602.14111)
- **SAEs on randomly initialised transformers** (Heap et al., Jan 2025). SAEs trained on random-weight transformers give auto-interp scores and sparsity/reconstruction curves similar to trained models. So "interpretable features" may partly reflect data structure rather than learned computation. [not re-verified] — [arXiv 2501.17727](https://arxiv.org/abs/2501.17727)
- **Dark matter / reconstruction error** (Engels et al., Oct 2024). Much of the SAE error is linearly predictable from the input ("dark matter"), and scaling SAEs shrinks it slowly. Splicing SAEs into the forward pass noticeably raises loss. [not re-verified] — [arXiv 2410.14670](https://arxiv.org/abs/2410.14670). Sparse Feature Circuits and attribution graphs must include explicit **error nodes** for this reason. [not re-verified] — [arXiv 2403.19647](https://arxiv.org/abs/2403.19647)
- **Absorption** harms interpretation: a feature labelled "starts with S" silently misses cases. [not re-verified] — [arXiv 2409.14507](https://arxiv.org/abs/2409.14507). **Non-canonical units**: what counts as a feature depends on width. [not re-verified] — [arXiv 2502.04878](https://arxiv.org/abs/2502.04878)
- **Open Problems in Mechanistic Interpretability** (Sharkey et al., Jan 2025, ~30 authors across labs). Lists SAE problems: reconstruction error, dependence on the dataset, failure to capture feature geometry and relationships, unclear "feature" definition, labelling unreliability, and weight-based rather than activation-based alternatives. [not re-verified] — [arXiv 2501.16496](https://arxiv.org/abs/2501.16496)
- Anthropic itself, June 2026: per-token SAE features are hard to use for finding safety-relevant behaviour because transcripts produce huge numbers of them. Turn-averaged features capture high-level traits better but discriminate less well. — [Circuits Updates June 2026](https://transformer-circuits.pub/2026/june-update/index.html) (search excerpt)
- **Still genuinely useful:**
  - Auditing games. In Anthropic's "Auditing Language Models for Hidden Objectives" (Mar 2025), teams with SAE access found a hidden reward-model-sycophancy objective, though semantic search over training data also worked. [not re-verified] — [arXiv 2503.10965](https://arxiv.org/abs/2503.10965)
  - Model diffing with crosscoders, including fixes for crosscoder sparsity artifacts (Minder et al., 2025). [not re-verified] — [arXiv 2504.02922](https://arxiv.org/abs/2504.02922)
  - Unsupervised dataset debugging. — [GDM post](https://www.lesswrong.com/posts/4uXCAJNuPKtKBsi28/negative-results-for-saes-on-downstream-tasks)
  - SHIFT-style removal of spurious features. [not re-verified] — [arXiv 2403.19647](https://arxiv.org/abs/2403.19647)
  - Attribution-graph "biology" case studies (multi-hop reasoning, planning in poems). [not re-verified] — [On the Biology of a LLM](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
  - DeepMind continued to invest in Gemma Scope 2 (Dec 2025) as community infrastructure, so deprioritising fundamental SAE research did not mean dropping SAE tooling. — [DeepMind blog](https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/)
- Lab focus is shifting toward transcoders and CLTs, attribution graphs, and lenses. Example: Anthropic's J++ Jacobian lens (Oct 2026) clusters activations per layer, fits a Jacobian per cluster, and was released with a Neuronpedia demo. — [Circuits Updates Oct 2026](https://transformer-circuits.pub/2026/october-update/) (search excerpt)

### Inferences
- Honest product framing: "an atlas and search engine over a *lossy, model-agnostic-ish* dictionary of the model's representations, for hypothesis generation", not "the true vocabulary of the brain". Show `frac_nonzero`, explained-variance or L0, and the explainer model on every node. Optionally include a random-baseline toggle as a sanity check, inspired by 2602.14111.
- Downstream claims such as "this feature detects X" should be checked against a linear probe. That is cheap and matches GDM's advice.

### Gaps
- I did not find a published rebuttal to 2602.14111 (the Nov 2026 v2 is recent).
- Several 2025 critiques are cited from prior knowledge. Their specific numbers (e.g. Heap et al.) were not re-checked.

---

## 5. Tooling gaps for exploring features as a network

### Takeaway
Current tools are page-per-feature browsers (Neuronpedia), per-prompt circuit viewers (circuit-tracer), or bespoke research visualisations (UMAP, Ball Mapper, one-off KG browsers). None offers a persistent, queryable, multi-relation graph that supports hybrid semantic plus structural queries across layers, SAE widths and models.

### Cited Findings
- SAE Semantic Explorer (Nov 2025) names these gaps:
  - Scale: hundreds of thousands to millions of features make full exploration intractable.
  - UMAP distortions: "compression artifacts, overplotting, misleading neighborhood distortions".
  - Low-quality or polysemantic features clutter views.
  - Dependence on auto-interp quality.
  - Existing SAE visualisation frameworks "lack ways to connect [features] to practitioner-relevant concepts".
  
  — [arXiv 2511.06048](https://arxiv.org/html/2511.06048)
- Neuronpedia's stored neighbour list is only the top 25 decoder-cosine neighbours *within one SAE*. There are no stored cross-layer, cross-width or cross-model links in the export schema (verified by inspecting fields). — [Neuronpedia S3 sample](https://neuronpedia-datasets.s3.us-east-1.amazonaws.com/index.html?prefix=v1)
- The domain KG paper builds co-occurrence and transcoder graphs but without a database. It is limited to one textbook and two layers, and edge labelling relies on unquantified LLM adjudication. — [arXiv 2604.23829](https://arxiv.org/html/2604.23829)
- Decoder-cosine clustering misses activation-motif families that a graph-kernel view finds. A single similarity notion is insufficient. — [arXiv 2605.06494](https://arxiv.org/abs/2605.06494)
- Look-alike features differ causally, so navigation needs downstream-connectivity edges, not just semantics. — [Circuits Updates May 2026](https://transformer-circuits.pub/2026/may-update/index.html)
- Feature-flow and permutation papers produce cross-layer matchings as research code and figures, not as a browsable artifact. — [arXiv 2502.03032](https://arxiv.org/html/2502.03032v3), [arXiv 2410.07656](https://arxiv.org/pdf/2410.07656)

### Inferences
Concrete opportunities for Relate:
- (1) **Hybrid queries**: vector search over label embeddings, then a Cypher traversal. Example: "features semantically near 'deception' in layer 12, then their next-layer flow successors and their top promoted logits".
- (2) **Cross-layer chains** stored as `MATCHES_NEXT_LAYER` paths, so you can ask "where is this concept born and where does it die".
- (3) **Cross-width hierarchy**, from Matryoshka prefixes or SAE stitching (16k to 65k), as `PARENT_OF`.
- (4) **Cross-model links** (Gemma 2 against Gemma 3, base against -it) via activation correlation on shared prompts, or crosscoder-shared features. This supports model diffing, the use case GDM explicitly endorses.
- (5) **Per-prompt attribution subgraphs** imported from circuit-tracer / Neuronpedia graph JSON, linked to the persistent feature nodes.
- (6) **Edge provenance and confidence** as properties, to expose critique-aware uncertainty.

Scale check: Gemma 2 2B with 26 layers × 16k features is ~425k nodes. Adding 25 cosine edges each gives ~10M edges, which fits an embedded database. 65k widths or all sites multiply that roughly 4–12×.

### Gaps
- I did not verify the Neuronpedia attribution-graph JSON schema or the circuit-tracer export format this session.
- No benchmark exists for "feature-graph exploration" usefulness. Evaluation would need to be task-based, e.g. reproducing a known circuit or finding a planted behaviour in an auditing game.
