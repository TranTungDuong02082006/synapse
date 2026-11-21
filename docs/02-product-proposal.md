# Synapse — Product Proposal

**Tagline:** *See what an LLM remembers, forgets, and reasons with — across every turn of a conversation.*
**Tiếng Việt:** *Nhìn thấy LLM nhớ gì, quên gì, và suy luận ra sao, xuyên suốt cuộc hội thoại.*

**Phiên bản:** v0.1 — 22/11/2026 · **Trạng thái:** Draft, chờ kết quả Gate G1–G4
**Cuộc thi:** Relate by Neo4j Hackathon. Hạn nộp **11/12/2026, 6:00 PM PST (9:00 sáng 12/12 giờ Việt Nam)**. Mục tiêu nộp trước **10/12**.
**Tài liệu đi kèm:** [`01-research-proposal.md`](01-research-proposal.md), chứa lõi toán, giả thuyết và thực nghiệm.

---

## 1. Tóm tắt

Synapse biến mỗi câu trả lời của một LLM thành một **bản đồ nhân quả**: câu trả lời ở lượt hiện tại lấy thông tin từ lượt nào, đi qua những "khái niệm nội tại" (feature) nào. Hàng trăm bản đồ như vậy được hợp nhất trong một graph database **Relate**. Một **investigator agent** truy vấn đồ thị đó qua MCP, tự đặt và tự kiểm chứng giả thuyết về cách model suy nghĩ, rồi ghi lại bằng chứng có thống kê vào chính đồ thị.

Sản phẩm có ba cửa vào trên cùng một engine:

| Cửa vào | Dành cho | Trải nghiệm |
|---|---|---|
| **Web app** (Relate WASM) | Giám khảo, người tò mò, giảng dạy | Mở link là dùng, không cần cài đặt |
| **Agent qua MCP** | Nhà nghiên cứu, kỹ sư AI | Hỏi Claude "vì sao model quên tên tôi?", nhận câu trả lời kèm đường đi và bằng chứng |
| **CLI và gói Python** | Người muốn phân tích model, prompt và dữ liệu của chính mình | `synapse generate` → `synapse ingest` → truy vấn |

---

## 2. Vấn đề

**Kỹ sư AI và đội sản phẩm:** chatbot quên thông tin người dùng vừa nói, dùng thông tin đã cũ, bị nhiễu bởi các lượt chen giữa. Cách debug hiện tại là sửa prompt rồi thử lại, hoặc nhìn attention heatmap, vốn hay gây hiểu lầm. Không ai trả lời được câu "model *thực sự* đã dùng phần nào của ngữ cảnh?".

**Nhà nghiên cứu interpretability:** công cụ tốt nhất hiện nay (Neuronpedia, circuit-tracer) chỉ cho xem **một graph cho một prompt ngắn**. Các lab hàng đầu tự nêu việc gộp nhiều graph, tìm cơ chế chung và triage hàng loạt graph là việc còn bỏ ngỏ. Interpretability agent thì mất trí nhớ giữa các phiên và đọc sai số đo.

**Người học và người tò mò:** "bên trong LLM" vẫn là hộp đen. Các minh họa phổ biến chỉ là mạng neuron đồ chơi.

---

## 3. Người dùng mục tiêu và user story

| Persona | User story | Giá trị |
|---|---|---|
| **Kỹ sư AI** (chính) | "Tôi có một hội thoại mà model trả lời sai. Tôi muốn biết nó đã dựa vào lượt nào, và vì sao lượt chứa đáp án lại bị bỏ qua." | Chẩn đoán lỗi trí nhớ dựa trên cơ chế, không phải đoán |
| **Nhà nghiên cứu** | "Tôi muốn biết có lõi feature chung nào cho hành vi *nhớ lại tên người dùng* qua 40 hội thoại, và lõi đó có vai trò nhân quả không." | Truy vấn xuyên graph mà hiện chưa công cụ nào có |
| **Nhà nghiên cứu / agent** | "Tôi muốn agent tự kiểm chứng giả thuyết và để lại sổ bằng chứng mà người khác, hay agent khác, đọc tiếp được." | Graph memory bền vững, kết luận có số đo |
| **Người học** | "Tôi muốn *thấy* model nhớ tên mình như thế nào." | Trực quan, không cần cài đặt |

---

## 4. Ba trụ tính năng

### Trụ 1 — Memory Timeline *(tính năng đặc trưng)*

Chọn một hội thoại để xem câu trả lời ở lượt cuối phụ thuộc vào từng lượt trước đó như thế nào.

- **Turn reliance bar:** thanh $\rho_i$ cho từng lượt (tỷ lệ influence của lượt $i$ lên câu trả lời), đặt cạnh **attention baseline** $\alpha_i$ và **knockout thật** $\Delta_i$. Ba thanh nằm cạnh nhau là lập luận trực quan nhất của sản phẩm: *attention nói một đằng, nhân quả nói một nẻo.*
- **Memory flow matrix:** ma trận $F_{i\to j}$ (lượt × lượt), cho thấy lượt sau "đọc lại" lượt nào.
- **Memory path:** đường đi mạnh nhất từ token chứa fact (ví dụ "Linh") qua các feature tới token trả lời, hiển thị trên lưới vị trí token × lớp.
- **Chẩn đoán:** badge *Recalled / Forgotten / Overwritten / Interfered*, tính từ $\rho$, $\iota$ và tính đúng sai của đáp án.
- **Error share $\eta$:** luôn hiển thị. Graph không đáng tin bị đánh dấu.

*Tiêu chí chấp nhận:* với một hội thoại D1, người dùng chỉ ra được lượt chứa fact và feature trung gian quan trọng nhất trong ≤ 3 cú nhấp.

### Trụ 2 — Cross-prompt Atlas *(Graph Matters)*

- **Tìm khái niệm** bằng ngôn ngữ tự nhiên, ví dụ "tên người", "thành phố", "sửa lại thông tin". Tìm kiếm hybrid gồm vector và fulltext trên nhãn feature.
- **Trang Feature:** feature xuất hiện trong bao nhiêu hội thoại ($\mathrm{rec}$), đặc thù cho họ tác vụ nào ($\mathrm{spec}$), feature thượng nguồn và hạ nguồn tiêu biểu (cạnh gộp $W$), các ví dụ instance, và các giả thuyết hoặc bằng chứng liên quan.
- **Lõi cơ chế:** với mỗi họ tác vụ (Recall, Update, Interference, Two-hop), hiển thị tập feature lõi $\mathcal{C}_{0.7}$ dưới dạng một graph nhỏ đọc được.
- **So sánh:** đặt hai hội thoại cạnh nhau, một trả lời đúng và một trả lời sai, highlight các feature và đường đi khác biệt.

*Tiêu chí chấp nhận:* trả lời được "feature nào nằm trên memory path ở ≥ 70% hội thoại Recall?" bằng một thao tác UI hoặc một truy vấn Cypher có sẵn.

### Trụ 3 — Evidence Agent *(Agent + bằng chứng)*

- Agent (Claude qua MCP) nhận câu hỏi tự nhiên và lặp vòng: **tìm → truy vấn → giả thuyết → can thiệp → bằng chứng**.
- Agent chỉ được ghi `Hypothesis` và `Concept`. Các node `Intervention` và cạnh `SUPPORTS`/`REFUTES`/`INCONCLUSIVE` **chỉ do code tất định ghi**, kèm $\Delta$, z-score so với null distribution và p-value.
- **Evidence Board** trên web hiển thị mọi giả thuyết, trạng thái và bằng chứng. Bấm vào một bằng chứng để xem truy vấn Cypher và tham số can thiệp đã dùng.
- **Replay:** mỗi phiên agent được lưu thành chuỗi `(:Session)-[:STEP {seq}]->(:Step)`. Web phát lại được, nên giám khảo không cần API key vẫn thấy agent làm việc.
- **Tri thức tích lũy:** câu "giả thuyết nào chỉ dựa trên một thí nghiệm?" hay "feature nào bị bác bỏ ở họ Update nhưng được ủng hộ ở họ Recall?" là một dòng Cypher.

*Tiêu chí chấp nhận:* agent tự hoàn thành ít nhất một vòng giả thuyết → can thiệp → bằng chứng trên D1, với kết luận khớp kết quả knockout.

---

## 5. Kiến trúc

```
                        ┌──────────────────────── OFFLINE (Kaggle T4) ───────────────────────┐
                        │  generator hội thoại (D1–D5)                                        │
                        │      │                                                              │
                        │      ▼                                                              │
                        │  Gemma-3 (it) + Gemma Scope 2 transcoders                           │
                        │      ├─ circuit-tracer ──────────► graphs/*.json                     │
                        │      ├─ turn knockout, attention ► metrics/*.parquet                 │
                        │      └─ autointerp ──────────────► labels/*.jsonl                    │
                        └──────────────────────────────┬───────────────────────────────────────┘
                                                       │  (artefact commit / GitHub Release)
                                                       ▼
┌──────────────────────────────── LOCAL (Mac / máy giám khảo) ──────────────────────────────────┐
│                                                                                                │
│  synapse ingest (Python, relate-db) ──► Relate store  atlas.rl                                 │
│        • UNWIND theo lô, everysecond          • Feature / Prompt / Turn / Node / ATTR          │
│        • tính ρ, F, ι, rec, spec, W (Cypher)  • vector index + fulltext index                  │
│        • embed nhãn (MiniLM-384)              • Hypothesis / Intervention / Session            │
│                                                       │                                        │
│               ┌───────────────────────────────────────┼─────────────────────────┐              │
│               ▼                                       ▼                         ▼              │
│   relate serve --bolt --http --mcp         synapse-mcp (Python)        synapse export-web      │
│   (get_schema, read_cypher, write_cypher)  • search_features            (snapshot rút gọn)      │
│               ▲                            • trace / turn_reliance              │              │
│               │                            • propose_hypothesis                 ▼              │
│               │                            • test_hypothesis ──► Intervention  Web app (WASM)  │
│               │                                      runtime (PyTorch MPS,     • Relate WASM   │
│               │                                      model + vector feature)    • transformers.js│
│               └──────────── Claude Code / Claude Desktop (agent) ────┘           • React       │
└────────────────────────────────────────────────────────────────────────────────────────────────┘
```

**Nguyên tắc thiết kế:**

1. **Giám khảo không cần GPU.** Mọi graph và kết quả knockout được sinh offline và đóng gói sẵn. Can thiệp live là tùy chọn. Khi không có runtime, `test_hypothesis` đọc kết quả đã cache.
2. **Relate là trung tâm.** Mọi phép tính dạng graph (gộp, reliance, flow, lõi, truy vết đường đi) được viết bằng Cypher trong Relate, không làm trong pandas rồi chỉ dùng Relate để lưu.
3. **Dùng Relate gốc.** Không fork engine. Mở rộng qua các cơ chế chính thức: extension `relate run` cho importer, MCP server cho agent, gói WASM cho web.
4. **Tách người ghi.** LLM viết giả thuyết; code ghi bằng chứng.

**Chú ý về cơ chế extension của Relate:** theo `docs/api/extensions`, extension là *importer* (đi qua một nguồn dữ liệu và ghi vào graph qua MCP stdio, host sở hữu store). Vì vậy:
- `synapse ingest` sẽ được đóng gói **cả** dạng CLI Python lẫn dạng extension `relate run synapse-ingest`. Đây là điểm cộng "dùng sâu Relate".
- Các tool cho agent nằm ở một **MCP server riêng** (`synapse-mcp`), kết nối tới `relate serve` qua Bolt. Agent dùng song song MCP của Relate (Cypher thô) và `synapse-mcp` (tool cấp cao).

---

## 6. Mô hình dữ liệu trong Relate

```cypher
// ── Lớp A: Từ điển toàn cục ─────────────────────────────────────────────
(:Model {mid, name, transcoder_set, n_layers, d_model})
(:Feature {fid, mid, layer, idx, label, label_src, emb: vector(384),
           rec, mean_infl, n_graphs})
(:Feature)-[:PROMOTES {rank, logit}]->(:Token {text})
(:Concept {name, author:'human'|'agent', note})-[:GROUPS]->(:Feature)

// ── Lớp B: Hội thoại và graph cục bộ ───────────────────────────────────
(:Conversation {cid, family:'recall'|'update'|'interference'|'twohop'|'unknown',
                k_distractors, fact_type, answer, expected, correct:boolean,
                eta, replacement_score, completeness, gen_params})
(:Conversation)-[:HAS_TURN]->(:Turn {cid, i, role, text, pos_start, pos_end,
                                      is_fact, is_distractor,
                                      rho, alpha, delta_knockout})
(:Turn)-[:FLOWS_TO {f}]->(:Turn)                    // ma trận F_{i→j}
(:Turn)-[:HAS_NODE]->(:Node)
(:Node:FeatNode|ErrNode|EmbNode|LogitNode
       {nid, cid, layer, pos, act, infl, prob, token})
(:FeatNode)-[:INSTANCE_OF]->(:Feature)
(:Node)-[:ATTR {w, absw, cross_turn:boolean, pos_gap}]->(:Node)

// ── Lớp C: Gộp xuyên prompt (Cypher tính) ──────────────────────────────
(:Feature)-[:AGG_FLOW {family, w_sum, support}]->(:Feature)
(:Family {name})-[:CORE {rec, spec}]->(:Feature)

// ── Lớp D: Sổ bằng chứng ───────────────────────────────────────────────
(:Hypothesis {hid, text, predicted_sign, status:'open'|'supported'|'refuted'|'inconclusive',
              author, created_at, seq})
(:Hypothesis)-[:ABOUT]->(:Feature)
(:Hypothesis)-[:ABOUT]->(:Concept)
(:Hypothesis)-[:SCOPED_TO]->(:Conversation)
(:Intervention {iid, kind:'ablate'|'steer'|'swap'|'knockout', params,
                delta, z, k_null, p_value, n_prompts, runtime:'live'|'cache', seed})
(:Intervention)-[:TARGETS]->(:Feature)
(:Intervention)-[:TARGETS]->(:Turn)
(:Intervention)-[:SUPPORTS|REFUTES|INCONCLUSIVE {delta, z, p_value}]->(:Hypothesis)

// ── Lớp E: Phiên agent (replay) ────────────────────────────────────────
(:Session {sid, question, agent_model, started_at})-[:STEP {seq}]->
      (:Step {tool, input, output_summary, cypher})
(:Step)-[:PRODUCED]->(:Hypothesis)
(:Step)-[:PRODUCED]->(:Intervention)
```

**Index:**
- `CREATE VECTOR INDEX feature_emb FOR (f:Feature) ON f.emb`
- Fulltext trên `Feature.label`, `Turn.text`, `Hypothesis.text`
- Index trên `Node.nid`, `Feature.fid`, `Conversation.cid`

**Ước lượng kích thước** (110 graph, sau pruning):
- Khoảng 1–3k node và 30–80k cạnh mỗi graph, tức khoảng 0,2M node và 5M cạnh cho bản native, khoảng 2–3 GB RAM logical. Vừa M5 16 GB.
- Bản web chỉ giữ top-8 cạnh vào mỗi node: khoảng 1M cạnh, snapshot mục tiêu ≤ 150 MB. Kiểm ở Gate G4.

### Truy vấn tiêu biểu (dùng trong demo và README)

```cypher
// Q1 — Hồ sơ phụ thuộc theo lượt của một hội thoại
MATCH (c:Conversation {cid:$cid})-[:HAS_TURN]->(t:Turn)
RETURN t.i, t.role, t.is_fact, t.rho, t.alpha, t.delta_knockout
ORDER BY t.i;

// Q2 — Memory path: từ token fact tới logit trả lời (xác nhận cú pháp QPP ở G4)
MATCH (c:Conversation {cid:$cid})-[:HAS_TURN]->(:Turn {is_fact:true})-[:HAS_NODE]->(src:EmbNode)
MATCH p = (src)-[r:ATTR WHERE r.absw > $th]->{1,6}(o:LogitNode {cid:$cid})
WITH p, reduce(s = 0.0, x IN relationships(p) | s + log(x.absw)) AS score
RETURN p ORDER BY score DESC LIMIT 3;

// Q3 — Lõi cơ chế của họ Recall
MATCH (c:Conversation {family:'recall'})-[:HAS_TURN]->(:Turn)-[:HAS_NODE]->(n:FeatNode)
      -[:INSTANCE_OF]->(f:Feature)
WITH f, count(DISTINCT c) AS n_conv
MATCH (all:Conversation {family:'recall'})
WITH f, n_conv, count(all) AS total
WHERE toFloat(n_conv)/total >= 0.7
RETURN f.layer, f.label, n_conv, total ORDER BY n_conv DESC;

// Q4 — Hybrid: tìm khái niệm rồi đi tiếp vào graph
MATCH (f:Feature) SEARCH f IN (VECTOR INDEX feature_emb FOR $qvec LIMIT 50) SCORE AS vs
MATCH (f) SEARCH f IN (FULLTEXT INDEX feature_label FOR $qtext LIMIT 50) SCORE AS ts
MATCH (f)<-[:INSTANCE_OF]-(:FeatNode)<-[:HAS_NODE]-(:Turn)<-[:HAS_TURN]-(c:Conversation)
RETURN f.label, vs, ts, count(DISTINCT c) AS used_in ORDER BY vs + ts DESC LIMIT 10;
// (cú pháp SEARCH theo docs/guides/vector-similarity.md; xác nhận ở G4)

// Q5 — Sổ bằng chứng: giả thuyết chỉ dựa trên một thí nghiệm
MATCH (h:Hypothesis)<-[e:SUPPORTS|REFUTES]-(i:Intervention)
WITH h, count(i) AS n WHERE n = 1
RETURN h.text, h.status;

// Q6 — Lượt chen giữa "cướp" trí nhớ (họ Interference, trả lời sai)
MATCH (c:Conversation {family:'interference', correct:false})-[:HAS_TURN]->(t:Turn {is_distractor:true})
WHERE t.rho > 0.3
RETURN c.cid, t.i, t.text, t.rho ORDER BY t.rho DESC;
```

---

## 7. Đặc tả `synapse-mcp` (tool cho agent)

| Tool | Input | Hành vi | Ghi vào graph |
|---|---|---|---|
| `search_features` | `query, k` | Tìm hybrid (embed câu hỏi, vector cộng fulltext, RRF) | Không |
| `get_feature` | `fid` | Nhãn, rec, spec, top AGG_FLOW, instance mẫu, giả thuyết liên quan | Không |
| `turn_reliance` | `cid` | Trả về $\rho, \alpha, \Delta$, ma trận $F$, chẩn đoán | Không |
| `trace_memory_path` | `cid, from_turn, k` | Top-k memory path kèm nhãn feature | Không |
| `find_core` | `family, tau` | Lõi cơ chế $\mathcal{C}_\tau$ | Không |
| `compare` | `cid_a, cid_b` | Khác biệt feature và đường đi | Không |
| `propose_hypothesis` | `text, fids[], cids[], predicted_sign` | Tạo `Hypothesis` (status `open`) | **Có** (agent-authored) |
| `test_hypothesis` | `hid, kind, strength?, k_null=20` | Chạy can thiệp trên runtime (hoặc cache) cho mỗi hội thoại, cộng null distribution; áp quy tắc §3.7 Research Proposal | **Có** (code-authored): `Intervention` và cạnh kết luận, cập nhật `status` |
| `knockout_turn` | `cid, turn_i` | Turn knockout trên model thật | **Có**: `Intervention {kind:'knockout'}` |

Agent dùng thêm `read_cypher` của Relate MCP cho truy vấn tự do. `write_cypher` của Relate **không** được cấp cho agent trong cấu hình demo. Relate chạy `--safe`, hoặc agent chỉ được cấp server read-only.

**Skill cho agent** (`skills/synapse/SKILL.md`): mô tả schema, quy trình 5 bước, các truy vấn mẫu, và quy tắc "không kết luận nhân quả nếu chưa có cạnh bằng chứng". Có thể cài cùng `relate skill install`.

---

## 8. Giao diện web

Có bốn màn hình. Một thanh tìm kiếm khái niệm luôn hiển thị ở trên cùng.

```
┌ Synapse ─────────────────────── [ tìm khái niệm: "tên người dùng"     🔍 ] ─┐
│ Timeline │ Atlas │ Evidence │ Replay                                         │
├──────────────────────────────────────────────────────────────────────────────┤
│ Hội thoại #recall-017   Đáp án: "Linh" ✓   η = 0.31   [Recalled]             │
│                                                                              │
│  Lượt   ρ (attribution)   α (attention)   Δ (knockout)                       │
│  U1 ★  ██████████ 0.58    ███ 0.12        █████████ 2.9   ← fact             │
│  A1    ██ 0.08            ███████ 0.41    █ 0.3                              │
│  U2    █ 0.05             ████ 0.22       ▏0.1           ← distractor        │
│  U3    ████ 0.21          ██ 0.18         ███ 0.9        ← câu hỏi            │
│                                                                              │
│  Memory path:  "Linh"(U1,pos 7) → F12:3021 "tên riêng của người nói" →       │
│                F18:877 "truy hồi danh tính người dùng" → logit "Linh"        │
│  [lưới vị trí × lớp]   [ma trận flow]   [so sánh với hội thoại sai]          │
└──────────────────────────────────────────────────────────────────────────────┘
```

- **Timeline:** như hình trên. Lưới graph vẽ bằng canvas/WebGL, trục x là token (tô màu theo lượt), trục y là lớp.
- **Atlas:** kết quả tìm kiếm, trang Feature, graph lõi cơ chế theo họ (Sigma.js).
- **Evidence:** bảng giả thuyết, lọc theo trạng thái; mỗi bằng chứng hiện Δ, z, p, truy vấn Cypher.
- **Replay:** phát lại từng bước của phiên agent, highlight node vừa được truy vấn hoặc ghi.

Mọi truy vấn chạy trong **Relate WASM** ngay trên trình duyệt. Embedding câu tìm kiếm dùng **transformers.js** (cùng model MiniLM với lúc ingest), nên toàn bộ web app chạy offline sau lần tải đầu.

---

## 9. Tech stack

| Thành phần | Công nghệ |
|---|---|
| Sinh graph | Kaggle T4; Python; `circuit-tracer`; Gemma-3-it + Gemma Scope 2 (fallback Gemma-2-2B + `gemmascope-transcoder-16k`) |
| Knockout và can thiệp | PyTorch hook trên HF `transformers` (hoặc `nnsight`); Kaggle cho batch; Mac MPS cho live (nếu G3 đạt) |
| Autointerp | Top activation trên corpus nhỏ; LLM sinh nhãn; ghi `label_src` |
| Embedding | `sentence-transformers/all-MiniLM-L6-v2` (384 chiều), Python khi ingest, transformers.js khi query trên web |
| Database | **Relate**: `relate-db` (Python), `relate serve` (Bolt/HTTP/MCP), `@relate/relate-wasm` |
| Agent tools | `synapse-mcp`: Python MCP SDK, driver `neo4j` qua Bolt tới `relate serve` |
| Agent host | Claude Code / Claude Desktop (MCP); skill `SKILL.md` |
| Web | Vite, React, TypeScript; Web Worker cho Relate WASM; canvas/WebGL cho lưới graph; Sigma.js cho atlas |
| Đóng gói | `uv` cho Python; `make demo`; artefact atlas trên GitHub Releases (tránh giới hạn 100 MB/file của git) |
| Deploy web | GitHub Pages (hoặc Vercel static) |
| License | Apache-2.0 (đồng bộ với Relate) |

---

## 10. Trải nghiệm của giám khảo

| Mức | Thời gian | Cách làm |
|---|---|---|
| **0 — Xem** | 30 giây | Mở link web app. Có dữ liệu sẵn và một phiên agent replay |
| **1 — Chạy local** | ≤ 5 phút | `curl …relatedb.ai/install.sh \| bash` → `git clone` → `make demo` (tải atlas, chạy `relate serve`, mở web local) |
| **2 — Agent** | ≤ 10 phút | Thêm cấu hình MCP (in sẵn bởi `make mcp-config`) vào Claude Code; hỏi theo 3 câu mẫu |
| **3 — Tự phân tích** | Có GPU | Notebook Kaggle công khai: thay hội thoại của mình → `synapse ingest` |

README có GIF ở đầu trang, ba lệnh cài đặt, ba câu hỏi mẫu cho agent, và phần "How it works" kèm sơ đồ.

---

## 11. Ánh xạ tiêu chí chấm

| Tiêu chí | Synapse đáp ứng thế nào |
|---|---|
| **Creativity** | Lần đầu đưa attribution graph lên quy mô hội thoại theo chiều thời gian; "connectome" của trí nhớ LLM; agent tự làm khoa học trên chính bộ não model |
| **Usefulness** | Chẩn đoán lỗi trí nhớ ngữ cảnh, một vấn đề có thật của mọi chatbot; công cụ gộp graph mà các lab nêu là còn thiếu; dữ liệu và pipeline dùng lại được |
| **Completeness** | Web chạy ngay; `make demo` chạy end-to-end không cần GPU; notebook tái lập; kết quả H1–H3 có số liệu |
| **Clarity** | Bốn màn hình, một câu chuyện; video 2 phút; tài liệu research và product; caveat rõ ràng |
| **Connected context** | Graph: truy vết đa bước, gộp xuyên graph, lõi cơ chế, tất cả bằng Cypher. Retrieval: hybrid vector + fulltext làm điểm vào traversal. Agent: MCP, graph memory bằng chứng, replay. Dùng cả Relate native, WASM, MCP, Bolt và extension |

---

## 12. Kế hoạch triển khai

| Ngày | Sản phẩm | Nghiên cứu | Mốc hoàn thành |
|---|---|---|---|
| **22–24/11** | Khởi tạo repo (topic `relate`, `relate-neo4j-hackathon`, license); khung Python | G1 (Kaggle), G4 (Relate) | Chốt model; một graph mẫu truy vấn được trong Relate native và WASM |
| **25–27/11** | `synapse ingest` + schema + chỉ số Cypher ($\rho$, $F$, rec, $W$) | G2, G3; generator D1–D5 | Ingest pilot 5 hội thoại; Q1–Q3 chạy đúng |
| **28/11–2/12** | `synapse-mcp` (tool đọc trước, `test_hypothesis` sau); skill agent | Sinh toàn bộ khoảng 110 graph và knockout; autointerp | Atlas đầy đủ; agent hoàn thành một vòng bằng chứng |
| **3–6/12** | Web app: Timeline, Atlas, Evidence, Replay; export snapshot web | Phân tích H1–H3; can thiệp lõi; pilot H4 | Web chạy offline với atlas thật |
| **7–8/12** | `make demo`, README, GIF, deploy GitHub Pages; thử cài trên máy sạch | `docs/findings.md` | Người lạ cài được trong ≤ 5 phút |
| **9/12** | Quay và dựng video 2 phút; ảnh chụp màn hình | Kiểm lại số liệu trong video | Video công khai, không cần đăng nhập |
| **10/12** | **Nộp Devpost**; kiểm topic repo, link, khai báo AI | — | Đã nộp, còn 1 ngày dự phòng |
| 11/12 | Dự phòng | — | — |

**Thứ tự cắt giảm khi trễ** (cắt từ trên xuống): pilot H4 → màn hình Replay (thay bằng video) → can thiệp live trên Mac (dùng cache) → họ D3, D5 → bản web chỉ còn Timeline + Atlas.

**Không bao giờ cắt:** Memory Timeline, ingest vào Relate, ít nhất một vòng bằng chứng do agent tạo, `make demo` chạy được.

---

## 13. Ngoài phạm vi

- Không fork hay sửa engine Relate. Nếu phát hiện thiếu sót, file issue hoặc gửi PR nhỏ lên upstream và ghi lại trong bài nộp.
- Không làm steering như một tính năng điều khiển model.
- Không làm atlas SAE tổng quát, model diffing, phân tích qua checkpoint. Các hướng này để ở mục "Future work".
- Không hỗ trợ model đóng (API). Chỉ phân tích được model mở có transcoder.
- Không cần GPU ở phía người dùng cuối.

---

## 14. Rủi ro sản phẩm

| Rủi ro | Xác suất | Ảnh hưởng | Giảm thiểu |
|---|---|---|---|
| circuit-tracer không chạy được Gemma-3-it trên T4 | Trung bình | Cao | Fallback Gemma-2-2B (đã có người chạy được trên GPU 15 GB); quyết định ở G1 trong 48 giờ đầu |
| Tín hiệu memory flow bị error node che | Trung bình | Cao | G2; rút ngắn hội thoại; chuyển trục sang atlas xuyên prompt (D4) |
| Snapshot quá lớn cho WASM | Trung bình | Trung bình | Top-k cạnh; giảm số graph trên web; bản native vẫn đầy đủ |
| Cú pháp QPP hoặc `SEARCH` khác kỳ vọng | Thấp | Thấp | Dạng `[:ATTR*1..k]` kèm `all()`; kiểm ở G4 |
| Không có nhãn sẵn cho transcoder | Cao | Trung bình | Autointerp tự sinh cho khoảng 10–20k feature thực sự xuất hiện; ngân sách API nhỏ |
| Kaggle hết quota hoặc phiên bị ngắt | Thấp | Trung bình | Checkpoint theo lô, lưu sau mỗi graph; 30 giờ/tuần là đủ nếu ≤ 5 phút/graph |
| Phạm vi phình | Cao | Cao | Thứ tự cắt giảm ở §12; mỗi ngày đối chiếu với mốc hoàn thành |

---

## 15. Yêu cầu nộp bài và checklist

Theo Official Rules, mục 3 và 4:

- [ ] Repo GitHub **public**, gắn topic `relate` (bắt buộc) và `relate-neo4j-hackathon`; giữ public tới sau 17/12
- [ ] License Apache-2.0
- [ ] Tiêu đề và mô tả: sản phẩm làm gì, tại sao hữu ích
- [ ] Hướng dẫn cài đặt chạy được (đã thử trên máy sạch)
- [ ] Video ≤ 2 phút, tự quay và dựng, xem được không cần đăng nhập; nhạc và hình có quyền dùng
- [ ] Link web app chạy được, kèm ảnh chụp màn hình
- [ ] Khai báo: năng lực Relate đã dùng (Cypher, QPP, vector + fulltext hybrid, WASM, MCP, Bolt, extension); tool bên thứ ba (circuit-tracer, Gemma, Gemma Scope, transformers.js…); **AI tool đã dùng** (Claude Code cho phát triển, LLM cho autointerp)
- [ ] Khai báo mã và thư viện tái sử dụng; xác nhận dự án bắt đầu từ ngày 11/11 trở đi
- [ ] Attribution: Gemma Scope (CC-BY-4.0), circuit-tracer (MIT), Neuronpedia nếu dùng dữ liệu
- [ ] Không dùng logo Neo4j hay Relate theo cách gợi ý được tài trợ

---

## 16. Quyết định còn mở

| # | Quyết định | Khi nào chốt | Phụ thuộc |
|---|---|---|---|
| 1 | Model chính: Gemma-3-4B-it, 1B-it, hay Gemma-2-2B | 24/11 | G1 |
| 2 | Can thiệp live trên Mac hay chỉ dùng cache | 27/11 | G3 |
| 3 | Độ dài hội thoại và ngưỡng pruning | 27/11 | G2 |
| 4 | Nguồn nhãn: Neuronpedia hay tự sinh | 25/11 | Kiểm tra bucket S3 |
| 5 | Ngôn ngữ hội thoại demo: tiếng Anh (chuẩn) có thêm vài ca tiếng Việt (điểm nhấn đa ngôn ngữ)? | 27/11 | Chất lượng model |
| 6 | Tên sản phẩm "Synapse" có bị trùng với dự án nổi tiếng khác không? | 24/11 | Tìm kiếm nhanh |
