# Synapse — Research Proposal

**Tiêu đề:** *Synapse: Đọc trí nhớ hội thoại của LLM bằng attribution graph ở quy mô hội thoại, lưu trong một graph memory truy vấn được*

**Phiên bản:** v0.1 — 22/11/2026 · **Trạng thái:** Draft để chốt trước khi chạy Gate experiments
**Bối cảnh:** Relate by Neo4j Hackathon (hạn nộp 11/12/2026, 6:00 PM PST)
**Tài liệu đi kèm:** [`02-product-proposal.md`](02-product-proposal.md) · Báo cáo nền: [`../reports/Relate khai phá não LLM.md`](../reports/Relate%20khai%20phá%20não%20LLM.md)

---

## 0. Tóm tắt

Mỗi khi một LLM trả lời ở lượt thứ N của cuộc hội thoại, nó phải *truy hồi* thông tin từ các lượt trước thông qua KV cache. Hiện chưa có công cụ nào cho thấy **thông tin nào, từ lượt nào, đi qua những feature nào, đã quyết định câu trả lời**. Attention heatmap thì phổ biến nhưng nổi tiếng là gây hiểu lầm (attention sink, BOS token). Attribution graph (Anthropic, 2025) cho ra phân rã tuyến tính chính xác của từng câu trả lời, nhưng đến nay chỉ được dùng cho prompt ngắn và xem *từng graph một*.

Synapse kết hợp ba thứ chưa ai ghép lại:

1. **Phân rã theo thời gian của attribution graph.** Mọi cạnh nối hai vị trí token khác nhau đều đi qua attention, tức là một lần truy hồi từ KV cache. Từ đó định nghĩa các đại lượng *turn reliance*, *memory flow* và *memory path* cho hội thoại nhiều lượt, rồi kiểm chứng chúng bằng thí nghiệm nhân quả (attention knockout).
2. **Gộp xuyên prompt trong một graph database (Relate).** Hàng trăm graph cục bộ được hợp nhất qua các node `Feature` toàn cục. Nhờ đó trả lời được các câu hỏi về *cơ chế chung* ("lõi feature nào luôn xuất hiện khi model nhớ lại tên người dùng?") bằng truy vấn Cypher đa bước.
3. **Investigator agent có graph memory bằng chứng.** Agent đặt giả thuyết, gọi can thiệp trên model thật, rồi code tất định ghi các cạnh `SUPPORTS`/`REFUTES` kèm thống kê (Δ, z-score so với null distribution) vào cùng đồ thị. Cách này nhắm thẳng vào hai lỗi đã được ghi nhận của interpretability agent: trí nhớ dạng văn bản phẳng, và đọc sai số đo.

Đóng góp khoa học trung tâm là một giả thuyết kiểm chứng được: **turn reliance tính từ attribution graph dự đoán tầm quan trọng nhân quả của từng lượt hội thoại tốt hơn attention weight**. Nếu đúng, đây là một thước đo mới, có cơ sở toán học, cho câu hỏi "LLM thực sự đang dùng phần nào của ngữ cảnh?".

---

## 1. Động cơ

### 1.1 Bài toán thực tế

Các lỗi khó chịu nhất của LLM trong sản phẩm đều là lỗi *trí nhớ ngữ cảnh*:

- quên thông tin người dùng đã nói vài lượt trước;
- dùng thông tin cũ thay vì bản đã cập nhật ("tôi đổi ý, tôi chuyển sang Đà Nẵng rồi");
- bị nhiễu bởi các lượt chen giữa ("lost in the middle");
- bịa ra chi tiết như thể đã được nói.

Hiện nay người ta debug những lỗi này bằng thử và sai trên prompt, hoặc bằng attention heatmap. Không có cách nào nhìn vào *cơ chế*.

### 1.2 Khoảng trống nghiên cứu

- **Attribution graph đang bị giới hạn ở prompt ngắn và cục bộ.** Neuronpedia giới hạn 64 token. Các case study nổi tiếng (Dallas→Austin, vần thơ, phép cộng) đều chỉ dài một câu [B1, B2].
- **Chưa có công cụ gộp graph.** Báo cáo chung giữa Anthropic, Decode, EleutherAI, Goodfire và GDM (08/2025) nêu rõ việc gộp graph từ nhiều prompt, hệ thống hóa supernode, tìm suppressive edge và triage hàng loạt graph là việc tương lai. Goodfire nói cần nghiên cứu graph trên nhiều input để có cái nhìn toàn cục [B3]. Neuronpedia lưu mỗi graph là một JSON blob riêng biệt.
- **Interpretability agent có trí nhớ yếu.** Investigator agent của Anthropic dùng memory file dạng văn bản. Bài báo ghi nhận các lỗi: tóm tắt kém, tự tin quá mức vì ghi chú sai, có lần chạy lặp hàng trăm lượt vì quên các tìm kiếm trước. Một agent đơn lẻ thắng 13% số lần, gộp 10 báo cáo thì đạt 42% [B4]. SAEScientist-Bench (09/2026) cho thấy agent "often misread experimental measurements" [B5].

Trong phạm vi khảo sát của bọn mình (11/2026), chưa có công trình nào: (a) phân tích attribution graph ở quy mô hội thoại nhiều lượt theo chiều thời gian, (b) lưu và gộp graph trong một graph database truy vấn được, hoặc (c) cho interpretability agent một graph memory với các cạnh bằng chứng do code ghi.

---

## 2. Câu hỏi nghiên cứu

| ID | Câu hỏi |
|---|---|
| **RQ1 — Trí nhớ theo thời gian** | Có thể đo được *từ lượt nào, qua feature nào* mà một LLM lấy thông tin để trả lời ở lượt hiện tại không? Thước đo dựa trên attribution có trung thực về mặt nhân quả hơn attention weight không? |
| **RQ2 — Cơ chế chung** | Với cùng một loại tác vụ trí nhớ (nhớ tên, nhớ con số, cập nhật thông tin), có tồn tại một **lõi feature chung** xuyên nhiều hội thoại, có vai trò nhân quả, không? |
| **RQ3 — Chẩn đoán lỗi** | Khi model *quên* hoặc dùng thông tin *cũ*, attribution graph có cho thấy dấu hiệu nhất quán (reliance thấp vào lượt chứa fact, feature nhiễu từ các lượt chen giữa) không? |
| **RQ4 — Agent có graph memory** | Một investigator agent dùng graph memory bằng chứng có ít kết luận thiếu căn cứ hơn và ít thí nghiệm lặp hơn so với agent dùng ghi chú phẳng, khi cùng ngân sách, không? |

RQ1 là trục chính. RQ2 và RQ3 làm nên giá trị của atlas. RQ4 là thí nghiệm quy mô nhỏ, đóng vai trò bằng chứng cho phần agent.

---

## 3. Nền tảng lý thuyết

### 3.1 Transcoder

Ở mỗi lớp $\ell$, MLP biến residual stream (sau LayerNorm) $x_\ell \in \mathbb{R}^{d}$ thành $y_\ell = \mathrm{MLP}_\ell(x_\ell)$. Transcoder thay MLP bằng một lớp ẩn rộng và thưa:

$$
a_\ell = \mathrm{JumpReLU}\left(W^{enc}_\ell x_\ell + b^{enc}_\ell\right) \in \mathbb{R}^{m},\qquad
\hat y_\ell = W^{dec}_\ell a_\ell + b^{dec}_\ell
$$

$$
\mathcal{L} = \lVert y_\ell - \hat y_\ell \rVert_2^2 + \lambda \lVert a_\ell \rVert_0 \quad (m \gg d,\ \text{ví dụ } m = 16\text{k})
$$

Mỗi chiều $a_{\ell,i}$ là một **feature**. Hàng $w^{enc}_{i}$ cho biết feature *đọc* hướng nào, cột $w^{dec}_{i}$ cho biết nó *ghi* hướng nào. Transcoder khác SAE ở chỗ nó học ánh xạ *đầu vào → đầu ra* của MLP, nên thay thẳng vào model được. Skip-transcoder thêm một số hạng tuyến tính $W^{skip} x_\ell$. Cross-layer transcoder (CLT) cho feature ở lớp $\ell$ ghi tới mọi lớp $\ell' \ge \ell$ qua $W^{dec}_{\ell\to\ell'}$.

### 3.2 Local replacement model

Cố định một prompt (ở đây là cả một hội thoại) có $n$ token. Ta:

1. thay mọi MLP bằng transcoder;
2. đóng băng attention pattern $A^{h}_{\ell}\in\mathbb{R}^{n\times n}$ và mẫu số LayerNorm ở giá trị trên prompt này;
3. thêm error term $\varepsilon_{\ell,p} = y_{\ell,p} - \hat y_{\ell,p}$ như một hằng số.

Mô hình thu được khớp chính xác đầu ra của model gốc trên prompt này, và **tuyến tính** theo activation của các feature, error và embedding.

### 3.3 Attribution edge

Gọi $J_{s\to t}$ là Jacobian của residual stream đã tuyến tính hóa, đi từ điểm ghi của nguồn $s$ tới điểm đọc của đích $t$. Trọng số cạnh trực tiếp:

$$
A_{s\to t} = a_s \cdot \left(w^{dec}_s\right)^{\!\top} J_{s\to t}\, w^{enc}_t
$$

**Tính đầy đủ:** với mỗi feature đích $t$,

$$
h_t = \sum_{s\,\in\,\text{features}} A_{s\to t} + \sum_{e\,\in\,\text{errors}} A_{e\to t} + \sum_{k\,\in\,\text{embeddings}} A_{k\to t}
$$

trong đó $h_t$ là preactivation của $t$. Graph vì vậy là phân rã *chính xác* của replacement model, không phải ước lượng.

### 3.4 Phân rã theo thời gian: cạnh xuyên vị trí là truy hồi KV cache

Đây là quan sát nền tảng của Synapse. Trong residual stream đã tuyến tính hóa, thông tin chỉ có hai cách di chuyển:

$$
J = \underbrace{I}_{\text{cùng vị trí (residual)}} \;+\; \sum_{\ell,h} \underbrace{A^{h}_{\ell}[p,q]\; W^{h}_{OV,\ell}}_{\text{từ vị trí } q \text{ sang } p \,>\, q}\;+\;\dots
$$

Số hạng duy nhất đưa thông tin từ vị trí $q$ sang vị trí $p > q$ là attention, và $W_{OV} x_q$ chính là *value* lưu trong KV cache tại $q$. Vì vậy:

> **Mệnh đề.** Mọi cạnh $A_{s\to t}$ với $\mathrm{pos}(s) < \mathrm{pos}(t)$ là đóng góp của thông tin tại $\mathrm{pos}(s)$ được *truy hồi qua attention* để hình thành $t$. Tổng các cạnh như vậy, theo đường đi, là một phân rã tuyến tính của "trí nhớ ngữ cảnh" mà câu trả lời đã dùng.

Cho hội thoại gồm các lượt $T_1,\dots,T_K$ (mỗi $T_i$ là tập vị trí token) và token đích ở lượt cuối, bọn mình định nghĩa các đại lượng sau.

**Ma trận influence** (theo [B1]). Gọi $\hat A$ là ma trận kề đã chuẩn hóa theo $|A|$ trên từng hàng đích:

$$
B = \hat A + \hat A^2 + \hat A^3 + \dots = (I - \hat A)^{-1} - I
$$

$$
I(v) = \sum_{o\,\in\,\text{logits}} p(o)\, B[v, o]
$$

**Turn reliance** (thước đo chính của RQ1):

$$
R_i = \sum_{v:\ \mathrm{pos}(v)\in T_i} I(v), \qquad \rho_i = \frac{R_i}{\sum_k R_k}
$$

$\rho = (\rho_1,\dots,\rho_K)$ là *hồ sơ phụ thuộc* của câu trả lời vào từng lượt. Có thể lọc riêng theo loại node, chẳng hạn chỉ tính feature, hoặc chỉ tính embedding của span chứa fact.

**Memory flow** giữa hai lượt:

$$
F_{i\to j} = \sum_{\substack{(s,t)\in E\\ \mathrm{pos}(s)\in T_i,\ \mathrm{pos}(t)\in T_j}} |A_{s\to t}| \cdot I(t)
$$

$F$ là ma trận $K\times K$ tam giác trên, mô tả *thông tin chảy giữa các lượt*: lượt 4 có "đọc lại" lượt 1 không, hay chỉ đọc bản tóm tắt nằm ở lượt 3?

**Memory path:** đường đi mạnh nhất từ span fact $S \subset T_i$ tới logit đích $o$:

$$
\pi^* = \arg\max_{\pi:\,S\leadsto o}\ \prod_{(u,v)\in\pi} |\hat A_{u\to v}|
= \arg\min_{\pi}\ \sum_{(u,v)\in\pi} -\log|\hat A_{u\to v}|
$$

**Interference score** (cho RQ3). Gọi $D$ là tập các lượt nhiễu (distractor):

$$
\iota = \frac{\sum_{i\in D} R_i}{R_{\text{fact}} + \sum_{i\in D} R_i}
$$

Giả thuyết: $\iota$ cao đi kèm câu trả lời sai.

**Error share.** Không giấu "dark matter":

$$
\eta = \frac{\sum_{e\in\text{errors}} |A_{e\to\cdot}|\ \text{(có trọng số influence)}}{\sum_{\text{mọi nguồn}} |A_{\cdot\to\cdot}|}
$$

Mọi kết luận đều kèm $\eta$ của graph tương ứng. Graph có $\eta$ vượt ngưỡng bị đánh dấu là không đáng tin.

**Giới hạn lý thuyết cần nói rõ:** attention bị đóng băng, nên các đại lượng trên đo **thông tin được truy hồi đã được dùng như thế nào** (mạch OV). Chúng *không* giải thích **vì sao** model chú ý vào vị trí đó (mạch QK). QK-tracing (Anthropic, 07/2025) chỉ trả lời một phần [B6].

### 3.5 Kiểm chứng nhân quả: attention knockout theo lượt

Để RQ1 không chỉ là định nghĩa, cần một *ground truth nhân quả* độc lập với attribution. Bọn mình dùng **turn knockout** trên model gốc, không dùng replacement model: tại mọi lớp, chặn attention từ các vị trí sau $T_i$ tới các vị trí trong $T_i$ bằng mask $-\infty$, rồi đo

$$
\Delta_i = \mathrm{logit}_o(\text{gốc}) - \mathrm{logit}_o(\text{knockout } T_i)
$$

Có thể dùng logit difference giữa đáp án đúng và đáp án nhiễu để ổn định hơn.

Phép so sánh chính của RQ1, trên mỗi hội thoại:

$$
r_{\text{attr}} = \mathrm{Spearman}(\rho, \Delta) \quad \text{vs.} \quad r_{\text{attn}} = \mathrm{Spearman}(\alpha, \Delta)
$$

trong đó $\alpha_i$ là baseline attention: tổng attention weight từ vị trí trả lời tới $T_i$, trung bình qua head và lớp. Thêm một baseline thứ hai là attention rollout. Kiểm định $r_{\text{attr}} > r_{\text{attn}}$ bằng Wilcoxon signed-rank qua các hội thoại.

### 3.6 Gộp xuyên prompt

Mỗi feature toàn cục được xác định bởi $F = (\text{model}, \text{transcoder set}, \ell, i)$. Instance của nó trong graph $g$ là $F^{(g)}_p$ tại vị trí $p$. Với một họ graph $\mathcal{G}$:

$$
W(F_1\!\to\! F_2) = \sum_{g\in\mathcal{G}}\ \sum_{p,p'} A^{(g)}_{F_1@p\,\to\,F_2@p'}, \qquad
\mathrm{supp}(F_1\!\to\!F_2) = \big|\{g : \exists\ \text{cạnh}\}\big|
$$

$$
\mathrm{rec}(F) = \frac{|\{g : F \in g\}|}{|\mathcal{G}|},\qquad
\mathrm{spec}(F,\mathcal{G}) = \frac{\overline{I}_{\mathcal{G}}(F)}{\overline{I}_{\text{atlas}}(F)}
$$

**Lõi cơ chế** của họ $\mathcal{G}$ là $\mathcal{C}_\tau = \{F : \mathrm{rec}(F) \ge \tau\ \wedge\ \mathrm{spec}(F) > 1\}$, ví dụ $\tau = 0.7$.

**Lý do toán học.** Trọng số ảo $w^{dec}_{s}{}^{\top} w^{enc}_{t}$ giữa hai feature rất nhiễu do interference [B1]. Attribution gộp theo dữ liệu xấp xỉ kỳ vọng có trọng số theo activation thật:

$$
\frac{1}{|\mathcal{G}|} W(F_1\!\to\!F_2) \approx \mathbb{E}_{x\sim\mathcal{G}}\left[a_{F_1}(x)\,\left(w^{dec}_{F_1}\right)^{\!\top} J_x\, w^{enc}_{F_2}\right]
$$

Tức là phân phối dữ liệu lọc bớt nhiễu interference. Cách tiếp cận này họ hàng với TWERA trong bản cập nhật Circuits tháng 05/2026 của Anthropic [B7]. **Việc cần làm trước khi viết bản cuối:** đọc kỹ TWERA để định vị chính xác điểm giống và khác.

### 3.7 Can thiệp và bằng chứng thống kê

Một **giả thuyết** là bộ $H = (S, P, o, \sigma)$: tập feature $S$ làm trung gian cho hành vi "dự đoán $o$" trên tập prompt $P$, với dấu tác động dự đoán $\sigma \in \{+,-\}$.

**Ablation trên model gốc.** Tại vị trí $p$ và lớp $\ell$ của mỗi $s \in S$, trừ đóng góp của feature khỏi đầu ra MLP:

$$
y'_{\ell,p} = y_{\ell,p} - a_{s}\, w^{dec}_{s}
$$

Các phép can thiệp khác: steer ($+\beta\, w^{dec}_s$) và swap (thay $S$ bằng $S'$, ví dụ "Texas" thành "California").

**Null distribution.** Lặp lại với $k$ tập feature ngẫu nhiên $\tilde S$ cùng lớp, cùng kích thước, cùng phân vị activation:

$$
z = \frac{\Delta(S) - \operatorname{mean}_{\tilde S}\Delta(\tilde S)}{\operatorname{std}_{\tilde S}\Delta(\tilde S)}
$$

Trên toàn tập $P$ dùng sign test (hoặc Wilcoxon). **Quy tắc ghi cạnh**, do code tất định thực hiện chứ LLM không làm:

- `SUPPORTS` nếu $\operatorname{median}_P z > 3$, dấu đúng $\sigma$ và sign test $p < 0.05$;
- `REFUTES` nếu dấu ngược, hoặc $z < 1$ trên đa số $P$;
- `INCONCLUSIVE` cho các trường hợp còn lại.

Mỗi cạnh lưu $\{\Delta, z, k, |P|, p\text{-value}, \text{model}, \text{seed}\}$.

**Hệ quả kỹ thuật:** ablation chỉ cần model gốc cộng hai vector $(w^{enc}_s, w^{dec}_s)$ cho mỗi feature trong $S$, không cần nạp cả transcoder. Vì vậy can thiệp có khả năng chạy được trên laptop (Gate G3).

### 3.8 Retrieval

Feature có nhãn ngôn ngữ tự nhiên (autointerp) và embedding $e_F \in \mathbb{R}^{384}$. Tìm kiếm hybrid gồm vector top-$k$ và fulltext, gộp bằng Reciprocal Rank Fusion:

$$
\mathrm{RRF}(F) = \sum_{r\in\{\text{vec},\text{ft}\}} \frac{1}{60 + \mathrm{rank}_r(F)}
$$

Kết quả retrieval là *điểm vào* cho traversal, không phải câu trả lời.

---

## 4. Giả thuyết kiểm chứng

| ID | Giả thuyết | Bác bỏ khi |
|---|---|---|
| **H1** | Turn reliance $\rho$ tương quan với tầm quan trọng nhân quả $\Delta$ (turn knockout) mạnh hơn baseline attention $\alpha$: $r_{\text{attr}} > r_{\text{attn}}$ | Wilcoxon không có ý nghĩa, hoặc $r_{\text{attr}} \le r_{\text{attn}}$ |
| **H2** | Với mỗi họ tác vụ trí nhớ tồn tại lõi $\mathcal{C}_{0.7}$ gồm ≤ 20 feature, và ablation lõi giảm logit đích nhiều hơn tập ngẫu nhiên cùng kích thước ($z > 3$) | Không có feature nào đạt $\mathrm{rec} \ge 0.7$, hoặc ablation lõi không khác null |
| **H3** | Trên các hội thoại model trả lời *sai*, interference score $\iota$ cao hơn có ý nghĩa so với hội thoại trả lời *đúng* | Mann–Whitney không có ý nghĩa |
| **H4** | Agent dùng graph memory có tỷ lệ kết luận thiếu căn cứ và số thí nghiệm lặp thấp hơn agent dùng ghi chú phẳng, cùng ngân sách tool call | Không khác biệt trên bộ tác vụ thử |

Kết quả âm tính cũng được công bố. Ví dụ, nếu H1 sai, đó là phát hiện đáng giá về giới hạn của attribution ở quy mô hội thoại.

---

## 5. Thiết kế thực nghiệm

### 5.1 Model và transcoder

Chọn bằng Gate G1 (mục 6) theo thứ tự ưu tiên:

| Ưu tiên | Model | Transcoder | Lý do |
|---|---|---|---|
| 1 | **Gemma-3-4B-it** | Gemma Scope 2 (bản IT) [B8] | Model chat thật, đủ mạnh cho hội thoại và suy luận nhiều bước; transcoder được huấn luyện trên bản IT |
| 2 | **Gemma-3-1B-it** | Gemma Scope 2 (bản IT) | Nhẹ, chắc chắn vừa T4, có thể chạy cả trên Mac; yếu hơn ở suy luận |
| 3 (fallback) | **Gemma-2-2B** (base) | `gemmascope-transcoder-16k` | Đã chứng minh chạy với circuit-tracer trên GPU 15 GB, có nhãn và ví dụ tham chiếu; hội thoại được định dạng dạng văn bản đối thoại |

Phần cứng gồm Kaggle T4 16 GB (khoảng 30 giờ GPU/tuần) để sinh graph, và MacBook M5 16 GB để can thiệp live và chạy sản phẩm.

### 5.2 Bộ dữ liệu

Mọi prompt đều tổng hợp, sinh bằng template có seed cố định, không dùng dữ liệu cá nhân thật.

| Bộ | Mô tả | Biến thể điều khiển | Số lượng |
|---|---|---|---|
| **D1 — Recall** | Lượt 1 người dùng khai một fact (tên, thành phố, con số, thú cưng, nghề); có $k$ lượt chen giữa; lượt cuối hỏi lại | $k \in \{0,1,2,4\}$; loại fact; vị trí fact trong lượt | 40 |
| **D2 — Update** | Fact được khai ở lượt 1 rồi **sửa lại** ở lượt $j$ ("à không, tôi chuyển sang Huế rồi"); lượt cuối hỏi | $j$; khoảng cách; có hoặc không có xác nhận | 20 |
| **D3 — Interference** | Như D1, nhưng lượt chen giữa chứa fact *cùng loại* về người khác ("bạn tôi tên Minh") | Số và vị trí distractor | 20 |
| **D4 — Two-hop (đối chứng)** | Suy luận hai bước một lượt, ví dụ thủ đô của bang chứa Dallas | Thực thể | 20 |
| **D5 — Unknown** | Hỏi về fact *chưa từng được khai* (đo hallucination) | Loại fact | 10 |

Tổng cộng khoảng 110 graph. Độ dài hội thoại ≤ 256 token. D4 là cầu nối với văn liệu, dùng để đối chiếu với kết quả đã công bố về Dallas→Austin [B2] và kết quả 97/100 của [B9].

**Nhãn ground truth:** D1–D3 biết chính xác span của fact và đáp án đúng. D2 biết rõ đáp án "mới" và đáp án "cũ", nên đo được logit diff giữa hai đáp án, một tín hiệu rất sạch cho cơ chế *cập nhật niềm tin*.

### 5.3 Quy trình sinh dữ liệu

1. Sinh hội thoại từ template, áp chat template của model, ghi lại span token của mỗi lượt và của fact.
2. Chạy model gốc, lưu đáp án và logit, phân loại đúng/sai.
3. Chạy `circuit-tracer` trên token đáp án với `max_feature_nodes` và ngưỡng pruning cố định cho toàn bộ dataset, xuất JSON và lưu thêm $\eta$, replacement score, completeness.
4. Chạy turn knockout cho mọi lượt, lưu $\Delta_i$; lưu attention baseline $\alpha_i$ và rollout.
5. Autointerp cho các feature xuất hiện trong ít nhất một graph: lấy top activation trên một corpus nhỏ, rồi cho LLM viết nhãn (ghi `label_src`). Nếu Neuronpedia đã có nhãn cho bộ transcoder thì dùng nhãn đó.
6. Ingest vào Relate (schema ở Product Proposal §6), tính $\rho$, $F$, $\iota$, $\mathrm{rec}$, $\mathrm{spec}$, $W$.

### 5.4 Phân tích

| RQ | Phân tích | Đầu ra |
|---|---|---|
| RQ1 | $r_{\text{attr}}$ và $r_{\text{attn}}$ trên mỗi hội thoại; Wilcoxon; phân tầng theo $k$ và loại fact | Biểu đồ và bảng; ví dụ định tính về memory path |
| RQ2 | Lõi $\mathcal{C}_{0.7}$ cho từng họ; ablation lõi so với null; so sánh lõi giữa D1, D2, D3 (lõi "nhớ" có dùng chung không?) | Danh sách feature lõi có nhãn; cạnh `SUPPORTS`/`REFUTES` |
| RQ3 | $\iota$ trên nhóm đúng và nhóm sai (Mann–Whitney); với D2, so reliance giữa lượt fact cũ và lượt fact mới | Chẩn đoán lỗi kèm đường đi |
| RQ4 | 10 tác vụ điều tra × 2 điều kiện (graph memory và markdown notes), cùng model agent, cùng tool, cùng ngân sách. Đo % kết luận có cạnh bằng chứng hợp lệ, số thí nghiệm trùng lặp, số kết luận mâu thuẫn | Bảng so sánh nhỏ, nói rõ đây là pilot |

### 5.5 Kiểm soát độ tin cậy

- Ngưỡng pruning và số feature node cố định cho toàn bộ dataset, ghi trong metadata của mỗi graph.
- Báo cáo $\eta$ cho mọi kết quả; phân tích lại khi chỉ giữ graph có $\eta$ dưới trung vị.
- Null distribution dùng feature ngẫu nhiên *khớp lớp và activation*, không chọn ngẫu nhiên thuần.
- Seed cố định cho sinh dữ liệu và chọn tập null; toàn bộ notebook Kaggle công khai.
- Tách hội thoại thăm dò (pilot, dùng để chọn ngưỡng) khỏi hội thoại dùng để báo cáo.

---

## 6. Gate experiments (đi/không đi)

Bốn thí nghiệm này phải chạy **trước** khi khóa thiết kế chi tiết. Mỗi gate có tiêu chí rõ và phương án dự phòng.

| Gate | Câu hỏi | Tiêu chí đạt | Nếu không đạt |
|---|---|---|---|
| **G1 — Compute** | circuit-tracer có chạy trên Kaggle T4 với model ưu tiên 1 hoặc 2 không? Mất bao lâu cho hội thoại 200 token? Có NaN ở fp16 không? Loại transcoder của Gemma Scope 2 có tương thích không? | ≤ 5 phút/graph, không NaN, bộ nhớ ≤ 15 GB | Lùi xuống ưu tiên 2, rồi fallback 3. Nếu fp16 lỗi thì thử fp32 kèm offload transcoder sang CPU (Kaggle có khoảng 30 GB RAM) |
| **G2 — Tín hiệu** | Trên 5 hội thoại pilot D1, $\rho$ có tách được lượt fact khỏi lượt chen giữa không? $\eta$ có chấp nhận được không? | Lượt fact có $\rho$ lớn nhất trong ≥ 4/5 hội thoại; $\eta$ trung vị < 0.5 | Rút ngắn hội thoại, tăng `max_feature_nodes`. Nếu vẫn hỏng thì chuyển trục chính sang RQ2 (atlas xuyên prompt) với D4, giữ memory timeline ở mức định tính |
| **G3 — Can thiệp trên Mac** | Ablation chỉ dùng vector feature trên MPS có tái lập được Δlogit tính trên Kaggle không? | Sai lệch < 10% trên 5 ca | Toàn bộ can thiệp chạy trên Kaggle và được cache; sản phẩm đọc cache |
| **G4 — Relate** | Vị từ trong QPP, kích thước thuộc tính `vector`, thời gian load snapshot khoảng 100 MB trong WASM, tốc độ ingest | QPP có `WHERE` chạy được; snapshot web load < 10 giây | Dùng `[:ATTR*1..k]` kèm `all(...)`; cắt top-k cạnh mạnh hơn cho bản web |

---

## 7. Đóng góp dự kiến

1. **Phương pháp:** phân rã theo thời gian của attribution graph cho hội thoại nhiều lượt (turn reliance, memory flow, memory path, interference), kèm kiểm chứng nhân quả bằng turn knockout.
2. **Phát hiện thực nghiệm:** câu trả lời cho H1–H3 trên Gemma 3. Model nhớ, quên và cập nhật thông tin qua những cơ chế nào, và attention weight sai lệch tới đâu so với thực tế nhân quả.
3. **Hạ tầng:** schema và pipeline chuẩn hóa attribution graph (định dạng circuit-tracer/Neuronpedia) vào một property graph truy vấn được bằng Cypher, cùng phép gộp xuyên prompt.
4. **Agent:** giao thức giả thuyết → can thiệp → bằng chứng thống kê do code ghi, cùng pilot so sánh graph memory với ghi chú phẳng.
5. **Dữ liệu mở:** khoảng 110 graph, kết quả knockout và nhãn feature, phát hành kèm notebook tái lập.

---

## 8. Giới hạn và mối đe dọa với tính hợp lệ

Phần này nêu thẳng các giới hạn. Mỗi giới hạn đều có cách đo hoặc cách giảm thiểu đi kèm.

- **Replacement model ≠ model thật.** Graph giải thích replacement model với attention đóng băng. Phần không giải thích được nằm ở error node. Cách xử lý: luôn báo cáo $\eta$, và mọi khẳng định nhân quả đều được kiểm trên **model gốc** (knockout, ablation).
- **Không giải thích QK.** Synapse đo *thông tin được truy hồi đã được dùng như thế nào*, chưa đo *vì sao model truy hồi vị trí đó*.
- **Nhãn feature mất thông tin.** Nhãn chỉ dùng cho tìm kiếm và trình bày. Kết luận dựa trên cạnh và can thiệp, không dựa trên nhãn.
- **Transcoder chung lớp (PLT) có error cao hơn CLT.** Đánh đổi chấp nhận được vì CLT quá lớn so với T4.
- **Steering không phải mục tiêu.** Can thiệp được dùng như *phép thử nhân quả*, không phải công cụ điều khiển model (steering thua prompting trên AxBench [B10]).
- **Quy mô nhỏ.** Khoảng 110 graph trên một model là đủ để chứng minh phương pháp và phát hiện tín hiệu, chưa đủ để tổng quát hóa mọi LLM. Kết quả được trình bày đúng với quy mô đó.
- **Gộp ≠ global circuit.** $W(F_1 \to F_2)$ là tổng các execution trace có trọng số dữ liệu, không phải trọng số toàn cục của model.

---

## 9. Đạo đức, giấy phép, công bố

- Dữ liệu hoàn toàn tổng hợp, không có dữ liệu cá nhân.
- Gemma theo Gemma Terms of Use; Gemma Scope theo CC-BY-4.0 (ghi attribution); circuit-tracer theo MIT; Relate theo Apache-2.0; code Neuronpedia theo Apache-2.0. Giấy phép của *dữ liệu* nhãn Neuronpedia phải kiểm tra trước khi phát hành lại.
- Khai báo đầy đủ việc dùng AI coding tool và LLM sinh nhãn, đúng yêu cầu mục 3 của rule cuộc thi.

---

## 10. Lịch nghiên cứu (khớp với Product Proposal §12)

| Ngày | Công việc nghiên cứu |
|---|---|
| 22–24/11 | G1, G4; chốt model; viết generator dữ liệu D1–D5 |
| 25–27/11 | G2, G3 trên pilot; chốt ngưỡng; đọc kỹ TWERA |
| 28/11–2/12 | Sinh toàn bộ graph và knockout trên Kaggle; autointerp; ingest |
| 3–6/12 | Phân tích H1–H3; can thiệp lõi; pilot H4 |
| 7–9/12 | Viết `docs/findings.md`, hình minh họa, bảng số liệu |
| 10/12 | Đóng băng kết quả cho bài nộp |

---

## 11. Tài liệu tham khảo

Trạng thái kiểm chứng: **[V]** đã đọc nguồn gốc trong đợt research; **[S]** mới thấy qua snippet, chưa được trích như sự thật trong bài nộp; **[M]** trích từ trí nhớ, cần kiểm lại.

- **[B1]** Ameisen et al., *Circuit Tracing: Revealing Computational Graphs in Language Models*, Anthropic, 03/2025. https://transformer-circuits.pub/2025/attribution-graphs/methods.html [V]
- **[B2]** Lindsey et al., *On the Biology of a Large Language Model*, Anthropic, 03/2025. https://transformer-circuits.pub/2025/attribution-graphs/biology.html [V]
- **[B3]** Anthropic, Decode, EleutherAI, Goodfire, GDM, *The Circuits Research Landscape*, 08/2025. https://www.neuronpedia.org/graph/info [V]
- **[B4]** Anthropic, *Building and evaluating alignment auditing agents*, 07/2025. https://alignment.anthropic.com/2025/automated-auditing [V]
- **[B5]** *SAEScientist-Bench*, arXiv 2609.09113, 09/2026 [S]
- **[B6]** Anthropic, attention/QK attribution update, 07/2025 (transformer-circuits.pub) [S]
- **[B7]** Anthropic, *Circuits Updates — May 2026* (TWERA). https://transformer-circuits.pub/2026/may-update/index.html [S — phải đọc kỹ]
- **[B8]** Google DeepMind, *Gemma Scope 2*, 19/12/2025. https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/ [V]
- **[B9]** *LLMs Can Annotate Attribution Graphs*, arXiv 2608.02632, 2026 [S]
- **[B10]** Wu et al., *AxBench*, arXiv 2501.17148, ICML 2025 [V qua ghi chú]
- **[B11]** `circuit-tracer` (MIT). https://github.com/safety-research/circuit-tracer [V]
- **[B12]** Neuronpedia (Apache-2.0). https://github.com/hijohnnylin/neuronpedia [V]
- **[B13]** Dunefsky et al., *Transcoders Find Interpretable LLM Feature Circuits*, NeurIPS 2024 [M]
- **[B14]** Wu et al., *Retrieval Head Mechanistically Explains Long-Context Factuality*, arXiv 2404.15574, 2024 [M]
- **[B15]** Olsson et al., *In-context Learning and Induction Heads*, Anthropic, 2022 [M]
- **[B16]** GDM Mech Interp Team, *Negative Results for SAEs on Downstream Tasks*, 03/2025 [V]
- **[B17]** Korznikov et al., arXiv 2602.14111, 2026 [V qua ghi chú]
- **[B18]** Hase et al., *Does Localization Inform Editing?*, arXiv 2301.04213 [M]
