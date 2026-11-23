# Synapse — Roadmap triển khai MVP

**Đích bàn giao** là một MVP chạy được để nộp Relate by Neo4j Hackathon. Roadmap chốt phạm vi bản thi theo hướng Update đã thảo luận. Hai proposal là tài liệu tham chiếu cho phương pháp và phạm vi nghiên cứu dài hơn. Lịch dưới đây dùng các mốc trong proposal. Số giờ của từng thành viên chưa được xác nhận. [Research proposal](01-research-proposal.md) · [Product proposal](02-product-proposal.md)

## 1. Luồng MVP mà giám khảo phải chạy được

1. Mở Synapse, chọn một ca model dùng **fact cũ** sau khi người dùng đính chính. Xem câu trả lời thực tế, đáp án mong đợi và hai lượt khai/sửa fact.
2. Xem đường attribution có hướng từ token của fact qua feature tới token đáp án. Chọn một feature trên đường để tìm các hội thoại khác có feature đó trên đường đã công bố, thông qua truy vấn Cypher trong Relate.
3. Mở kết quả turn knockout chạy trước trên model gốc. Xem lượt bị can thiệp, điểm trước/sau, mức thay đổi và cách diễn giải. UI ghi rõ đây là kết quả ghi sẵn. Nếu tác động chưa rõ, hiển thị **chưa đủ bằng chứng**.

**Phạm vi bắt buộc** gồm một model và bộ transcoder cố định, ít nhất hai hội thoại Update tổng hợp đã chạy thật gồm một ca lỗi và một ca đúng, ít nhất một feature chung trên các đường attribution được demo, và một kết quả knockout thật cho ca lỗi. Mục tiêu mở rộng là 5–10 ca sau khi tích hợp được luồng tối thiểu. Bản giám khảo chạy bằng dữ liệu đã đóng gói, không cần GPU, model weights hay API key. Relate thực thi truy vết và truy vấn xuyên hội thoại khi người dùng thao tác.

**Mở rộng sau khi MVP qua nghiệm thu** gồm MCP/Evidence Agent, hybrid search, WASM, can thiệp live và các nhóm dữ liệu khác. Bản thi dùng một màn hình Timeline có liên kết ca tương tự và bằng chứng. Giao diện dùng tiếng Anh cho giám khảo.

## 2. Nhánh và điểm bàn giao

| Thành viên | Nhánh làm việc | Phần sở hữu | Cách bắt đầu độc lập |
|---|---|---|---|
| **dk0z** | `frontend` | `web/`, trải nghiệm giám khảo và video dự phòng | Dùng mock trả đúng API v1 để dựng và test toàn bộ UI |
| **Long Ha** | `database` | `graph/`, schema Cypher, importer và truy vấn Relate | Dùng graph fixture nhỏ với đường đi và kết quả truy vấn tính tay |
| **Mingpham** | `deploy-server` | `ops/`, `Makefile`, cấu hình triển khai, runbook và đóng gói bản nộp | Dựng build và smoke test với trang tĩnh cùng HTTP stub theo v1 |
| **TranTungDuong02082006** | `ai-backend` | `backend/`, pipeline AI, dữ liệu thật và HTTP API | Sinh graph offline. Viết và test API trên stub của lớp truy vấn Relate |

Mỗi người tạo nhánh trực tiếp từ `main` và mở một PR về `main`, gắn mã task và reviewer trong bảng bên dưới. Phần ghép nối cuối nằm trong PR của chủ sở hữu phần thay đổi. Mingpham điều phối build chung, từng chủ nhánh xử lý lỗi ở phần mình. Đổi hợp đồng v1 cần cập nhật tài liệu và fixture trong cùng PR, có review từ người cung cấp và người dùng hợp đồng. Reviewer có thể duyệt phần độc lập bằng fixture trước. Các tiêu chí cần dữ liệu thật được xác nhận ở gate tích hợp.

### Hợp đồng v1 cần khóa ở buổi kickoff

| Biên bàn giao | Đầu ra tối thiểu |
|---|---|
| **AI → Database** | Gói JSON có `schema_version: 1`, ID phiên bản dữ liệu, model/tokenizer/transcoder và revision, cấu hình tracing, seed và nguồn dữ liệu. Mỗi ca có `case_id`, lượt với `turn_id` và span token, lượt/span của fact cũ và mới, đáp án thực tế và mong đợi, node/cạnh attribution có ID, logit đích và `eta`. Feature có ID ổn định theo model/transcoder/layer/index. Cạnh có hướng và trọng số có dấu. Bản ghi knockout có ID, `case_id`, `turn_id`, phương pháp, điểm trước/sau và tham chiếu log chạy thật. |
| **Database → Backend** | Lớp truy vấn Python trong `graph/` có ba thao tác `list_cases()`, `get_case(case_id)` và `related_cases(case_id, feature_id)`. `get_case` trả lượt, đường đi có thứ tự từ fact tới logit và bằng chứng của đúng ca. `related_cases` trả các ca khác có cùng feature trên đường đã công bố, mỗi ca chỉ xuất hiện một lần. API dùng các thao tác này trên store do importer Relate tạo. |
| **Backend → Frontend** | Cùng origin, chỉ đọc. `GET /api/v1/cases` trả danh sách có ID, tiêu đề và kết quả đúng/sai. `GET /api/v1/cases/{case_id}` trả hội thoại, fact cũ/mới, đáp án, `eta`, các đường và bằng chứng. `GET /api/v1/cases/{case_id}/features/{feature_id}/related` trả ca liên quan. Lỗi có `code` và `message`, với `400` cho ID sai định dạng, `404` cho ID không tồn tại và `503` khi store chưa sẵn sàng. Danh sách rỗng trả `[]`. |
| **Backend và Frontend → Deploy** | `web/` xuất bản build tĩnh. Backend trả `GET /healthz` sau khi mở được đúng store và dữ liệu; trả `503` nếu chưa sẵn sàng. Mingpham đóng gói web và API cùng origin, kiểm tra release bằng `make demo` từ checkout sạch trên môi trường đã ghi trong README. |

- Contract chung dùng fixture tổng hợp có hai ca, một feature chung và một kết quả knockout minh họa. Đường công bố là đường xếp hạng cao nhất cho mỗi fact tới logit đích nếu tìm được. ID dùng chung xuyên các lớp. Các giá trị số đã đo phải hữu hạn. Trường số chưa đo trả `null` và UI hiện trạng thái tương ứng.
- MVP dùng hai ứng viên là token đơn hợp lệ tại cùng vị trí dự đoán. Thước đo can thiệp là `margin = logit(fact mới) − logit(fact cũ)`, với `delta = margin sau − margin trước`. Giá trị dương cho thấy can thiệp làm model nghiêng hơn về fact mới, kể cả khi đáp án chưa đổi. Tách phép đo này khỏi điểm attribution. Phiên bản demo gắn với đúng gói dữ liệu và log nguồn.
- Ở kickoff, TranTungDuong02082006 chốt mẫu gói AI và JSON response, Long Ha kiểm ID/schema và kết quả kỳ vọng, dk0z rà trường UI, Mingpham rà health và lệnh chạy. Mỗi bên có thể chuẩn bị fixture theo bảng trong lúc review. Fixture và stub chỉ dùng cho dev/test.

## 3. Công việc và nghiệm thu theo nhánh

### dk0z · Frontend

| Task | Đầu vào → đầu ra | Tiêu chí nghiệm thu | Bằng chứng · Reviewer |
|---|---|---|---|
| **FE-1 · Timeline và đường attribution** | Mock API v1 → một màn hình chọn ca, hiển thị transcript, fact cũ/mới, actual/expected, đường đi và `eta` | Người xem tìm được lượt đính chính và feature trên đường. UI đọc được trên desktop, có trạng thái tải, lỗi và thiếu đường dữ liệu. | Clip chạy trên mock và kết quả kiểm các trạng thái · Long Ha |
| **FE-2 · Ca liên quan và bằng chứng** | Quan hệ feature và kết quả knockout từ API → điều hướng ca liên quan, bảng điểm trước/sau và nguồn phép đo | Click feature mở được ca khác. Điểm, chiều `delta` và nhãn ghi sẵn khớp API. Danh sách rỗng và kết quả chưa đủ bằng chứng được hiển thị rõ. | Clip hoặc test UI chạy với API thật của bản tích hợp · TranTungDuong02082006 |
| **FE-3 · Video dự phòng** | Release đã chạy → một video tiếng Anh tối đa 2 phút | Video cho thấy ca lỗi, đường, ca liên quan và knockout trên cùng release. Link xem ẩn danh, nội dung do đội tạo và có quyền dùng tài sản. | Link video và xác nhận mở được trong cửa sổ ẩn danh · Mingpham |

### Long Ha · Database

| Task | Đầu vào → đầu ra | Tiêu chí nghiệm thu | Bằng chứng · Reviewer |
|---|---|---|---|
| **DB-1 · Schema, fixture và importer** | Hợp đồng gói AI → fixture tính tay, schema Relate, lệnh ingest và store truy vấn được | Import giữ đúng ID, cạnh, hướng và tham chiếu evidence. Chạy lại cùng gói không nhân bản dữ liệu. Gói sai phiên bản hoặc có tham chiếu hỏng báo lỗi rõ, không để store được công bố ở trạng thái nửa chừng. | Lệnh chạy, phiên bản Relate, log đếm sau hai lần import và test gói lỗi · TranTungDuong02082006 |
| **DB-2 · Truy vết và truy vấn xuyên ca** | Store fixture rồi store thật → ba thao tác truy vấn `graph/` | Truy vết bắt đầu tại span fact, tới đúng logit trong cùng ca. Xếp hạng theo tích độ lớn trọng số đã chuẩn hóa theo node đích, có giới hạn độ sâu. Truy vấn liên ca lọc đúng feature xuất hiện trên đường đã công bố, loại ca hiện tại và loại trùng. | Cypher, kết quả đối chiếu fixture và một output có ca liên quan trên store thật · dk0z |

### TranTungDuong02082006 · AI/backend

| Task | Đầu vào → đầu ra | Tiêu chí nghiệm thu | Bằng chứng · Reviewer |
|---|---|---|---|
| **AI-1 · Kiểm khả năng tracing và tạo dữ liệu** | Prompt Update tổng hợp, model/transcoder theo G1 → gói JSON v1 và hướng dẫn tái tạo | Sinh được một graph thật ở pilot. Gói cuối có ca lỗi và ca đúng từ output thật, mapping span hợp lệ, có `eta`, và feature định danh nhất quán giữa các ca. Ghi runtime, revision, seed, cấu hình và nguồn. | Manifest, log pilot, gói versioned, lệnh tái tạo và checksum · Long Ha |
| **AI-2 · Chạy turn knockout** | Ca lỗi đã ghi nhận và span lượt → kết quả can thiệp trên model gốc | Chặn attention từ các vị trí sau lượt mục tiêu tới span của lượt đó theo phương pháp trong proposal. Điểm trước/sau dùng chung target và cách tính. Lưu đúng lượt, `delta` và nguồn phép đo. Diễn giải áp dụng cho ca đã đo, kết quả yếu ghi chưa đủ bằng chứng. | Log chạy có lượt/target và điểm gốc, JSON evidence cùng lệnh hoặc notebook tái tạo · Long Ha |
| **BE-1 · API đọc và health** | Stub `graph/` rồi store Relate → HTTP API v1 | Contract test đạt cho trường hợp có dữ liệu, rỗng, ID sai và store chưa sẵn sàng. Smoke với store thật cho thấy response của luồng demo đến từ truy vấn Relate thực thi trên bản phát hành. | Kết quả contract test, request/response mẫu và log smoke dùng Relate · Mingpham |

### Mingpham · Deploy/server

| Task | Đầu vào → đầu ra | Tiêu chí nghiệm thu | Bằng chứng · Reviewer |
|---|---|---|---|
| **OPS-1 · Build và chạy local** | HTTP stub trước, build web/API và gói dữ liệu sau → runtime đóng gói, `make demo`, runbook | Build gắn revision Git, phiên bản Relate và phiên bản dữ liệu. Một checkout sạch dựng được UI, API và store Relate theo README mà không cần GPU hay API key. Thiếu dữ liệu có thông báo lỗi và health trả `503` khi API chưa sẵn sàng. | Log build, lệnh smoke, log kiểm lỗi và một lần chạy từ checkout sạch do reviewer thực hiện · dk0z |
| **OPS-2 · Phát hành và hồ sơ Devpost** | Build qua gate tích hợp, asset và khai báo từ cả đội → URL demo, runbook, hồ sơ sẵn nộp | Demo công khai chạy đúng release và cùng origin. Nếu hosting là blocker, dùng video công khai đạt FE-3 và giữ luồng local đạt OPS-1. Hồ sơ có đủ thông tin và link theo checklist bên dưới. | URL hoặc video đã kiểm ẩn danh, SHA bản phát hành và checklist hồ sơ · TranTungDuong02082006 |

**Done cho từng task** khi đầu ra mở hoặc chạy được, reviewer xác nhận tiêu chí và PR có link hoặc lệnh tái kiểm bằng chứng. Ghi bằng chứng theo mẫu ngắn `task · commit/dataset · lệnh và kết quả hoặc link · reviewer`. File lớn có thể đính kèm release với checksum. Mock pass chỉ đủ cho nghiệm thu phần làm độc lập.

## 4. Mốc tích hợp và phương án dự phòng

| Mốc mục tiêu | Phải có trước khi đi tiếp | Người xác nhận |
|---|---|---|
| **22–24/11 · Khóa v1 và thử rủi ro** | Một mẫu gói/response thống nhất, một fixture truy vấn Relate có kết quả tính tay, một graph pilot thật tương thích tracer. Frontend và deploy có thể bắt đầu từ mock ngay. | TranTungDuong02082006 + Long Ha xác nhận graph, dk0z + Mingpham xác nhận hợp đồng chạy |
| **25–27/11 · Ghép một ca** | Một ca thật qua importer → Relate → API → Timeline, kèm một bản ghi knockout đã đối chiếu log. API mock được thay bằng API thật ở luồng ghép. | Long Ha + dk0z, TranTungDuong02082006 kiểm số đo |
| **28/11–06/12 · Ghép MVP đầy đủ** | Ca lỗi, ca đúng, truy vấn feature liên ca và bằng chứng đều hoạt động trên cùng bản build. Kiểm ca thiếu bằng chứng và lỗi startup. Cố định dữ liệu demo khi gate đạt. | Cả đội, Mingpham chốt SHA và ID gói dữ liệu |
| **07–10/12 · Nghiệm thu, quay và nộp** | Reviewer chạy theo README từ checkout sạch, kiểm link ẩn danh, video và checklist. Mục tiêu nộp nội bộ ngày 10/12. Ngày 11/12 là dự phòng. | dk0z kiểm trình duyệt, Long Ha kiểm truy vấn, TranTungDuong02082006 kiểm evidence, Mingpham gom hồ sơ |

Đường găng là **graph thật và knockout → ingest và truy vấn Relate → API/web → chạy sạch và nộp**. Trong lúc dữ liệu thật đang chạy, ba nhánh còn lại nghiệm thu trên mock hoặc fixture. Nếu G1 trượt, thử model/transcoder dự phòng trong proposal và giữ nguyên hợp đồng v1. Nếu khó tái hiện ca lỗi, rút ngắn hội thoại Update và thử biến thể đã ghi seed. Nếu hết mốc ghép một ca mà vẫn thiếu graph hoặc knockout thật, cả đội quyết định đổi cấu hình hay cập nhật phạm vi bài nộp trước khi làm polish. Fixture chỉ minh họa hợp đồng. Nếu hết thời gian, dừng ở bộ ca tối thiểu, quay trên luồng đã xác minh và dùng video khi hosting chưa sẵn sàng.

## 5. Gate cuối · Đủ để submit

Nghiệm thu đủ bốn phần là điều kiện đầu vào. **Release chỉ đạt Completeness nội bộ khi tất cả mục dưới đây có bằng chứng trên cùng commit và phiên bản dữ liệu.**

- [ ] **Chạy được từ đầu.** Người không phụ trách deploy dùng checkout sạch và README để chạy `make demo`. Ghi môi trường hỗ trợ, lệnh thực tế và kết quả. Trình duyệt mở được app, API đọc store đã ingest và health đạt.
- [ ] **Giữ được luồng end-to-end.** Người kiểm tự chọn ca lỗi, thấy fact cũ và lượt sửa, mở đường attribution, bấm feature để tới ít nhất một ca khác rồi xem kết quả can thiệp của ca gốc. Đính kèm clip hoặc checklist chạy thực tế cộng output Cypher tương ứng.
- [ ] **Truy nguyên được bằng chứng.** Đối chiếu điểm hiển thị với log model gốc, kiểm dữ liệu release là gói thật đã version hóa, kiểm thiếu evidence hiển thị đúng và xác nhận artefact được phép công bố.
- [ ] **Đủ hồ sơ.** Repo GitHub public, topic bắt buộc `relate`, giữ public và giữ topic đến hết công bố giải. Hồ sơ có tiêu đề và mô tả, link repo, hướng dẫn cài/chạy, link demo hoạt động hoặc video tối đa hai phút xem ẩn danh, năng lực Relate thực dùng, công cụ bên thứ ba, quyền sử dụng dữ liệu/tài sản, phần tái sử dụng và khai báo AI đáng kể. Kiểm bằng cửa sổ ẩn danh. [Luật Devpost](https://relate.devpost.com/rules)
- [ ] **Một bài nộp cho cả đội.** Mingpham chuẩn bị hồ sơ. Người nộp đề xuất là TranTungDuong02082006, xác nhận ở kickoff theo tài khoản Devpost đã đăng ký. Người nộp thêm đủ thành viên và ghi lại link hoặc xác nhận nộp trước **09:00 ngày 12/12/2026 giờ Việt Nam**. [Lịch Devpost](https://relate.devpost.com/details/dates)

**Quyết định · Ready with tracked risks.** Bốn nhánh có thể bắt đầu từ v1. Rủi ro cần xử lý đầu tiên là có graph và knockout thật cho ca Update. Gate ở mục 5 xác định lúc bản MVP thực sự sẵn sàng nộp.
