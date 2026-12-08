# Synapse — Phân việc MVP kiểm thử can thiệp inference

**Sẵn sàng bắt đầu song song.** Bốn vai trò dùng cùng [hợp đồng v2 và fixture](../backend/contracts/inference-v2/README.md). Phương án bám theo [kế hoạch đã đẩy lên ai-backend](https://github.com/TranTungDuong02082006/synapse/blob/0cf6c58811dc918611d7f9833b978fbb14648bd9/docs/05-ke-hoach-kiem-thu-can-thiep-inference.md).

**Đích bàn giao.** Trên một release chạy bằng CPU, giám khảo mở lệnh đặt sai dịch vụ, xem Relate dùng các ca khám phá để xếp hạng feature theo vai trò nguồn và vị trí, đối chiếu các can thiệp đã đo trên cùng ca và kiểm tra số lệnh đúng bị làm hỏng trên tập giữ riêng. Màn hình cho phép mở từng lần chạy và log nguồn. Gói đo dùng một checkpoint, ưu tiên Gemma 3 4B IT BF16. Luồng dự phòng dùng 1B với cùng hợp đồng và một study riêng.

## Cách làm song song

| Vai trò | Phạm vi ghi chính | Đầu vào có ngay | Bằng chứng hoàn thành độc lập |
| --- | --- | --- | --- |
| **AI/backend · TranTungDuong02082006** | `backend/`, runner, exporter, validator và HTTP v2 | Bundle mẫu, expected outputs và store double đọc fixture | Runner xuất gói đúng hợp đồng. API test qua store double. Kết quả GPU có log và manifest đủ truy lại. |
| **Frontend · dk0z** | `web/`, màn hình điều tra và kịch bản demo | [Mock HTTP](../backend/contracts/inference-v2/http.example.json) với ca đúng, hỏng, thiếu trace, lỗi cú pháp và lỗi API | Walkthrough và test UI chạy với mock cục bộ, gồm đường từ tổng số đến đúng run và log. |
| **Database · Long Ha** | `graph/`, importer, truy vấn, adapter DB-2/v2 | [Bundle tổng hợp](../backend/contracts/inference-v2/fixture/study.json), checksum và kết quả tính tay | Import fixture bằng Relate thật, so kết quả với oracle, thử lại cùng bundle và test lỗi khi tham chiếu hỏng. |
| **Deploy/server · Mingpham** | `Makefile`, `ops/`, quickstart ở README, đóng gói | Mock HTTP và trang tĩnh placeholder của repo | Smoke test độc lập trên stub, kiểm ca thiếu store và từ chối fixture khi yêu cầu release. Có sẵn thông số cắm app, UI và bundle thật. |

Mỗi vai trò có thể mở PR, chạy test và đưa bằng chứng riêng dù ba PR kia chưa có. Review chéo chạy trên fixture. Cơ sở tích hợp đề xuất là `main@4136f74` có DB-2. Lấy phần giao diện circuit cần tái dùng từ `ai-backend@0cf6c588` theo file và test liên quan. Sau khi chia sẻ các file hợp đồng này, mỗi vai trò đưa chúng vào nhánh làm việc trước khi code phần riêng. Ghi rõ nếu team chọn SHA tích hợp khác.

Khi phát hiện hợp đồng có lỗi, chủ vai trò ghi một ví dụ tái hiện vào PR. AI/backend chịu trách nhiệm cập nhật phiên bản hợp đồng trong một thay đổi có đủ bundle, HTTP example và expected results. Tiếp tục phần theo hợp đồng cũ trong khi thay đổi được review. Mỗi người tự ghép và sửa adapter thuộc phần mình khi có build của vai trò bên kia. Deploy/server điều phối replay cuối và khóa release.

## Công việc và tiêu chí nghiệm thu

### AI/backend · GPU, evidence và API

| ID | Công việc và đầu ra | Nghiệm thu độc lập · Reviewer |
| --- | --- | --- |
| **AI-1 · Manifest và baseline** | Sinh cặp duyệt/từ chối cho hai chiều đổi dịch vụ và ca hai nguồn đồng ý. Khóa split theo họ, checkpoint, tokenizer, transcoder và decoding. Ghi output thô, kết quả parse, đáp án kỳ vọng và token IDs. Dùng A100 cho baseline 4B trước, rồi chọn cặp để trace. | Test chuẩn hóa lệnh đúng/sai/lỗi cú pháp trên CPU. Báo số ca theo họ và trạng thái. Có ít nhất một lỗi chọn sai **dịch vụ hợp lệ**, cùng ca đối chứng đúng. **Database** review ID, split và khả năng import. |
| **AI-2 · Trace và can thiệp** | Export hai logit trên cùng prefix, signed paths, span nguồn, feature instance và vị trí tương đối sau thông tin duyệt. Đo hook mức 0, tháo hook trở về baseline. Đo phương án do graph chọn, feature từ một ca, đối chứng ngẫu nhiên ghép cùng layer/vị trí/mức thay đổi và bản sửa prompt. | Smoke offline một cặp, kèm VRAM peak, thời gian, token hash và log. Trong lúc DB-2 đang làm, chạy ứng viên theo ranking tính tay từ fixture hoặc runner tham chiếu. Khi importer thật sẵn, so danh sách xếp hạng và khóa đúng quy tắc được dùng trước khi mở holdout. **Database** review quy tắc và oracle. |
| **AI-3 · Gói đo và HTTP v2** | Xuất bundle kiểm được checksum, JSON Schema, dữ liệu tham chiếu và log. Trên holdout ghi trạng thái mọi phép thử kể cả không áp dụng, lỗi cú pháp và thiếu kết quả. Cài adapter FastAPI v2 theo hợp đồng. | Contract test qua store double trả cùng shape với HTTP example. Release sử dụng bundle `measured` và reader Relate. **Frontend** review response và các nhãn cần hiển thị. |

### Frontend · Luồng giám khảo và bằng chứng

| ID | Công việc và đầu ra | Nghiệm thu độc lập · Reviewer |
| --- | --- | --- |
| **FE-1 · Tổng quan thí nghiệm** | Một entry point tiếng Anh ở `/inference.html`. Hiện nguồn dữ liệu, model, ranked candidate, số sửa được, số ca đúng bị hỏng, độ phủ và mẫu số. Dùng mock HTTP làm transport ở chế độ dev/test. | Với fixture, từ một tổng số mở đúng case bằng ID. Có trạng thái loading, empty, 400/404/503, `synthetic_fixture` ghi rõ. **Deploy/server** chạy walkthrough cục bộ. |
| **FE-2 · Case và phép đo** | Hiển thị hai nguồn và hai logit, nút chọn feature, bảng so baseline/can thiệp/đối chứng, lệnh raw và log ref. Cho phép đi từ ca lỗi sang ca đúng bị thoái lui của cùng chiến lược. | Test cùng prompt cho can thiệp nội bộ, prompt khác có nhãn riêng, thiếu path hoặc logit hiện trạng thái thiếu dữ liệu. Mọi claim khớp contract, attribution có nhãn giả thuyết. **AI/backend** review thuật ngữ và số liệu. |
| **FE-3 · Demo** | Viết storyboard tiếng Anh dưới hai phút. Dùng fixture để lưu walkthrough và kiểm thứ tự bấm cùng lời thuyết minh. | Bàn giao storyboard và dry-run để Deploy/server có thể tái hiện trên release candidate. **Deploy/server** review. |

### Database · Dữ liệu, Relate và adapter

| ID | Công việc và đầu ra | Nghiệm thu độc lập · Reviewer |
| --- | --- | --- |
| **DB-1 · Import có xác minh** | Module `graph.inference_v2` import bundle v2 vào store riêng. Kiểm checksum, khóa phiên bản, ID, quan hệ, dấu cạnh, log ref và duplicate. Chỉ công bố store sau khi đọc lại được. | Fixture import trên Relate 1.2.0. Import lại cùng digest cho cùng counts. Bundle bị chỉnh byte, tham chiếu gãy hoặc gói khác cùng study ID bị từ chối. **Deploy/server** chạy CLI chỉ với fixture. |
| **DB-2 · Truy vấn tác động xuyên ca** | Lưu đường có hướng, source role, target service và feature instance. Cypher tìm xếp hạng discovery, truy đường từ nguồn tới hai target và tập ca cùng phương án. Tính summary theo trạng thái run. | Ra đúng ranking và mẫu số trong HTTP example. Chứng minh thay đường hỗ trợ trong fixture làm đổi ranking. Thêm test path âm, đường thiếu, và ca holdout xuất hiện nhiều lần mà không ảnh hưởng xếp hạng. **AI/backend** review kết quả tính tay. |
| **DB-3 · Reader và bàn giao store** | Mở read-only theo contract, lấy study/case/log evidence, cung cấp build fingerprint theo bundle digest. | Test reader trực tiếp với store fixture và lỗi version/missing store. Khi có bundle đo, chạy lại cùng lệnh và gửi digest, counts, ranking, bằng chứng truy xuất. **AI/backend** ghép adapter HTTP. |

### Deploy/server · Smoke, release và bản nộp

| ID | Công việc và đầu ra | Nghiệm thu độc lập · Reviewer |
| --- | --- | --- |
| **OPS-1 · Stub và kiểm contract** | Thêm chế độ phục vụ HTTP example v2 và placeholder từ `ops/`. Viết `make smoke-inference-fixture` cho success, lỗi ID, lỗi thiếu store và fixture có nhãn. | Chạy lệnh trên clean checkout với Python và fixture, dùng trang placeholder đến khi frontend sẵn. Smoke phát hiện response thiếu trường bắt buộc hoặc graph/measurement ID không nối được. **Frontend** dùng cùng stub cho walkthrough. |
| **OPS-2 · Demo CPU và kiểm release** | Tạo `make demo-inference` và `make verify-inference`. Chốt path `BUNDLE`, `STORE`, cổng và lệnh chạy. Release check yêu cầu `measured`, health đúng digest, truy vấn Relate thật và đủ luồng. | Kiểm template build và smoke bằng fixture riêng. Khi có các PR, chạy thử một lượt tích hợp đầy đủ với fixture, rồi đổi đúng bundle đã xác minh để chạy release. **Database** tái chạy từ checkout độc lập. |
| **OPS-3 · Bản nộp** | Chuẩn bị quickstart tiếng Anh và checklist ảnh, video hoặc URL demo, SHA, digest, phiên bản Relate và disclosure. Kiểm topic `relate`, quyền dùng dữ liệu và truy cập ẩn danh. | Quickstart và checklist có thể nghiệm thu với fixture. Khi G3 sẵn, Deploy/server dùng storyboard để quay đúng release hoặc lưu URL demo hoạt động, rồi mở thử ẩn danh. **Frontend** đối chiếu bản demo với UI. |

## Cổng tích hợp và quy tắc quyết định

| Cổng | Điều kiện đạt | Người xác nhận |
| --- | --- | --- |
| **G0 · Hợp đồng** | Bốn vai trò nhận cùng checksum của fixture. Mỗi vai trò đọc được example và chạy phần mình với fixture hoặc store double. AI chạy baseline song song. | Từng owner cập nhật bằng chứng trong PR của mình. |
| **G1 · Tích hợp fixture** | Fixture qua importer Relate → FastAPI → UI → smoke. Ranking và counts khớp oracle. Truyền qua một đường bằng chứng đầy đủ và một ca lỗi dự kiến. | Database xác nhận Cypher. AI/backend xác nhận API. Frontend xác nhận thao tác. Deploy/server lưu log. |
| **G2 · Kết quả đo** | Có lỗi chọn sai dịch vụ hợp lệ ở discovery, trace hai logit, một can thiệp theo feature chạy được qua kiểm tra hook và bằng chứng đo baseline/đối chứng. Khóa quy tắc trước holdout. Holdout có cả hai chiều và hai trạng thái duyệt, ít nhất một baseline đúng và một baseline sai hợp lệ để đánh giá hai phía. Báo cáo ca thiếu và lỗi format. | AI/backend công bố bundle. Database dựng lại ranking chỉ từ discovery. |
| **G3 · MVP** | Từ checkout sạch, `make demo-inference` dùng bundle đo, `make verify-inference` qua, một người khác làm theo README để mở ca sai, can thiệp, ca đúng và log. Video hoặc link dùng đúng release. | Cả bốn xác nhận phần mình trên cùng SHA và digest. |

**Dự phòng có điều kiện.** Nếu 4B hết bộ nhớ hoặc thiếu lỗi nguồn cũ sau lượt screening đã khóa, AI/backend dùng 1B cùng hợp đồng cho một study riêng. Frontend, Database và Deploy tiếp tục qua G1 trong lúc đổi model. Nếu can thiệp chạy đúng kỹ thuật mà thua prompt repair hoặc làm hỏng ca đúng, demo vẫn trình bày kết quả và quyết định bác phương án. Khi thiếu bằng chứng đo để qua G2, fixture chỉ qua được G1. Demo Update v1 là phương án nộp riêng, ghi rõ trạng thái của MVP inference.

**Mốc nộp.** Dùng các cổng theo thứ tự G0, G1, G2, G3 và giữ mốc nội bộ **10/12/2026** theo checklist hiện có. Deadline chính thức **09:00 ngày 12/12/2026 giờ Việt Nam**. Năng lực và lịch A100 của từng người cần ghi ở kickoff. Nếu thiếu thời gian, ưu tiên một màn hình, một study và một checkpoint đã xác minh để dành thời gian cho G3. [Checklist nộp bài](../ops/SUBMISSION_CHECKLIST.md) · [Luật Devpost](https://relate.devpost.com/rules)

Một việc chỉ đạt khi PR của owner có **lệnh đã chạy, kết quả, SHA hoặc dataset digest và bằng chứng tương ứng**. Bốn PR đạt kiểm tra độc lập và G3 đạt thì MVP hoàn thành.
