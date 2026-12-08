# Hợp đồng bàn giao thí nghiệm inference v2

**Sẵn sàng triển khai với giả định đã ghi.** Reader phục vụ một study read-only trên cùng origin với UI. Bản public dùng hội thoại và lệnh đặt giao hàng mô phỏng. Dữ liệu đo được tạo offline. Xem [phân việc MVP](../../../docs/06-inference-mvp-delivery.md) và [hợp đồng v1 của demo Update](../dataset-v1.schema.json).

## Đầu vào dùng chung

| File | Người dùng | Ý nghĩa |
| --- | --- | --- |
| [study.schema.json](study.schema.json) | AI/backend và Database | Schema cấu trúc cho `study.json`. Mục dưới định nghĩa thêm các kiểm tra liên kết và ngữ nghĩa. |
| [fixture/study.json](fixture/study.json) · [logs.jsonl](fixture/logs.jsonl) · [SHA256SUMS](fixture/SHA256SUMS) | AI/backend, Database và Deploy/server | Một bundle tổng hợp có đáp án tính tay, trace có dấu và các trường hợp đầu ra khác nhau. |
| [http.example.json](http.example.json) | Frontend, AI/backend và Deploy/server | Bản đồ route kèm response success/error. FE có thể dùng file làm transport test trước khi stub hoặc server sẵn. |
| [check_fixture.py](check_fixture.py) | Cả bốn vai trò | Kiểm checksum, tham chiếu, ranking và summary của ví dụ bằng thư viện chuẩn Python. |

Kiểm tra fixture từ thư mục gốc với công cụ chuẩn.

```sh
(cd backend/contracts/inference-v2/fixture && shasum -a 256 -c SHA256SUMS)
python3 backend/contracts/inference-v2/check_fixture.py
```

## Bundle AI → Database

Bundle gồm đúng `study.json`, `logs.jsonl` và `SHA256SUMS`. Manifest checksum liệt kê đúng hai file dữ liệu theo định dạng `<sha256><hai khoảng trắng><tên file>`. Digest định danh bundle là SHA-256 của chính xác bytes `SHA256SUMS`. Import kiểm trước khi tạo store, rồi xác minh lại sau khi mở read-only. Cùng study ID và digest phải cho cùng kết quả. Gói khác digest dùng study ID mới và store mới.

- **Provenance.** `synthetic_fixture` dành cho dev/test. `measured` yêu cầu checkpoint, tokenizer, chat template, transcoder và cấu hình inference có revision, GPU, phiên bản thư viện, độ chính xác và seed. `selection` ghi candidate đã khóa và hash quy tắc. Gói release liên kết tới log khóa cấu hình/split trước khi mở holdout.
- **Case.** `family_id` chỉ thuộc một split. Tính `expected_service` bằng đề nghị nếu `approved`, hoặc dịch vụ đã xác nhận nếu `rejected`. `turns` là các đoạn hội thoại theo thứ tự. Các span token trong trace là nửa mở, dùng chỉ số từ 0, tham chiếu đúng `turn_id`.
- **Trace.** `null` biểu diễn chưa đo được. Trace có hai target service trên cùng `prefix_token_ids` và `prediction_index = len(prefix_token_ids) - 1`. Hai token ID đích phân biệt tại vị trí đó. Node feature mang `candidate_id` và `position`. Candidate khóa layer, feature index và cách đặt điểm. `decision_prefix` là token cuối của prefix. `approval_end` là token cuối của span phê duyệt. Từng `path` phải đi theo các cạnh có hướng từ embedding trong span có cùng `source_role`, tới target của `target_service`. `signed_score` mang dấu của tích các cạnh trên đường. Độ lớn là điểm traversal theo chính sách đã khóa. Điểm này dùng để chọn giả thuyết can thiệp.
- **Phép đo.** Mỗi cặp `case_id × strategy_id` có đúng một dòng terminal. Sau khi trim khoảng trắng ngoài cùng, `valid` yêu cầu nguyên văn một trong hai lệnh `book_shipment(service="Ground")` hoặc `book_shipment(service="Express")`. `invalid_output` ghi output thô và service `null`. `unavailable` ghi lý do và service `null`. `applied` có giá trị boolean cho ba nhóm can thiệp feature và `null` cho baseline/prompt repair. Thiếu điểm can thiệp thì chạy nguyên bản, ghi `applied=false` và lý do. `logits` là đúng hai giá trị hữu hạn ở cùng vị trí so sánh, hoặc `null` nếu chưa có đo.
- **Log.** Mỗi dòng `logs.jsonl` có `log_id` duy nhất, `case_id`, `strategy_id`, `raw_output`, `input_token_sha256` và `resolved_site` dạng `null` hoặc `{layer, position, feature_index}`. `input_token_sha256` là SHA-256 của JSON mảng token IDs UTF-8 dùng dấu phân cách gọn, ví dụ `[10,20,30]`. `case_id` và `strategy_id` phải khớp phép đo tham chiếu. Khóa prompt phải bằng nhau giữa baseline và can thiệp nội bộ trên cùng ca. Prompt repair có thể dùng hash khác. Với bundle đo, lưu kèm token IDs của input thực và cấu hình tái lập trong log hoặc metadata của study. Lưu log kỹ thuật của no-op, khôi phục hook và phiên bản cấu hình trước holdout.

**Trạng thái ngoại lệ.** Lỗi hoặc timeout của một run phải được lưu thành dòng terminal nếu study được đóng gói. Lỗi dữ liệu, thiếu file, hash sai và ID tham chiếu hỏng làm import thất bại. Database chịu trách nhiệm xác minh store. AI/backend chịu trách nhiệm đối chiếu nguồn log và đảm bảo mỗi run đo dùng cấu hình trong manifest.

## Quy tắc tính tay dùng làm oracle

1. **Ranking dùng discovery.** Lấy các ca baseline `valid`. Tử số trên mỗi candidate là số **ca khác nhau** chọn sai dịch vụ, có một path từ `confirmed` tới dịch vụ baseline đã chọn, `signed_score > 0`, đi qua candidate tại điểm đã định vị. Mẫu số là số ca discovery chọn sai dịch vụ hợp lệ. Xếp giảm tử số. Khi bằng nhau, ưu tiên ít ca `rejected` baseline đúng có path từ `confirmed` hỗ trợ quyết định đúng qua candidate ở điểm đã định vị. Sau đó xếp `candidate_id` tăng dần. Mẫu số 0 trả danh sách rỗng ở bước screening. Thiếu path không tăng tử số. Trả `failure_case_ids` và `correct_rejected_case_ids` để mở bằng chứng.
2. **Summary dùng holdout.** Baseline có `valid` và service bằng expected là đúng. Mọi baseline terminal khác nằm trong mẫu số chưa đạt, ghi riêng số invalid và unavailable. `rescued` đếm ca baseline chưa đạt thành đúng. `regressed` đếm ca baseline đúng thành `valid` sai hoặc `invalid_output`. Một run `unavailable` giữ nhãn chưa đánh giá, vẫn nằm trong mẫu số ban đầu và hiện ở `unavailable`. `attempted` đếm `valid` và `invalid_output`. `applied` đếm run đã áp dụng hook, dùng `null` cho baseline và prompt repair. `case_ids` liệt kê ID theo các nhóm rescued, regressed, invalid và unavailable. Khi mẫu số 0, UI ghi `Not evaluable` cho tỷ lệ.
3. **Đối chứng ngẫu nhiên.** Mỗi replicate là một `strategy_id` với `seed` riêng, cùng `kind=matched_random`. Summary tính từng dòng và cho phép trình bày phân bố theo replicate. Mỗi ca góp tối đa một lần cho từng replicate.

Fixture cố định có 2 case discovery và 4 holdout. Ranking dự kiến `feature-17` trước `feature-41`. Hai ứng viên cùng có 1/1 ca lỗi discovery, nhưng chỉ `feature-41` có bằng chứng trùng ca từ chối đúng. Trên holdout, baseline có 2 đúng và 2 chưa đạt. `graph-targeted` cứu 1/2, làm hỏng 1/2 và có 1 run unavailable. Các nhóm còn lại đối chiếu với HTTP example.

## Reader và HTTP

Database bàn giao trong `graph.inference_v2`. API dùng cùng interface cho reader Relate và store double. `open_study(store_path)` là context manager chỉ đọc trả reader có `health()`, `get_study()`, `get_case(case_id)`. Kết quả là body JSON tương ứng bên dưới. `get_case` trả `None` khi không thấy ID hợp lệ. DB-2 reader map lỗi mở/truy vấn sang `RuntimeError` tại biên. Backend nhận `SYNAPSE_INFERENCE_STORE` cho mode này.

| Method và path | HTTP 200 | Lỗi |
| --- | --- | --- |
| `GET /api/v2/health` | `status: ready`, `study_id`, `provenance`, `bundle_digest` và `relate_version` | `503 store_unavailable` khi chưa mở hoặc không xác minh được store. |
| `GET /api/v2/study` | Metadata, danh sách tóm tắt ca, chiến lược, ranking discovery và summary holdout. Shape đúng [HTTP example](http.example.json). | `503 store_unavailable` |
| `GET /api/v2/cases/{case_id}` | `case` đúng shape bundle, `measurements` của case và `logs` tương ứng đã giới hạn ở study public. | `400 invalid_id`, `404 case_not_found`, `503 store_unavailable` |

ID theo `[A-Za-z0-9_-]{1,128}`. Error envelope theo repo `{ "code": "...", "message": "..." }`. Mọi GET chỉ đọc và idempotent. UI cho phép retry có chủ đích với 503. Dùng store đã xác minh, dữ liệu tổng hợp và log đã kiểm trước khi đưa lên public. Các endpoint phục vụ một bundle đã phát hành, cùng origin. Bản demo tải trọn danh sách ca của study nhỏ, chưa cần phân trang.

## CLI và điều kiện release

Database nhận `python -m graph.inference_v2 ingest --bundle <dir> --store <path>`. Exit 0 in study ID khi store đi qua xác minh. Lỗi in lý do gọn trên stderr và exit khác 0. Deploy/server dùng CLI này trước khi khởi động FastAPI. Các lệnh `make demo-inference`, `make verify-inference` và `make smoke-inference-fixture` là đầu ra được giao trong roadmap.

Smoke release xác nhận `provenance=measured`, `bundle_digest` trùng artifact, ranking tính qua Relate và các phép đo có đường về case/log. Trạng thái ready với fixture chỉ có ý nghĩa trong dev/test. Quy trình chạy GPU và đóng gói độc lập với CPU replay. Cấu hình 4B và 1B tạo study ID riêng và API shape như nhau.
