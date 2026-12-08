# Synapse — Kế hoạch triển khai AI/backend cho inference v2

**Phạm vi** gồm AI-1 manifest và baseline, AI-2 trace và can thiệp, AI-3 gói đo và API. Bàn giao cuối là một bundle đo có thể xác minh và ba endpoint đọc study trên CPU. Database nhận bundle và triển khai reader Relate. Frontend dùng HTTP example. Deploy/server đóng gói demo từ các giao diện đã công bố.

**Mốc tham chiếu.** Checkout làm việc là `ai-backend@fd0e1fb`. Kế hoạch nghiên cứu mới nhất đã đọc ở remote `ai-backend@0cf6c588`. Hợp đồng dùng bản trên `main@b94def0`. Hai revision này được xác minh trên GitHub. Fixture đang có ở checkout làm việc trùng bytes với bản main cho schema, mock HTTP, script kiểm tra và ba file bundle. [Kế hoạch nghiên cứu](https://github.com/TranTungDuong02082006/synapse/blob/0cf6c58811dc918611d7f9833b978fbb14648bd9/docs/05-ke-hoach-kiem-thu-can-thiep-inference.md) · [Phân việc bốn vai trò](https://github.com/TranTungDuong02082006/synapse/blob/b94def046dfc265719e7b5acd6d117819c2fd698/docs/06-inference-mvp-delivery.md) · [Hợp đồng v2](https://github.com/TranTungDuong02082006/synapse/tree/b94def046dfc265719e7b5acd6d117819c2fd698/docs/inference-v2)

## Triển khai pilot sau phản biện

- **AI-1.** Runner kiểm nội dung và token của cặp duyệt/từ chối trước khi tải kết quả sinh. Cả hai chiều có bảng cặp riêng. Dùng nhãn `both_correct`, `sticky_old`, `recency`, `both_wrong` và `incomplete`. `both_correct` mô tả kết quả quan sát được của cặp.
- **AI-2.** Lock lưu digest của manifest, baseline và trace. Ứng viên graph cần hỗ trợ từ ít nhất hai họ discovery. Đối chứng một ca đọc đường dương mạnh nhất của ca có margin sai lớn nhất. Pilot chốt một feature tại `approval_end` với cùng factor cho các đối chứng. Đo L2 sau khi cast trên đầu ra `post_feedforward_layernorm`. Holdout ghi theo họ, ca thiếu và ca có hook khớp. Mọi kết quả dùng mức bằng chứng pilot.
- **AI-3.** Packer kiểm lại log và đối chiếu ứng viên đã khóa với oracle v2. Các báo cáo pilot nằm trong metadata cho phép của v2. Khi hai quy tắc chọn ứng viên khác nhau, giữ các báo cáo đo để review phiên bản hợp đồng. Fixture chung và hợp đồng HTTP v2 tiếp tục dùng cho phần tích hợp độc lập.

Luồng CPU qua dữ liệu kiểm thử đã xác minh. Cổng A100 gồm baseline 4B, trace một cặp, smoke no-op và tháo hook, discovery toàn bộ, rồi holdout sau khi khóa. Bundle phát hành và replay qua Relate cần kết quả trên checkpoint thật cùng reader của Database. [Lệnh replay](../backend/README.md#lock-and-run-the-shipment-pilot)

## Baseline trên A100 ngày 1/12/2026

Hai lượt dùng cùng manifest seed 41, 20 ca discovery mỗi lượt, BF16, greedy, Torch `2.8.0+cu128` và Transformers `4.57.3`. Máy báo NVIDIA A100 80GB PCIe và 81.153 MiB VRAM trống lúc preflight. Tokenizer của checkpoint 4B đã qua kiểm tra cặp và hai token đích trên đủ 20 prompt.

| Checkpoint | Đúng | Sai dịch vụ hợp lệ | Sai định dạng | Thiếu kết quả | Cặp đủ điều kiện trace | Thời gian |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 3 4B IT `093f9f3` | 17 | 3 | 0 | 0 | 0 | 13,48 giây |
| Gemma 3 1B IT `dcc83ea` | 1 | 0 | 19 | 0 | 0 | 9,25 giây |

4B đúng cả hai ca ở 6/8 cặp. Hai cặp còn lại đều theo chiều Express → Ground. Cặp `transfer` chọn dịch vụ đề xuất ở cả hai trạng thái. Cặp `returns` trả về dịch vụ sai ở cả hai trạng thái. 1B có tám cặp thiếu ít nhất một lệnh hợp lệ. Các output sai format là câu văn thường, nên chỉ bỏ code fence hoặc đổi quy tắc dấu nháy sẽ giữ nguyên kết quả screening.

G2 của thí nghiệm sticky-old dừng ở discovery. Holdout chưa được mở. Log, manifest, provenance của checkpoint và phiên bản thư viện được lưu trong `data/metrics/shipping-a100-20261201/`. SHA-256 của manifest là `8e20760ba9d0337cdb20253e769561ab4eb679bf1a410db37d23176a2fbf04f5`. Chế độ `--diagnostic-case-id` phục vụ kiểm tra kỹ thuật CUDA trên ca discovery có đủ logit và lệnh hợp lệ.

## Kết quả smoke CUDA

- Trace hai logit trên ca 1B `dispatch-reverse-approved` xuất 328 node, 7.265 cạnh và 646 đường có dấu. Pha trace mất 1,53 giây và đạt đỉnh 3,47 GiB VRAM reserved. Cấu hình mặc định và lần mở rộng đến 512 feature đều giữ 0 feature tại `approval_end`.
- Smoke hook riêng dùng feature active 672 ở layer 10, token 77. Giữ 50% activation tạo thay đổi L2 26,20 trên tensor sau `post_feedforward_layernorm`. No-op và lần gỡ hook khôi phục đúng token đầu ra và hai logit baseline. Lệnh sinh vẫn là `book_shipment(service="Ground")`. Nguồn feature trong log là `active_transcoder_feature`.
- Hai smoke xác minh trace và hook chạy trên CUDA. Không có ứng viên xuyên ca, phép so holdout hay bundle release `measured` cho thí nghiệm sticky-old. Dữ liệu chẩn đoán dùng stage riêng và bị từ chối khi tạo lock.

## Study recap trên Gemma 3 4B IT

Study `shipping-recap-v1` đưa bản trích dẫn đề xuất vào sau quyết định duyệt. Manifest seed 41
có 60 ca discovery và 60 ca holdout theo họ độc lập. Discovery đúng 49/60 và sai dịch vụ hợp
lệ 11/60. Có 5 cặp ưu tiên đề xuất, thuộc 4 họ và cả hai chiều. Cổng đã khóa cần 6 cặp, nên
holdout chưa được mở. Manifest, log, truy vấn và kết quả đo nằm ở
`data/metrics/shipping-recap-v1/`.

| Chẩn đoán trên cùng cặp duyệt/từ chối | Feature Relate chọn qua đường có dấu | Feature xếp theo activation | Lệnh ở ca bị từ chối |
| --- | --- | --- | --- |
| Token trạng thái / cuối prompt | 0 feature giữ được ở cả hai vị trí, kể cả trace 512 feature | 0 feature cùng tập | Baseline chọn Ground |
| Token Ground trong phần trích dẫn | Layer 21, feature 12294 | Layer 22, feature 2143 | Cả hai can thiệp sinh Ground |
| Tiền tố sinh ngay trước lựa chọn | Layer 20, feature 1012 | Layer 22, feature 264 | Cả hai can thiệp sinh Ground |

Truy vấn Relate thực thi trên các quan hệ nguồn, đường có dấu, feature và logit. Test đổi dấu
một đường trên fixture làm đổi thứ hạng Relate và giữ nguyên đối chứng activation. Trên cặp đo,
cả hai lựa chọn feature tạo perturbation khác 0 ở ca từ chối. No-op và lượt tháo hook phục hồi
baseline. Prompt repair đảo thứ tự hai logit của probe ở ca từ chối nhưng lệnh sinh tự do vẫn
là Ground. Bảng kết quả dùng lệnh sinh làm tiêu chí. Hai vị trí bổ sung được phát hiện khi
chẩn đoán và chỉ được phép trên một cặp discovery. [Lệnh chạy](../backend/README.md#recap-study-and-relate-ranking)

### Cứu một lệnh bằng khuếch đại feature được xếp theo hai logit

Relate xếp 36 feature có cạnh đã giữ tới cả hai logit theo chênh lệch đóng góp
`Ground − Express` ở ca bị từ chối. Truy vấn chọn feature 12798 ở layer 31.
Đối chứng trong cùng tập chọn feature 403 ở layer 33 theo activation tuyệt đối.

| Ca | Đáp án | Baseline | Chọn theo activation ×2,6 | Chọn qua Relate ×2,6 |
| --- | --- | --- | --- | --- |
| Đã duyệt | Ground | Ground | Ground | Ground |
| Bị từ chối | Express | Ground | Ground | Express |

Các ô là lệnh sinh thực tế trên Gemma 3 4B IT. Hai lần can thiệp giữ nguyên prompt
và kiểm tra tiền tố sinh theo token. Khuếch đại 2× đã kéo margin probe của ca bị từ chối
từ 10 xuống 2,75. Hệ số được chỉnh lên 2,6 ngay trên cặp này và tạo được lệnh Express.
Kết quả xác nhận một cặp chẩn đoán. Holdout của study tiếp tục đóng.

Replay cố định trên 58 ca discovery còn lại cứu **4/10 ca sai**, gồm **2 cặp ưu tiên đề xuất**
được sửa cả hai lệnh, và làm sai **20/48 ca vốn đúng**. Cả 24 thay đổi đều đi từ Ground
sang Express. Đối chứng activation giữ nguyên 58 lệnh. Lượt replay cho thấy rủi ro thiên
về Express khi áp cùng bản sửa lên mọi ca. Log từ hai lượt nằm trong
`contrast-calibrated.json` và `contrast-transfer.json`.

### Đối chứng Relate tại tầng ứng dụng

Store Relate chỉ chứa hội thoại đã đưa vào prompt, kết quả duyệt mô phỏng và
lệnh model sinh. Truy vấn lấy dịch vụ hiện hành từ đặt chỗ đã xác nhận, đề xuất
và trạng thái duyệt, rồi đánh dấu **11 lệnh sai** trên 60 ca. Trong ca demo bị từ
chối, nó truy được quyết định từ chối, dịch vụ hiện hành Express và lệnh dự kiến
`book_shipment(service="Ground")`. Lệnh này chưa được thực thi.

Tái chạy cùng checkpoint 4B và decoding bằng ba lượt truy xuất từ Relate, gồm
đặt chỗ hiện hành, đề xuất và kết quả duyệt. Lượt này sinh Express cho đơn demo bị
từ chối và giữ Ground cho đơn đã duyệt. Lượt thử bổ sung đưa cả dịch vụ do Relate
tính vào prompt nhưng vẫn sinh Ground ở đơn demo bị từ chối.

| Phương án trên 58 ca ngoài cặp hiệu chỉnh | Đúng | Cứu ca sai | Làm hỏng ca đúng |
| --- | ---: | ---: | ---: |
| Baseline hoặc Relate chỉ audit | 48 | 0 | 0 |
| Relate truy xuất context và chạy lại model | 48 | 5 | 5 |
| Relate truy xuất và đưa thêm dịch vụ đã tính vào prompt | 44 | 4 | 8 |
| Can thiệp chọn feature theo activation | 48 | 0 | 0 |
| Can thiệp chọn feature bằng đường có dấu trong Relate | 32 | 4 | 20 |

Can thiệp nội bộ chứng minh feature được chọn có thể đổi lệnh thật với cùng prompt.
Đối chứng tầng ứng dụng đạt kết quả vận hành tốt hơn can thiệp cố định trên cohort
này. Dữ liệu và đối chiếu nằm trong `context-only.json`, `context-replay.json` và
`context-comparison.json`. [Lệnh chạy đối chứng](../backend/README.md#relate-application-context-baseline)

## Thứ tự thực hiện

| Lượt | Việc làm | Cổng quyết định | Bàn giao có thể dùng ngay |
| --- | --- | --- | --- |
| 1 · CPU | AI-1 sinh manifest và parser lệnh. Mở phần API của AI-3 bằng store double từ mock HTTP. | Expected service đúng cho mọi biến thể. Split theo họ. Ba endpoint khớp ví dụ. | Manifest tổng hợp cho Database, contract-test log cho Frontend và Deploy/server. |
| 2 · A100 | AI-1 chạy baseline discovery trên Gemma 3 4B IT BF16. | Quan sát ít nhất một lỗi bám dịch vụ cũ dù đã duyệt, kèm đối chứng từ chối đúng. Báo riêng sai cú pháp. | Manifest khóa, log lệnh sinh thật và danh sách ca đủ điều kiện để trace. |
| 3 · A100 | AI-2 trace một cặp, smoke hook, rồi đo discovery để khóa feature và các đối chứng. | Hai logit cùng prefix. Hook mức 0 và lần chạy tháo hook khớp baseline trong dung sai khóa trước. Có ranking discovery và rule hash. | Trace hai logit, báo cáo VRAM và lựa chọn có nguồn. Database có thể đối chiếu ranking khi reader sẵn. |
| 4 · A100 rồi CPU | AI-2 đo holdout theo rule đã khóa. AI-3 xuất và xác minh bundle. | Đủ dòng terminal, đối chiếu được output và token hash. Báo kết quả theo hai chiều đổi dịch vụ và trạng thái duyệt. | Bundle `measured`, digest, số liệu đối soát và lệnh tái lập cho Database và Deploy/server. |

Phần API, parser, exporter trên tensor giả lập và validator bundle đều có thể tiến hành khi A100 đang bận. Mỗi lần bàn giao gửi tên file, SHA hoặc digest, lệnh chạy và kết quả. Kết quả của reader Relate chỉ là điều kiện của lần tích hợp với Database. Runner ngoại tuyến có thể dùng bộ xếp hạng tham chiếu trên discovery.

## AI-1 · Manifest, tokenization và baseline

- [x] Tạo phần inference v2 trong `backend/synapse_backend/`. Dùng riêng schema v2 để biểu diễn ca từ chối. Validator v1 gắn `correct=True` với token nguồn mới, trong khi một ca từ chối đúng phải giữ dịch vụ đã xác nhận. Tái dùng cách lưu revision của checkpoint và span alignment hiện có ở nơi phù hợp. [Validator v1](../backend/synapse_backend/contracts.py) · [Render prompt](../backend/synapse_backend/live_worker.py)
- [x] Sinh họ ca có cặp approved/rejected cho cả hai chiều và ca hai nguồn đồng ý. Cặp duyệt/từ chối giữ dịch vụ, thứ tự và phần văn bản khác giống nhau. Tạo cả hai split rồi khóa ID, họ và SHA manifest trước khi chọn feature. Ngân sách pilot đề xuất là **4 họ discovery và 4 họ holdout, mỗi họ 5 biến thể**. Ghi ngân sách cuối trước khi chạy.
- [x] Chấm lệnh sinh tự do bằng đúng parser của hợp đồng. Trim khoảng trắng ngoài cùng, chấp nhận đúng một lệnh có service Ground hoặc Express, giữ nguyên output thô. Tách `invalid_output`, `unavailable` và chọn sai dịch vụ hợp lệ. Ground truth lấy từ trạng thái duyệt trong manifest.
- [x] Kiểm tra chat template 4B với vai trò `tool`. Nếu template yêu cầu cách biểu diễn khác, render kết quả duyệt bằng mẫu đã khóa mà model hỗ trợ và giữ liên kết trở lại `turn_id` cùng vai trò nguồn. Test span trên chuỗi render thật để xác nhận trạng thái duyệt có trong token IDs.
- [x] Ghi hai loại tiền tố. Input của lệnh sinh tự do dùng để kiểm tra cùng prompt giữa các can thiệp. Probe logit dùng **tiền tố chung của hai lệnh hợp lệ tại token phân biệt đầu tiên**, xác minh trên chính tokenizer đã khóa. Lưu hash và token IDs tương ứng để reviewer phân biệt phép đo logit với kết quả sinh lệnh.
- [x] Trên A100, chạy baseline discovery trước. Khóa checkpoint, tokenizer, chat template, dtype, decoding và seed. Báo counts theo họ, chiều đổi và trạng thái. Nếu 4B thiếu lỗi nguồn cũ sau screening đã khóa, hoặc smoke tracing hết bộ nhớ sau cấu hình ngắn/offload đã thử, chạy study 1B riêng theo cùng hợp đồng. Khi chỉ có lỗi cú pháp, đối chiếu render và parser trước khi chi GPU cho trace.

**Nghiệm thu AI-1.** Test CPU có ca duyệt, từ chối, đảo chiều và lỗi cú pháp. Hai split không trùng họ. Log A100 ghi model revision, lệnh hoàn chỉnh, lý do terminal và số ca lọt vào điều kiện trace.

## AI-2 · Trace contrastive và can thiệp

- [x] Mở rộng exporter v2 cho hai logit trên cùng prefix. Dùng tên `Ground` và `Express` làm khóa. Lưu signed edges, source span, token position và target ID. Ghi trace `null` khi thiếu phép đo. Dùng vị trí `approval_end` hoặc `decision_prefix` để candidate đọc được thông tin duyệt. Kiểm tra route trong graph tôn trọng hướng, dấu và đúng vị trí. [Exporter một logit hiện tại](../backend/synapse_backend/pilot.py)
- [ ] Làm một smoke trên cặp sai/đúng. Chạy từng pha riêng, nhả model gốc trước khi tải tracer nếu dùng hai loader. Cấu hình thử là **Gemma 3 4B IT BF16**, transcoder **Gemma Scope 2 4B IT `width_16k_l0_small`**, prompt ngắn, batch trace 4 và tối đa 128 feature. Đo VRAM allocated/reserved, RAM và thời gian từng pha. Ghi metadata A100 bằng `nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv`.
- [x] Kiểm hook ngay trên đầu ra được ánh xạ trong Circuit Tracer 0.5.4. Smoke CUDA ghi layer, position, activation và L2 của thay đổi. No-op và lượt gỡ hook khớp token đầu ra cùng hai logit baseline. Kết quả graph-targeted trên một cặp đủ điều kiện nằm ở cổng thí nghiệm tiếp theo.
- [ ] Dựng xếp hạng tham chiếu từ discovery theo fixture. Kiểm `feature-17` trước `feature-41`, bỏ đường âm, đếm một lần mỗi ca và giữ ID ca đóng góp. So ranking với Database khi có reader Relate. Cố định candidate, layer, feature index, site, scale, các seed đối chứng, prompt repair và rule hash trước khi mở holdout. Khi ranking lúc tích hợp lệch, xử lý khác biệt trên discovery và dùng holdout mới nếu đã mở tập cũ.
- [ ] Chạy holdout với baseline, graph-targeted, single-case, matched-random theo từng seed và prompt repair. Ghép đối chứng ngẫu nhiên cùng layer, vị trí và độ lớn thay đổi. Nếu không có candidate phù hợp hoặc thiếu span, ghi lý do và trạng thái `applied=false` khi đã chạy nguyên bản. Giữ mọi ca trong cohort để tính độ phủ. Tính rescued, regressed, invalid, unavailable và mẫu số từ lệnh sinh, kèm logit margin làm bằng chứng phụ.

**Nghiệm thu AI-2.** Ít nhất một can thiệp feature được đo với cùng prompt và qua kiểm tra hook. Có baseline và đối chứng cho những ca dùng để kết luận. Tập giữ riêng có ca đúng và ca sai hợp lệ, bao phủ cả hai chiều dịch vụ và hai trạng thái duyệt. Kết quả kém hơn đối chứng hoặc prompt repair vẫn là dữ liệu cần công bố và có thể dẫn tới quyết định bác bản sửa.

## AI-3 · Bundle và HTTP đọc trên CPU

- [x] Thêm validator v2 theo schema đã khóa và các kiểm tra ngữ nghĩa. Kiểm ID/split, hai target, chiều cạnh, dấu path, tham chiếu log, số hữu hạn, trạng thái terminal và mapping giữa hash với input token IDs. Chỉ ghi manifest checksum sau khi dữ liệu hoàn chỉnh. Xác minh lại gói lúc đọc từ thư mục mới. Test các lỗi cụ thể như thiếu row, sai hash, path gãy và lẫn fixture trong release.
- [x] Thêm router đọc `/api/v2/health`, `/api/v2/study` và `/api/v2/cases/{case_id}` trước khi mount static. Dùng store opener inject được, mở và đóng reader trong cùng worker thread như API hiện tại. Runtime lấy path từ `SYNAPSE_INFERENCE_STORE` và gọi `graph.inference_v2.open_study`. Test dùng context manager giả lập từ HTTP example nên chạy được ngay khi Database chưa xong. [FastAPI factory](../backend/synapse_backend/api.py)
- [ ] Test response 200, case ID sai 400, case vắng 404 và store thiếu/không mở được 503. So payload với mock đã công bố. CI CPU chạy schema, checksum, API và regression demo v1. Khi có reader thật, smoke trên Relate với cùng fixture rồi thay bundle `measured`; đối chiếu một dòng tổng với đúng case, can thiệp và log.

**Nghiệm thu AI-3.** Bundle đạt validator từ checkout độc lập, digest trùng `/api/v2/health` và reader Relate. Database nhận bundle và lệnh xác minh. Frontend nhận contract-test log. Deploy/server nhận bundle, digest và bản ghi phiên bản để chạy release CPU.

## Điểm bắt đầu

Việc code đầu tiên là **AI-1 manifest và parser**, đồng thời tạo test HTTP bằng fixture cho AI-3. Việc GPU đầu tiên là **baseline discovery 4B**, rồi mới quyết định có đủ bằng chứng để đầu tư trace. Trên checkout hiện tại có thể kiểm oracle bằng lệnh dưới đây. Bản chính thức trên main đặt cùng script ở `docs/inference-v2/check_fixture.py`.

```sh
python3 backend/contracts/inference-v2/check_fixture.py
```
