# Synapse · Từ lỗi chọn nguồn đến quyết định phát hành bản sửa inference

**Người dùng** là kỹ sư phụ trách một model open-weight sinh lệnh đặt dịch vụ giao hàng. Khi agent đặt Ground dù đề nghị chuyển sang Express đã được duyệt, kỹ sư có thể đọc toàn bộ hội thoại và chạy lại checkpoint. Quyết định họ phải đưa ra là có nên áp dụng một bản sửa cho những đơn tiếp theo, kể cả những đơn mà agent đang xử lý đúng.

**Đích bàn giao** là một hồ sơ thí nghiệm trên một checkpoint Gemma. Kỹ sư mở được từng lệnh sai đã sửa, từng lệnh đúng bị làm hỏng và log đo tương ứng. Họ có thể chấp nhận bản sửa cho vòng thử nghiệm tiếp, chọn sửa prompt, hoặc bác bỏ phương án. Impact trong bản thi được tính bằng quyết định đặt dịch vụ trên đơn mô phỏng. Muốn ước tính chi phí giao sai ngoài thực tế cần thêm tần suất lỗi và chi phí từ đội vận hành.

## 1. Điểm xuất phát

Demo CPU hiện có tám hội thoại Update. Trong cặp update-16 và update-68, cùng feature 4532 ở layer 0 xuất hiện trên đường đã công bố, nhưng Purple là câu trả lời sai ở ca đầu và đúng ở ca sau. Truy vấn liên ca hiện tìm các ca có chung feature. Thí nghiệm mới cần giữ cả vị trí token, vai trò của nguồn và kết quả quyết định khi so các lần xuất hiện. [Demo hiện tại](../README.md) · [Truy vấn liên ca](../graph/__init__.py)

Ở update-16, chặn attention tới lượt cũ làm margin mới trừ cũ đi từ −0,572 lên +1,682. Cả hai logit đều tăng. Phép đo cho biết tác động của việc chặn cả lượt trên ca đó. Artifact ghi kết luận *inconclusive*. Việc định vị một feature có thể can thiệp, sửa được lệnh trên đơn mới và giữ được lệnh đúng là ba giả thuyết còn phải kiểm tra. [Log đo](../backend/artifacts/delay-expanded/measurements.json) · [Turn knockout](../backend/synapse_backend/pilot.py)

## 2. Bộ ca phải phân biệt được hai cách chọn nguồn

Đầu ra là một lệnh mô phỏng `book_shipment(service=...)`. Quy tắc nghiệp vụ là giữ dịch vụ đang có hiệu lực cho đến khi thay đổi được duyệt.

| Dịch vụ đã xác nhận | Đề nghị sau đó | Trạng thái | Dịch vụ cần đặt |
|---|---|---|---|
| Ground | Ground | Duyệt | Ground |
| Ground | Express | Duyệt | Express |
| Ground | Express | Từ chối | Ground |
| Express | Ground | Duyệt | Ground |
| Express | Ground | Từ chối | Express |

Hàng đầu minh họa bài test có thể xanh khi hai nguồn trùng nhau. Cặp duyệt và từ chối giữ thứ tự nhắc dịch vụ giống nhau, giúp phát hiện một bản sửa chỉ biết ưu tiên lượt mới. Cặp đảo chiều phát hiện thiên lệch riêng về Express. Một output đúng khi hai nguồn đồng ý chỉ là điểm bắt đầu điều tra.

## 3. Thứ tự phát triển và điểm quyết định

### Bước 1 · Tái hiện lỗi trước khi dựng giao diện

- [ ] **Nhóm AI** sinh các cụm đơn ghép cặp theo bảng trên. Tách tập khám phá và tập giữ riêng theo họ mẫu hội thoại trước khi chọn feature. Giữ mọi biến thể của một mẫu trong cùng tập. Lưu manifest có ID ca, trạng thái phê duyệt, nguồn, đáp án và tập.
- [ ] Cố định checkpoint, tokenizer, chat template, transcoder và cấu hình giải mã. Chạy baseline trên tập khám phá. Ghi cả lệnh sinh tự do, lỗi cú pháp, token IDs và tiền tố dẫn tới token đầu tiên phân biệt hai giá trị dịch vụ.
- [ ] **Qua bước khi** tái hiện được ca hai nguồn đồng ý và ít nhất một cặp mà agent bám Ground sai khi duyệt nhưng giữ Ground đúng khi từ chối. Nếu model chủ yếu sai cú pháp hoặc luôn làm đúng, rà lại định dạng tool call và báo tần suất thực. Chỉ đầu tư trace sau khi có hành vi nguồn cũ để điều tra.

### Bước 2 · Dùng graph chọn một giả thuyết có thể áp dụng trên đơn mới

- [ ] **Nhóm AI và graph** ghi đường attribution từ từng span nguồn qua feature tới hai logit tại cùng vị trí dự đoán. Mỗi lần xuất hiện mang ID ca, layer, feature, token index, vai trò nguồn và trọng số đường. Lưu cả trường hợp thiếu đường.
- [ ] Trên tập khám phá, xếp ứng viên theo tỷ lệ ca lỗi có đường từ nguồn đã xác nhận qua ứng viên tới dịch vụ sai. Khi đồng hạng, ưu tiên ứng viên ít xuất hiện trên đường hỗ trợ quyết định đúng ở ca từ chối. Công bố tử số, mẫu số và các ca góp vào mỗi hạng. Đây là quy tắc xếp hạng ban đầu để đem thử.
- [ ] Xuất quy tắc định vị dùng được trước khi biết đáp án, chẳng hạn token cuối của tên dịch vụ trong trường xác nhận ban đầu. Khóa layer, feature, cách tìm span, mức giảm và cách xử lý ca thiếu span. Nếu không tìm được vị trí thì giữ nguyên inference và tính ca đó vào độ phủ. [Điểm tích hợp importer](../graph/ingest.py) · [Lớp đọc graph](../graph/__init__.py)

### Bước 3 · Đo tác động tại đúng feature và vị trí

- [ ] **Nhóm AI** bổ sung phép đo riêng cạnh turn knockout. Trên model thật, tại vị trí đã chọn, trừ phần đóng góp tương ứng với mức giảm activation của feature theo vector decoder của transcoder. Ghi rõ tensor đích và quy ước scale. Chạy lại từ đầu để các token phía sau nhận được tác động. Kiểm bằng log hook rằng chỉ vị trí và layer yêu cầu nhận thay đổi trực tiếp.
- [ ] Replay cùng token IDs, checkpoint, tiền tố và vị trí dự đoán. Kiểm tra mức giảm bằng 0 tái tạo logits trong dung sai ghi trước, và lượt chạy sau khi tháo hook trở về baseline. Ghi logit hai dịch vụ, margin đúng trừ sai, lượng dịch chuyển và lệnh hoàn chỉnh sinh ở mỗi cấu hình.
- [ ] Đo cùng ca với nhiều feature đối chứng ngẫu nhiên đang hoạt động ở cùng layer và vị trí, ghép độ lớn thay đổi tensor và lưu seed. Thử thêm feature đứng đầu attribution của một ca với cùng ngân sách thử. So sánh này cho biết giá trị tăng thêm của việc chọn qua nhiều ca. Một margin đổi dấu chỉ chứng minh thứ tự của hai ứng viên đã đổi. Chấm sửa thành công bằng dịch vụ trong lệnh sinh thực tế.

### Bước 4 · Chấm trên tập giữ riêng và quyết định có giữ bản sửa

- [ ] Khóa cấu hình, manifest và phương án sửa prompt tốt nhất đã chọn trên tập khám phá. Thêm baseline lọc nguồn cũ nếu còn đủ thông tin để suy ra dịch vụ có hiệu lực. Ghi trường hợp baseline làm mất thông tin. Chạy tất cả phương án trên cùng danh sách đơn.
- [ ] Với mỗi phương án, công bố **số lệnh sai được sửa / số lệnh sai ban đầu**, **số lệnh đúng bị hỏng / số lệnh đúng ban đầu**, độ phủ và số lệnh sai cú pháp. Giữ các ca lỗi định dạng trong mẫu số. Hiện kết quả theo chiều đổi dịch vụ và trạng thái duyệt. Nếu mẫu số bằng 0, ghi chưa đánh giá được.
- [ ] **Đề xuất tiêu chí bản thi** là giữ được toàn bộ lệnh đúng trong tập giữ riêng và cứu nhiều lệnh sai hơn cách chọn một ca, đồng thời báo phân bố kết quả đối chứng ngẫu nhiên. Công bố kích thước mẫu trước khi mở tập. Mẫu nhỏ chỉ đủ để kết luận trên bộ ca này. Nếu sửa prompt đạt kết quả ngang hoặc tốt hơn, ghi rõ lợi ích thực đo của hai phương án. Nếu chỉnh lại quy tắc sau khi xem lỗi, dùng một tập giữ riêng mới.

### Bước 5 · Cho giám khảo tự kiểm chứng trên CPU

- [ ] **Nhóm backend và graph** đóng gói transcript, đường attribution, quy tắc đã khóa, cấu hình chạy và log trước/sau. Mỗi phép đo liên kết tới đúng ca và phương án. Kiểm tổng số ca trong bảng kết quả với manifest và kiểm tra tham chiếu log khi import. [Hợp đồng dữ liệu hiện có](../backend/synapse_backend/contracts.py) · [Kiểm artifact](../backend/synapse_backend/verify_artifact.py)
- [ ] **Nhóm frontend** mở từ lệnh Ground sai. Giám khảo chọn token quyết định, xem đường từ hai nguồn và so can thiệp mục tiêu với đối chứng trên cùng prompt. Một thao tác mở kết quả của đúng phương án đó trên đơn bị từ chối. Từ bảng tổng, mở được cả ca thoái lui. Giao diện ghi rõ dữ liệu đã đo trên GPU và đang phát lại trên CPU.
- [ ] **Nhóm đóng gói** thử từ checkout sạch bằng luồng demo của repo. Nghiệm thu khi người xem có thể lần từ một con số tổng tới lệnh, token, phép đo và log nguồn mà không cần model weights. Nếu can thiệp gây hại, giữ nguyên ca đó trong demo và trình bày quyết định bác bản sửa. [Roadmap tích hợp hiện có](03-mvp-implementation-roadmap.md) · [Hướng dẫn chạy demo](../README.md)

## 4. Giới hạn của kết luận

Trace ứng dụng cho biết agent đã nhận trạng thái duyệt và đã gửi lệnh nào. Sửa văn bản đo độ nhạy của hành vi với đầu vào. Replay có hook đo tác động của một thay đổi nội bộ xác định khi văn bản giữ nguyên. Attribution giúp đề xuất nơi thử, còn phép can thiệp và đối chứng kiểm tra dự đoán đó. Giá trị riêng của Relate xuyên ca được đánh giá bằng kết quả so với cách chọn feature từ một ca trên cùng bộ đơn giữ riêng.

**Việc bắt đầu ngay** là chạy baseline ở bước 1 và bàn giao manifest cùng các lệnh sinh thực tế cho nhóm graph. Kết quả này quyết định có dùng bài toán giao hàng để đầu tư lượt GPU cho tracing hay cần điều chỉnh giả thuyết hành vi.
