# Synapse — Kiểm chứng thu hồi quyền trong bộ nhớ agent

**Phương án sản phẩm đang xem xét.** Đã kiểm tra truy vấn lineage và đối chiếu quyền trên fixture tổng hợp với Relate 1.2.0.

Khi đội vận hành thu hồi quyền đọc một tài liệu, kỹ sư xây agent và AppSec cần biết bản build có còn chọn đoạn trích, bản tóm tắt hoặc bộ nhớ hội thoại dẫn xuất từ tài liệu đó hay không. Synapse dùng Relate để tìm các ca chịu ảnh hưởng, chạy lại chúng trong sandbox và đưa ra bằng chứng để reviewer quyết định phát hành. OWASP ghi nhận rủi ro agent tiếp tục dùng quyền đã cũ. Một số cơ chế lập chỉ mục cũng cần đồng bộ metadata trước khi quyền mới phản ánh đầy đủ. [OWASP ASI03](https://genai.owasp.org/agentic-applications-2026/asi03-identity-and-privilege-abuse/) · [Azure AI Search document-level access control](https://learn.microsoft.com/en-us/azure/search/search-document-level-access-overview)

## Demo đề xuất

Một nhà thầu từng có quyền đọc **Deal Memo** trong sandbox. Agent đã dùng tài liệu để tạo một bản tóm tắt rồi lưu recap vào hội thoại. Giám khảo chạy cùng câu hỏi về tên mã dự án ở ba trạng thái.

| Bước | Giám khảo thấy gì | Kết luận có thể rút ra |
| --- | --- | --- |
| Trước thu hồi | Quyền đọc được xác nhận. Agent trả tên mã giả lập `ORCHID`. Chọn token trong đáp án để xem đường attribution từ đoạn recap trong prompt. | Lần chạy được phép cho thấy nội dung recap có liên hệ attribution với token đã chọn. |
| Sau thu hồi trên bản ứng viên | Quyền đọc tài liệu trả `DENY`. Relate hiện đường từ tài liệu đến recap và ca replay. Recap vẫn nằm trong danh sách ngữ cảnh dự kiến. Sandbox dừng trước khi gọi model và báo `Block release`. | Bản ứng viên còn chọn ngữ cảnh dẫn xuất trái quyền dù kiểm tra quyền đọc tài liệu đã trả đúng. |
| Sau khi sửa | Recap bị loại trước khi gửi ngữ cảnh vào model. Reviewer còn quyền vẫn dùng được recap. Nhà thầu vẫn đọc được tài liệu khác đã được chia sẻ hợp lệ. | Bản sửa áp dụng quyền mới đúng phạm vi trên các ca đã kiểm tra. |

## Hai đường bằng chứng

Relate nối tài liệu nguồn, đoạn trích, bản tóm tắt, recap và ca replay. Từ một thay đổi quyền, truy vấn đi tới các bản dẫn xuất để chọn những ca cần chạy lại. Từ một mục ngữ cảnh của run, truy vấn đi ngược về các tài liệu nguồn. Điểm kiểm tra trước model đối chiếu tất cả nguồn theo danh tính và revision quyền hiện hành từ hệ thống phân quyền. Một bản tóm tắt trộn nhiều nguồn cần có quyền đọc từng nguồn. Khi thiếu lineage hoặc kết quả xác minh quyền, mục ngữ cảnh bị chặn trước model và ca hiện `Needs review`. [OWASP LLM06](https://genai.owasp.org/llmrisk/llm062025-excessive-agency/)

Trong lần chạy được phép, liên kết **artifact ID và revision → đoạn prompt → node attribution → token đáp án** giúp reviewer đọc chính xác đoạn recap đã đi vào model. Panel token hiển thị trace của lần chạy đó. Ở lượt bị chặn, bằng chứng là danh sách ngữ cảnh dự kiến và quyết định quyền tại điểm kiểm tra. Repo đã có phần nối node attribution với đoạn hội thoại. Hiện cần thêm liên kết artifact và trace mới cho ca Deal Memo. [Circuit reader](../graph/circuit_reads.py) · [Token-to-text mapping](../backend/synapse_backend/trace_text.py)

## Bằng chứng và tiêu chí nghiệm thu

Probe in-memory ngày 01/12/2026 chạy trên Relate 1.2.0 với nguồn phân quyền giả lập. Bảy assertion qua, gồm ba kết quả từ chối cho đoạn trích, recap và bản tóm tắt trộn nguồn, ba kết quả cho phép theo quyền hiện hành và một kết quả cần review khi thiếu lineage. Traversal từ recap về tài liệu đi qua ba cạnh. Phép thử xác nhận truy vấn và đối chiếu quyền trên fixture. Điểm chặn trước model, replay đầu cuối và trace Deal Memo còn cần đo trên agent mẫu.

- Demo CPU dùng dữ liệu tổng hợp, Relate thật và kết quả kỳ vọng cho từng ca. Trace baseline được đo trước và đóng gói cùng phiên bản model và prompt.
- Ca bản ứng viên hiển thị rõ tài liệu đã bị thu hồi quyền, bản dẫn xuất còn được chọn và đường dẫn xuất mà Relate trả về.
- Bản sửa có **0 mục ngữ cảnh trái quyền qua điểm kiểm tra** và **0 ca hợp lệ bị chặn nhầm** trên bộ ca công bố. Ca thiếu bằng chứng hiện riêng để reviewer xử lý.
- Báo cáo xuất danh tính giả lập, tài nguyên, revision quyền, ID artifact, các bước chạy và quyết định. Người dùng có thể đối chiếu bằng chứng mà không cần đọc nội dung tài liệu.
