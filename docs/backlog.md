# Product Backlog — Safe AI Coding Assistant Pipeline

## Project Goal
Xây dựng CLI pipeline an toàn, kiểm chứng được, hỗ trợ 3 tác vụ coding (`debug`, `review`, `generate`), so sánh ≥ 2 LLM API (`Gemini` vs `Groq`), và tự động sinh toàn bộ báo cáo evidence trong `reports/`.

## User Stories & Acceptance Criteria

| Step | Session | User Story | Acceptance Criteria |
| :--- | :--- | :--- | :--- |
| 0 | Foundation | Là intern, mình cần backlog rõ ràng để chia việc song song tránh conflict. | Có hợp đồng hàm, JSON schema và phân công branch rõ ràng. |
| 1 | S1 | Là pipeline, mình cần kiểm tra task, input rỗng và giới hạn độ dài/token trước khi xử lý. | `guard.py` chỉ cho phép `debug/review/generate`, từ chối input rỗng hoặc vượt `max_chars=8000` (`est_tokens = ceil(chars/4)`). |
| 2 | S3–S4 | Là hệ thống bảo mật, mình cần phân loại và che PII hoặc chặn secret trước khi gọi LLM. | `redact.py` pass 10 mẫu `M01–M10` (`safe`/`redacted`/`blocked`); `blocked` dừng pipeline ngay và không lộ secret gốc. |
| 3–4 | S7–S8 | Là dev, mình cần thư viện prompt chuẩn R/C/T có version và bản `before` để tái sử dụng & so sánh. | `prompts/library.json` có 3 template (`debug`/`review`/`generate`) kèm `before`, `v1`, `v2` và delimiter `<input>`. |
| 5 | S2 | Là hệ thống, mình cần gọi và so sánh ≥ 2 model qua cùng 1 interface. | `model_runner.py` hỗ trợ Gemini (`google-genai`) & Groq (`groq`), trả cùng format + `latency_ms`/`tokens`, đọc key từ `.env`. |
| 6 | S9 | Là pipeline, mình cần validate đầu ra JSON nghiêm ngặt và retry có giới hạn. | `validator.py` bắt đủ 4 lỗi (`syntax`, `missing_field`, `enum`, `length`), chặn extra keys, retry tối đa 2 lần rồi `Reject`. |
| 7 | S5–S6 | Là QA gate, mình cần kiểm tra cú pháp (`ast.parse`) và logic nghiệp vụ Discount oracle. | `discount_oracle.py` pass đủ 7 mốc (`999.999`, `1tr`, `5tr`, `10tr`, `holiday`, `cap 18%`, `âm`); `qa.py` gán nhãn `Accept/Fix/Reject`. |
| 8 | S3 | Là người đánh giá, mình cần audit log và báo cáo tự sinh không viết tay. | `audit.py` ghi `reports/audit_log.jsonl` (whitelist 19 key) và tự sinh 5 file JSON trong `reports/`. |
