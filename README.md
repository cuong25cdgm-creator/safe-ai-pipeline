# Safe AI Coding Assistant Pipeline

CLI pipeline an toàn cho 3 tác vụ coding (`debug`, `review`, `generate`), so sánh **Gemini** (`google-genai`) và **Groq** (`groq`), kiểm duyệt đầu ra bằng **JSON Schema + `ast.parse` + Discount Test Oracle**, và tự động sinh toàn bộ báo cáo evidence trong `reports/`.

> **Bảo mật:** Chỉ dùng **mock data** (`samples/s4_samples.json`). Không commit API key hay file `.env` lên repository.

---

## Kiến trúc Pipeline (Mapping Session 1–9)

```mermaid
flowchart LR
    CLI["CLI Input\n(debug / review / generate)"] --> S1["1. Guard (S1)\nsrc/guard.py"]
    S1 --> S2["2. Classify & Redact (S3–S4)\nsrc/redact.py"]
    S2 -->|blocked| STOP["STOP (no LLM call)\nReject + Log"]
    S2 -->|safe / redacted| S34["3–4. Prompt Builder & Library (S7–S8)\nsrc/prompt_builder.py + prompts/library.json"]
    S34 --> S5["5. Model Runner (S2)\nGemini vs Groq"]
    S5 --> S6["6. JSON Validator + Retry ≤2 (S9)\nsrc/validator.py + schemas/output.schema.json"]
    S6 --> S7["7. QA/QC Gate (S5–S6)\nast.parse + discount_oracle.py"]
    S7 --> S8["8. Audit & Reports (S3)\nsrc/audit.py → reports/"]
    STOP --> S8
```

---

## Cấu trúc Repository

```text
safe-ai/
├── .env.example                 # Mẫu biến môi trường (copy sang .env để chạy thật)
├── .gitignore
├── pytest.ini                   # Cho phép chạy thẳng `pytest`
├── requirements.txt
├── main.py                      # CLI entrypoint (--mode all | demo | single)
├── docs/backlog.md              # Step 0: User stories & acceptance criteria
├── prompts/library.json         # 3 template (debug/review/generate): before, v1, v2
├── schemas/output.schema.json   # JSON Schema chuẩn (5 field, enum, length, no extra keys)
├── samples/s4_samples.json      # 10 mock samples S4 (M01–M10: safe/redacted/blocked)
├── src/
│   ├── guard.py                 # Step 1 (S1): task, empty, max_chars/est_tokens
│   ├── redact.py                # Step 2 (S3–S4): classify & redact/block PII/secrets
│   ├── prompt_builder.py        # Step 3–4 (S7–S8): ghép R/C/T + <input> delimiter
│   ├── model_runner.py          # Step 5 (S2): adapter Gemini & Groq
│   ├── validator.py             # Step 6 (S9): validate 4 lỗi JSON + retry tối đa 2 lần
│   ├── discount_oracle.py       # Step 7 (S5): oracle bài Discount (TC01–TC10)
│   ├── qa.py                    # Step 7 (S5–S6): ast.parse + Discount oracle → Accept/Fix/Reject
│   └── audit.py                 # Step 8 (S3): ghi audit_log.jsonl & xuất 5 file JSON
├── tests/
│   ├── test_steps_1_5_6_7.py    # Unit tests (Steps 1, 5, 6, 7)
│   └── test_steps_2_3_4_8.py    # Unit tests (Steps 2, 3, 4, 8)
└── reports/                     # Evidence do pipeline tự sinh (KHÔNG viết tay)
```

---

## Cài đặt & Chạy nhanh (`clone → run → test`)

```powershell
# 1. Cài môi trường & thư viện
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Cấu hình API key (tạo file .env local, KHÔNG commit)
copy .env.example .env
# Điền GEMINI_API_KEY và GROQ_API_KEY vào .env

# 3. Chạy toàn bộ test offline (không tốn quota API)
pytest -v

# 4. Chạy trọn luồng end-to-end & tự sinh toàn bộ reports/
python main.py --mode all

# 5. Demo nhanh 3 kịch bản: safe (M01) / redacted (M04) / blocked (M08)
python main.py --mode demo --provider gemini

# 6. Chạy lẻ 1 yêu cầu tùy ý
python main.py --mode single --task debug --provider groq --input "def f(a): return 1/a"
```

---

## Evidence tự sinh trong `reports/`

Khi chạy `python main.py --mode all`, pipeline tự động sinh đủ 6 file:
- `audit_log.jsonl`: nhật ký từng run (whitelist 19 key, **không lưu secret/raw input**).
- `redaction_report.json`: thống kê 10 mẫu S4 (`safe`/`redacted`/`blocked`) và xác nhận `blocked` không gọi LLM.
- `model_comparison.json`: so sánh Gemini vs Groq (`avg_latency_ms`, tokens, `json_valid_rate`, `Accept/Fix/Reject`).
- `qa_report.json`: tỷ lệ `syntax_ok`, `logic_ok`, `Accept/Fix/Reject`, độ phủ nhãn QA/QC.
- `json_validation_report.json`: tỷ lệ hợp lệ, phân loại 4 lỗi (`syntax`, `missing_field`, `enum`, `length`), thống kê `retry_count`.
- `prompt_before_after.json`: so sánh bản `before` yếu và `v1` chuẩn R/C/T.

---

## AI Attribution (Session 3 — Transparency & Deployment Diligence)

| Công cụ AI | Mục đích sử dụng | Phần AI hỗ trợ | Phần nhóm thực hiện / kiểm chứng |
| :--- | :--- | :--- | :--- |
| **Antigravity (AI Coding Assistant)** | Hỗ trợ triển khai & review nhanh pipeline MVP theo hợp đồng đã chốt. | Gợi ý khung code các module `guard.py`, `model_runner.py`, `validator.py`, `discount_oracle.py`, `qa.py`, `audit.py`, `main.py`, `output.schema.json`, unit tests và tài liệu `README.md`/`backlog.md`. | Thiết kế kiến trúc & hợp đồng 8 bước, quản lý branch/PR GitHub, chọn bộ 10 mẫu S4 (`M01–M10`), review bảo mật (`.env`, whitelist log, chặn secret), kiểm thử `pytest` và chạy sinh `reports/` thực tế. |
| **Gemini API (`gemini-3.5-flash-lite`) & Groq API (`openai/gpt-oss-120b`)** | 2 mô hình được gọi trong runtime để benchmark & so sánh đầu ra. | Sinh phản hồi JSON cho các tác vụ `debug`/`review`/`generate`. | Kiểm duyệt tự động bằng JSON Schema, `ast.parse`, Discount Oracle và gán nhãn `Accept/Fix/Reject`. |
