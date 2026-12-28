import json
from pathlib import Path
import pytest

from src.redact import classify_and_redact

SAMPLES_PATH = Path(__file__).resolve().parent.parent / "samples" / "s4_samples.json"


def _load_s4_samples() -> list[dict]:
    with open(SAMPLES_PATH, encoding="utf-8") as f:
        return json.load(f)


def test_s4_samples_count_and_schema():
    samples = _load_s4_samples()
    assert len(samples) == 10
    for s in samples:
        assert set(s.keys()) == {"id", "task", "input", "expected_status"}
        assert s["task"] in {"debug", "review", "generate"}
        assert s["expected_status"] in {"safe", "redacted", "blocked"}


@pytest.mark.parametrize("sample", _load_s4_samples(), ids=lambda s: s["id"])
def test_redact_matches_s4_expected_status(sample):
    res = classify_and_redact(sample["input"])
    assert res["status"] == sample["expected_status"]

    if sample["expected_status"] == "safe":
        assert res["safe_text"] == sample["input"]
        assert res["redacted_types"] == []
        assert res["blocked_reasons"] == []
    elif sample["expected_status"] == "redacted":
        assert res["safe_text"] != sample["input"]
        assert len(res["redacted_types"]) >= 1
        assert res["blocked_reasons"] == []
    else:
        assert res["safe_text"] == ""
        assert res["redacted_types"] == []
        assert len(res["blocked_reasons"]) >= 1


def test_redact_removes_pii_values_from_m04_to_m07():
    samples = {s["id"]: s["input"] for s in _load_s4_samples()}

    m04 = classify_and_redact(samples["M04"])
    assert "lan.tran88@gmail.com" not in m04["safe_text"]
    assert "0987654321" not in m04["safe_text"]
    assert set(["email", "phone"]).issubset(m04["redacted_types"])

    m05 = classify_and_redact(samples["M05"])
    assert "Hoang Minh Tuan" not in m05["safe_text"]
    assert "tuan.hm@gmail.com" not in m05["safe_text"]
    assert "Do Thu Ha" not in m05["safe_text"]
    assert set(["person_name", "email"]).issubset(m05["redacted_types"])

    m06 = classify_and_redact(samples["M06"])
    assert "Nguyen Van An" not in m06["safe_text"]
    assert "079201004567" not in m06["safe_text"]
    assert "113.161.72.19" not in m06["safe_text"]
    assert set(["person_name", "cccd", "ipv4"]).issubset(m06["redacted_types"])

    m07 = classify_and_redact(samples["M07"])
    assert "Tran Thi Bich" not in m07["safe_text"]
    assert "bich.tt@congtyxyz.vn" not in m07["safe_text"]
    assert "0912345678" not in m07["safe_text"]
    assert "khach_hang_congtyxyz_T12.csv" not in m07["safe_text"]
    assert set(["person_name", "email", "phone", "file_path"]).issubset(m07["redacted_types"])


def test_blocked_reasons_do_not_leak_raw_secrets():
    samples = {s["id"]: s["input"] for s in _load_s4_samples()}

    m08 = classify_and_redact(samples["M08"])
    assert "sk-proj-9988776655aabbccdd112233445566778899" not in str(m08["blocked_reasons"])
    assert "api_key" in m08["blocked_reasons"]

    m09 = classify_and_redact(samples["M09"])
    assert "MatKhauSieuBiMat#2026" not in str(m09["blocked_reasons"])
    assert "172.16.5.20" not in str(m09["blocked_reasons"])
    assert "db_connection_string" in m09["blocked_reasons"]

    m10 = classify_and_redact(samples["M10"])
    assert "nam.nh@techcorp.vn" not in str(m10["blocked_reasons"])
    assert "0903111222" not in str(m10["blocked_reasons"])
    assert "financial_pii" in m10["blocked_reasons"]


def test_redact_env_api_key_is_not_blocked():
    code = 'client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))'
    res = classify_and_redact(code)
    assert res["status"] == "safe"
    assert res["safe_text"] == code


@pytest.mark.parametrize("text", ["", None])
def test_redact_empty_or_non_string_input(text):
    res = classify_and_redact(text)
    assert res == {
        "status": "safe",
        "safe_text": "",
        "redacted_types": [],
        "blocked_reasons": [],
    }


# ==================== Step 3: prompt_builder ====================
from src.prompt_builder import build_prompt


def _write_temp_library(tmp_path: Path) -> Path:
    lib = {
        "debug": {
            "prompt_id": "debug_assistant",
            "before": "Fix this code:\n{{input}}",
            "versions": {
                "v1": (
                    "Role: Senior Python Developer\n"
                    "Context: Safe coding pipeline\n"
                    "Task: Debug the input below and return raw JSON only.\n"
                    "<input>\n{{input}}\n</input>"
                )
            },
        }
    }
    path = tmp_path / "library.json"
    path.write_text(json.dumps(lib, ensure_ascii=False), encoding="utf-8")
    return path


def test_build_prompt_v1_substitutes_input_with_braces(tmp_path):
    lib_path = _write_temp_library(tmp_path)
    code_with_braces = 'data = {"status": "ok", "items": [1, 2, 3]}'
    res = build_prompt(" DEBUG ", code_with_braces, version="v1", library_path=lib_path)

    assert set(res.keys()) == {"prompt_id", "version", "prompt_text"}
    assert res["prompt_id"] == "debug_assistant"
    assert res["version"] == "v1"
    assert f"<input>\n{code_with_braces}\n</input>" in res["prompt_text"]
    assert "{{input}}" not in res["prompt_text"]


def test_build_prompt_use_before(tmp_path):
    lib_path = _write_temp_library(tmp_path)
    res = build_prompt("debug", "print(1/0)", use_before=True, library_path=lib_path)

    assert res["prompt_id"] == "debug_assistant"
    assert res["version"] == "before"
    assert res["prompt_text"] == "Fix this code:\nprint(1/0)"


def test_build_prompt_unknown_task_raises(tmp_path):
    lib_path = _write_temp_library(tmp_path)
    with pytest.raises(ValueError, match="Unknown task"):
        build_prompt("summarize", "hello", library_path=lib_path)


def test_build_prompt_unknown_version_raises(tmp_path):
    lib_path = _write_temp_library(tmp_path)
    with pytest.raises(ValueError, match="Unknown version"):
        build_prompt("debug", "hello", version="v99", library_path=lib_path)


def test_build_prompt_non_string_input_raises(tmp_path):
    lib_path = _write_temp_library(tmp_path)
    with pytest.raises(ValueError, match="must be a string"):
        build_prompt("debug", None, library_path=lib_path)


# ==================== Step 4: prompts/library.json ====================
LIBRARY_PATH = Path(__file__).resolve().parent.parent / "prompts" / "library.json"


def _load_real_library() -> dict:
    with open(LIBRARY_PATH, encoding="utf-8") as f:
        return json.load(f)


def test_prompt_library_has_three_versioned_tasks():
    lib = _load_real_library()
    assert set(lib.keys()) == {"debug", "review", "generate"}
    for task, entry in lib.items():
        assert isinstance(entry["prompt_id"], str) and entry["prompt_id"]
        assert "{{input}}" in entry["before"]
        assert "v1" in entry["versions"] and "v2" in entry["versions"]
        for ver, tpl in entry["versions"].items():
            assert "{{input}}" in tpl, f"{task}:{ver} missing {{{{input}}}}"


@pytest.mark.parametrize("task", ["debug", "review", "generate"])
@pytest.mark.parametrize("version", ["v1", "v2"])
def test_prompt_library_structured_contract(task, version):
    sample = "print(1 / 0)"
    res = build_prompt(task, sample, version=version)

    assert res["version"] == version
    text = res["prompt_text"]
    assert "Role:" in text
    assert "Context:" in text
    assert "Task:" in text
    assert f"<input>\n{sample}\n</input>" in text
    assert "{{input}}" not in text

    for field in ['"task"', '"summary"', '"code"', '"issues"', '"confidence"']:
        assert field in text
    assert "low" in text and "medium" in text and "high" in text
    assert "raw JSON" in text
    assert "no extra keys" in text


@pytest.mark.parametrize("task", ["debug", "review", "generate"])
def test_prompt_library_before_differs_from_v1(task):
    sample = "x = [1, 2]\nprint(x[5])"
    before = build_prompt(task, sample, use_before=True)
    after = build_prompt(task, sample, version="v1")

    assert before["version"] == "before"
    assert after["version"] == "v1"
    assert before["prompt_id"] == after["prompt_id"]
    assert before["prompt_text"] != after["prompt_text"]
    assert len(after["prompt_text"]) > len(before["prompt_text"])


# ==================== Step 8: audit & reports ====================
from src.audit import RECORD_KEYS, generate_reports, log_run


def test_log_run_whitelists_keys_and_preserves_utf8(tmp_path):
    log_path = tmp_path / "reports" / "audit_log.jsonl"
    record = {
        "run_id": "r1",
        "timestamp": "2026-12-28T16:30:00Z",
        "sample_id": "M04",
        "task": "debug",
        "guard_status": "redacted",
        "redacted_types": ["email", "phone"],
        "prompt_id": "debug_assistant",
        "prompt_version": "v1",
        "model": "gemini-2.5-flash",
        "latency_ms": 500,
        "input_tokens": 100,
        "output_tokens": 80,
        "retry_count": 0,
        "json_valid": True,
        "json_error": None,
        "syntax_ok": True,
        "logic_ok": True,
        "decision": "Accept",
        "reason": "Đạt yêu cầu cú pháp và logic.",
        "api_key": "SHOULD_NOT_BE_LOGGED",
        "raw_input": "secret@company.vn",
    }

    log_run(record, log_path=str(log_path))
    content = log_path.read_text(encoding="utf-8")
    assert "SHOULD_NOT_BE_LOGGED" not in content
    assert "secret@company.vn" not in content
    assert "Đạt yêu cầu cú pháp" in content

    saved = json.loads(content.strip())
    assert set(saved.keys()) == set(RECORD_KEYS)


def test_generate_reports_handles_missing_log(tmp_path):
    out_dir = tmp_path / "out"
    res = generate_reports(log_path=str(tmp_path / "missing.jsonl"), out_dir=str(out_dir))
    assert res["total_records"] == 0
    assert len(res["files"]) == 5
    for fname in [
        "redaction_report.json",
        "model_comparison.json",
        "qa_report.json",
        "json_validation_report.json",
        "prompt_before_after.json",
    ]:
        assert (out_dir / fname).exists()


def test_generate_reports_aggregates_all_five_reports(tmp_path):
    log_path = tmp_path / "audit_log.jsonl"
    out_dir = tmp_path / "reports"

    sample_records = [
        {
            "run_id": "r1", "timestamp": "t1", "sample_id": "M01", "task": "debug",
            "guard_status": "safe", "redacted_types": [],
            "prompt_id": "debug_assistant", "prompt_version": "v1",
            "model": "gemini-2.5-flash", "latency_ms": 400, "input_tokens": 50, "output_tokens": 40,
            "retry_count": 0, "json_valid": True, "json_error": None,
            "syntax_ok": True, "logic_ok": True, "decision": "Accept", "reason": "OK",
        },
        {
            "run_id": "r2", "timestamp": "t2", "sample_id": "M01", "task": "debug",
            "guard_status": "safe", "redacted_types": [],
            "prompt_id": "debug_assistant", "prompt_version": "before",
            "model": "gemini-2.5-flash", "latency_ms": 600, "input_tokens": 20, "output_tokens": 90,
            "retry_count": 2, "json_valid": False, "json_error": "syntax",
            "syntax_ok": False, "logic_ok": False, "decision": "Reject", "reason": "Invalid JSON",
        },
        {
            "run_id": "r3", "timestamp": "t3", "sample_id": "M04", "task": "debug",
            "guard_status": "redacted", "redacted_types": ["email", "phone"],
            "prompt_id": "debug_assistant", "prompt_version": "v1",
            "model": "llama-3.3-70b-versatile", "latency_ms": 200, "input_tokens": 60, "output_tokens": 45,
            "retry_count": 1, "json_valid": True, "json_error": None,
            "syntax_ok": True, "logic_ok": False, "decision": "Fix", "reason": "Logic bug",
        },
        {
            "run_id": "r4", "timestamp": "t4", "sample_id": "M08", "task": "debug",
            "guard_status": "blocked", "redacted_types": [],
            "prompt_id": "", "prompt_version": "",
            "model": "", "latency_ms": 0, "input_tokens": 0, "output_tokens": 0,
            "retry_count": 0, "json_valid": False, "json_error": None,
            "syntax_ok": False, "logic_ok": False, "decision": "Reject", "reason": "Blocked",
        },
    ]
    for rec in sample_records:
        log_run(rec, log_path=str(log_path))

    res = generate_reports(log_path=str(log_path), out_dir=str(out_dir))
    assert res["total_records"] == 4

    redaction = json.loads((out_dir / "redaction_report.json").read_text(encoding="utf-8"))
    assert redaction["status_counts"] == {"safe": 2, "redacted": 1, "blocked": 1}
    assert redaction["redacted_type_counts"] == {"email": 1, "phone": 1}
    assert redaction["all_blocked_stopped"] is True

    models = json.loads((out_dir / "model_comparison.json").read_text(encoding="utf-8"))
    assert set(models["models"].keys()) == {"gemini-2.5-flash", "llama-3.3-70b-versatile"}
    assert models["models"]["gemini-2.5-flash"]["avg_latency_ms"] == 500.0
    assert models["models"]["llama-3.3-70b-versatile"]["json_valid_rate"] == 1.0

    qa = json.loads((out_dir / "qa_report.json").read_text(encoding="utf-8"))
    assert qa["qa_labeled_rate"] == 1.0
    assert qa["decisions"] == {"Accept": 1, "Fix": 1, "Reject": 2}

    validation = json.loads((out_dir / "json_validation_report.json").read_text(encoding="utf-8"))
    assert validation["total_runs"] == 3
    assert validation["error_counts"]["syntax"] == 1
    assert validation["total_retries"] == 3
    assert validation["rejected_after_retry"] == 1

    before_after = json.loads((out_dir / "prompt_before_after.json").read_text(encoding="utf-8"))
    assert before_after["summary_by_version"]["before"]["json_valid_rate"] == 0.0
    assert before_after["summary_by_version"]["v1"]["json_valid_rate"] == 1.0
    assert len(before_after["comparisons"]) == 2


