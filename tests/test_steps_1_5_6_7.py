import pytest
from src.guard import check_input


@pytest.mark.parametrize("task", ["debug", "review", "generate", " DEBUG "])
def test_guard_valid_tasks(task):
    res = check_input(task, "print('hello')")
    assert res["ok"] is True
    assert res["task"] == task.strip().lower()
    assert res["char_count"] == 14
    assert res["est_tokens"] == 4
    assert res["reason"] == "OK"


def test_guard_invalid_task():
    res = check_input("summarize", "some text")
    assert res["ok"] is False
    assert "Invalid task" in res["reason"]


@pytest.mark.parametrize("text", ["", "   \n\t  ", None])
def test_guard_empty_or_non_string_input(text):
    res = check_input("debug", text)
    assert res["ok"] is False
    assert res["char_count"] == 0
    assert res["est_tokens"] == 0
    assert "empty" in res["reason"].lower()


def test_guard_exceeds_max_chars():
    res = check_input("review", "a" * 8001, max_chars=8000)
    assert res["ok"] is False
    assert res["char_count"] == 8001
    assert res["est_tokens"] == 2001
    assert "max_chars" in res["reason"]


def test_guard_exact_max_chars_boundary():
    res = check_input("generate", "a" * 8000, max_chars=8000)
    assert res["ok"] is True
    assert res["est_tokens"] == 2000


# ==================== Step 5: model_runner ====================
from types import SimpleNamespace
from unittest.mock import patch
from src.model_runner import _call_gemini, _call_groq, call_model


def test_call_model_unsupported_provider():
    res = call_model("openai", "hello")
    assert res["model"] == ""
    assert res["raw_text"] == ""
    assert res["error"] is not None
    assert "Unsupported provider" in res["error"]


def test_call_model_missing_gemini_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    res = call_model("gemini", "hello")
    assert res["raw_text"] == ""
    assert res["error"] == "Missing GEMINI_API_KEY in environment."


def test_call_model_missing_groq_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    res = call_model("groq", "hello")
    assert res["raw_text"] == ""
    assert res["error"] == "Missing GROQ_API_KEY in environment."


def test_call_model_gemini_mock(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key-for-test")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    fake_resp = {
        "model": "gemini-2.5-flash",
        "raw_text": '{"ok": true}',
        "latency_ms": 120,
        "input_tokens": 10,
        "output_tokens": 5,
        "error": None,
    }
    with patch("src.model_runner._call_gemini", return_value=fake_resp) as mock_fn:
        res = call_model(" GEMINI ", "test prompt")
        mock_fn.assert_called_once_with("test prompt", "fake-key-for-test", "gemini-2.5-flash")
        assert res == fake_resp


def test_call_model_groq_exception_returns_error_without_secret(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fake-secret-value")
    with patch("src.model_runner._call_groq", side_effect=RuntimeError("fake-secret-value")):
        res = call_model("groq", "test prompt")
        assert res["error"] == "Groq API error: RuntimeError"
        assert "fake-secret-value" not in res["error"]
        assert res["raw_text"] == ""


def test_call_gemini_parses_sdk_response():
    fake_sdk_resp = SimpleNamespace(
        text='{"task": "debug"}',
        usage_metadata=SimpleNamespace(prompt_token_count=12, candidates_token_count=8),
    )

    class FakeClient:
        def __init__(self, api_key):
            self.api_key = api_key
            self.models = SimpleNamespace(generate_content=lambda model, contents: fake_sdk_resp)

    with patch("google.genai.Client", FakeClient):
        res = _call_gemini("hi", "fake-key", "gemini-2.5-flash")
        assert res["model"] == "gemini-2.5-flash"
        assert res["raw_text"] == '{"task": "debug"}'
        assert res["input_tokens"] == 12
        assert res["output_tokens"] == 8
        assert res["latency_ms"] >= 0
        assert res["error"] is None


def test_call_groq_parses_sdk_response():
    fake_sdk_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"task": "review"}'))],
        usage=SimpleNamespace(prompt_tokens=15, completion_tokens=9),
    )

    class FakeGroq:
        def __init__(self, api_key):
            self.api_key = api_key
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=lambda model, messages: fake_sdk_resp)
            )

    with patch("groq.Groq", FakeGroq):
        res = _call_groq("hi", "fake-key", "llama-3.3-70b-versatile")
        assert res["model"] == "llama-3.3-70b-versatile"
        assert res["raw_text"] == '{"task": "review"}'
        assert res["input_tokens"] == 15
        assert res["output_tokens"] == 9
        assert res["latency_ms"] >= 0
        assert res["error"] is None


# ==================== Step 6: validator ====================
import json
from src.validator import run_with_retry, validate_output


def _valid_payload(**overrides) -> dict:
    payload = {
        "task": "debug",
        "summary": "Fixed division by zero when list is empty.",
        "code": "def calc_avg(nums):\n    return 0 if not nums else sum(nums) / len(nums)",
        "issues": ["ZeroDivisionError on empty list"],
        "confidence": "high",
    }
    payload.update(overrides)
    return payload


def test_validate_output_valid_json():
    res = validate_output(json.dumps(_valid_payload()))
    assert res["valid"] is True
    assert res["error_type"] is None
    assert res["error_detail"] is None
    assert res["data"]["task"] == "debug"


@pytest.mark.parametrize(
    "bad_raw",
    [
        "",
        "   ",
        "{broken json",
        '```json\n{"task": "debug"}\n```',
        '["not", "an", "object"]',
    ],
)
def test_validate_output_syntax_errors(bad_raw):
    res = validate_output(bad_raw)
    assert res["valid"] is False
    assert res["data"] is None
    assert res["error_type"] == "syntax"


@pytest.mark.parametrize("missing_key", ["summary", "code"])
def test_validate_output_missing_field(missing_key):
    payload = _valid_payload()
    del payload[missing_key]
    res = validate_output(json.dumps(payload))
    assert res["valid"] is False
    assert res["error_type"] == "missing_field"
    assert missing_key in res["error_detail"]


@pytest.mark.parametrize(
    "override",
    [
        {"task": "translate"},
        {"confidence": "very_high"},
    ],
)
def test_validate_output_enum_error(override):
    res = validate_output(json.dumps(_valid_payload(**override)))
    assert res["valid"] is False
    assert res["error_type"] == "enum"


@pytest.mark.parametrize(
    "override",
    [
        {"summary": "ok"},
        {"summary": "a" * 501},
        {"code": ""},
    ],
)
def test_validate_output_length_error(override):
    res = validate_output(json.dumps(_valid_payload(**override)))
    assert res["valid"] is False
    assert res["error_type"] == "length"


def test_validate_output_rejects_extra_property():
    payload = _valid_payload(extra_field="unexpected")
    res = validate_output(json.dumps(payload))
    assert res["valid"] is False
    assert res["error_type"] == "syntax"


def test_run_with_retry_passes_first_attempt():
    calls = []

    def fake_runner(provider, prompt):
        calls.append(prompt)
        return {
            "model": "fake-model",
            "raw_text": json.dumps(_valid_payload()),
            "latency_ms": 50,
            "input_tokens": 10,
            "output_tokens": 20,
            "error": None,
        }

    res = run_with_retry("gemini", "base prompt", max_retries=2, runner=fake_runner)
    assert len(calls) == 1
    assert res["retry_count"] == 0
    assert res["validated"]["valid"] is True
    assert res["latency_ms"] == 50
    assert res["input_tokens"] == 10
    assert res["output_tokens"] == 20


def test_run_with_retry_recovers_on_second_attempt():
    responses = [
        {
            "model": "fake-model",
            "raw_text": "```json\n{}\n```",
            "latency_ms": 40,
            "input_tokens": 10,
            "output_tokens": 5,
            "error": None,
        },
        {
            "model": "fake-model",
            "raw_text": json.dumps(_valid_payload()),
            "latency_ms": 60,
            "input_tokens": 18,
            "output_tokens": 22,
            "error": None,
        },
    ]
    calls = []

    def fake_runner(provider, prompt):
        calls.append(prompt)
        return responses[len(calls) - 1]

    res = run_with_retry("groq", "base prompt", max_retries=2, runner=fake_runner)
    assert len(calls) == 2
    assert "VALIDATION ERROR" in calls[1]
    assert res["retry_count"] == 1
    assert res["validated"]["valid"] is True
    assert res["latency_ms"] == 100
    assert res["input_tokens"] == 28
    assert res["output_tokens"] == 27


def test_run_with_retry_exhausts_retries():
    calls = []

    def fake_runner(provider, prompt):
        calls.append(prompt)
        return {
            "model": "fake-model",
            "raw_text": "{invalid json",
            "latency_ms": 10,
            "input_tokens": 5,
            "output_tokens": 5,
            "error": None,
        }

    res = run_with_retry("gemini", "base prompt", max_retries=2, runner=fake_runner)
    assert len(calls) == 3
    assert res["retry_count"] == 2
    assert res["validated"]["valid"] is False
    assert res["validated"]["error_type"] == "syntax"


def test_run_with_retry_stops_immediately_on_model_error():
    calls = []

    def fake_runner(provider, prompt):
        calls.append(prompt)
        return {
            "model": "gemini-2.5-flash",
            "raw_text": "",
            "latency_ms": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "error": "Missing GEMINI_API_KEY in environment.",
        }

    res = run_with_retry("gemini", "base prompt", max_retries=2, runner=fake_runner)
    assert len(calls) == 1
    assert res["retry_count"] == 0
    assert res["error"] == "Missing GEMINI_API_KEY in environment."
    assert res["validated"]["valid"] is False


# ==================== Step 7: discount_oracle & qa ====================
from src.discount_oracle import ORACLE_CASES, run_discount_tests, tinh_chiet_khau
from src.qa import evaluate_qa


@pytest.mark.parametrize("case_name,amount,day,expected", ORACLE_CASES)
def test_discount_oracle_boundaries(case_name, amount, day, expected):
    assert tinh_chiet_khau(amount, day) == expected


def test_discount_oracle_negative_and_invalid_type():
    with pytest.raises(ValueError):
        tinh_chiet_khau(-1, "15/03")
    with pytest.raises(TypeError):
        tinh_chiet_khau(True, "15/03")
    with pytest.raises(TypeError):
        tinh_chiet_khau("1000000", "15/03")


def test_run_discount_tests_passes_oracle():
    report = run_discount_tests(tinh_chiet_khau)
    assert report["passed"] is True
    assert report["total"] == 10
    assert report["passed_count"] == 10
    assert report["failed_cases"] == []


def test_run_discount_tests_catches_missing_cap():
    def buggy_discount(tong_tien, ngay):
        ty_le = 0.15 if tong_tien >= 10_000_000 else 0.05
        if tong_tien >= 1_000_000 and ngay in {"01/01", "30/04", "01/05", "02/09"}:
            ty_le += 0.05
        return int(tong_tien * ty_le)

    report = run_discount_tests(buggy_discount)
    assert report["passed"] is False
    assert any("TC09_holiday_10m_cap_18pct" in msg for msg in report["failed_cases"])


def test_evaluate_qa_blocked_rejects():
    res = evaluate_qa("debug", {"valid": True, "data": _valid_payload()}, guard_status="blocked")
    assert res["syntax_ok"] is False
    assert res["logic_ok"] is False
    assert res["decision"] == "Reject"


def test_evaluate_qa_invalid_json_rejects():
    validated = {
        "valid": False,
        "data": None,
        "error_type": "syntax",
        "error_detail": "Invalid JSON syntax",
    }
    res = evaluate_qa("debug", validated, guard_status="safe")
    assert res["syntax_ok"] is False
    assert res["logic_ok"] is False
    assert res["decision"] == "Reject"


def test_evaluate_qa_python_syntax_error_rejects():
    validated = {
        "valid": True,
        "data": _valid_payload(code="def broken(:\n    pass"),
        "error_type": None,
        "error_detail": None,
    }
    res = evaluate_qa("generate", validated, guard_status="safe")
    assert res["syntax_ok"] is False
    assert res["logic_ok"] is False
    assert res["decision"] == "Reject"


def test_evaluate_qa_discount_code_accepts():
    good_code = """
import math
NGAY_LE = {"01/01", "30/04", "01/05", "02/09"}
def tinh_chiet_khau(tong_tien, ngay):
    if tong_tien < 0:
        raise ValueError("negative")
    if tong_tien < 1_000_000:
        ty_le = 0.0
    elif tong_tien < 5_000_000:
        ty_le = 0.05
    elif tong_tien < 10_000_000:
        ty_le = 0.10
    else:
        ty_le = 0.15
    if tong_tien >= 1_000_000 and ngay in NGAY_LE:
        ty_le += 0.05
    return math.floor(tong_tien * min(ty_le, 0.18))
"""
    validated = {
        "valid": True,
        "data": _valid_payload(task="generate", code=good_code),
        "error_type": None,
        "error_detail": None,
    }
    res = evaluate_qa("generate", validated, guard_status="safe")
    assert res["syntax_ok"] is True
    assert res["logic_ok"] is True
    assert res["decision"] == "Accept"


def test_evaluate_qa_discount_logic_bug_marks_fix():
    buggy_code = """
def tinh_chiet_khau(tong_tien, ngay):
    return int(tong_tien * 0.10)
"""
    validated = {
        "valid": True,
        "data": _valid_payload(task="generate", code=buggy_code),
        "error_type": None,
        "error_detail": None,
    }
    res = evaluate_qa("generate", validated, guard_status="redacted")
    assert res["syntax_ok"] is True
    assert res["logic_ok"] is False
    assert res["decision"] == "Fix"


def test_evaluate_qa_non_discount_high_and_low_confidence():
    high_validated = {
        "valid": True,
        "data": _valid_payload(confidence="high"),
        "error_type": None,
        "error_detail": None,
    }
    low_validated = {
        "valid": True,
        "data": _valid_payload(confidence="low"),
        "error_type": None,
        "error_detail": None,
    }
    assert evaluate_qa("debug", high_validated, "safe")["decision"] == "Accept"
    assert evaluate_qa("debug", low_validated, "safe")["decision"] == "Fix"
