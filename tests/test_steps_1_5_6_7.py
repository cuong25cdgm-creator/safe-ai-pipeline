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
