import os
import time
from dotenv import load_dotenv

load_dotenv(override=True)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


def _error_result(model: str, error: str, latency_ms: int = 0) -> dict:
    return {
        "model": model,
        "raw_text": "",
        "latency_ms": latency_ms,
        "input_tokens": 0,
        "output_tokens": 0,
        "error": error,
    }


def _call_gemini(prompt: str, api_key: str, model: str) -> dict:
    from google import genai

    start = time.perf_counter()
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(model=model, contents=prompt)
    latency_ms = int((time.perf_counter() - start) * 1000)

    usage = getattr(resp, "usage_metadata", None)
    input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    raw_text = getattr(resp, "text", None) or ""

    return {
        "model": model,
        "raw_text": raw_text,
        "latency_ms": latency_ms,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "error": None,
    }


def _call_groq(prompt: str, api_key: str, model: str) -> dict:
    from groq import Groq

    start = time.perf_counter()
    client = Groq(api_key=api_key)
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    latency_ms = int((time.perf_counter() - start) * 1000)

    usage = getattr(resp, "usage", None)
    input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    choices = getattr(resp, "choices", None) or []
    raw_text = (
        getattr(choices[0].message, "content", "")
        if choices and getattr(choices[0], "message", None)
        else ""
    )

    return {
        "model": model,
        "raw_text": raw_text or "",
        "latency_ms": latency_ms,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "error": None,
    }


def call_model(provider: str, prompt: str) -> dict:
    """Call Gemini or Groq API and return a normalized response dict (Step 5 - S2)."""
    norm_provider = provider.strip().lower() if isinstance(provider, str) else ""

    if norm_provider == "gemini":
        model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            return _error_result(model, "Missing GEMINI_API_KEY in environment.")
        start = time.perf_counter()
        try:
            return _call_gemini(prompt, api_key, model)
        except Exception as exc:
            latency_ms = int((time.perf_counter() - start) * 1000)
            return _error_result(model, f"Gemini API error: {type(exc).__name__}", latency_ms)

    if norm_provider == "groq":
        model = os.getenv("GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODEL
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            return _error_result(model, "Missing GROQ_API_KEY in environment.")
        start = time.perf_counter()
        try:
            return _call_groq(prompt, api_key, model)
        except Exception as exc:
            latency_ms = int((time.perf_counter() - start) * 1000)
            return _error_result(model, f"Groq API error: {type(exc).__name__}", latency_ms)

    return _error_result("", f"Unsupported provider '{provider}'. Use 'gemini' or 'groq'.")
