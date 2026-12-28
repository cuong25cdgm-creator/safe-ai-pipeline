import json
from pathlib import Path
from jsonschema import Draft202012Validator

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schemas" / "output.schema.json"

with SCHEMA_PATH.open("r", encoding="utf-8") as f:
    OUTPUT_SCHEMA = json.load(f)

_VALIDATOR = Draft202012Validator(OUTPUT_SCHEMA)

_ERROR_PRIORITY = {
    "required": 0,
    "enum": 1,
    "minLength": 2,
    "maxLength": 2,
}


def _map_schema_error(err) -> tuple[str, str]:
    """Map a jsonschema ValidationError to one of the 4 contract error types."""
    if err.validator == "required":
        return "missing_field", err.message
    if err.validator == "enum":
        return "enum", err.message
    if err.validator in ("minLength", "maxLength"):
        return "length", err.message
    return "syntax", err.message


def validate_output(raw_text: str) -> dict:
    """Validate raw LLM output strictly against schemas/output.schema.json (Step 6 - S9)."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return {
            "valid": False,
            "data": None,
            "error_type": "syntax",
            "error_detail": "Output is empty or not a string.",
        }

    # Parse raw text directly without stripping markdown fences so invalid format triggers retry.
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return {
            "valid": False,
            "data": None,
            "error_type": "syntax",
            "error_detail": f"Invalid JSON syntax: {exc.msg} (line {exc.lineno}, col {exc.colno}).",
        }

    if not isinstance(parsed, dict):
        return {
            "valid": False,
            "data": None,
            "error_type": "syntax",
            "error_detail": f"Expected JSON object, got {type(parsed).__name__}.",
        }

    errors = sorted(
        _VALIDATOR.iter_errors(parsed),
        key=lambda e: _ERROR_PRIORITY.get(e.validator, 99),
    )
    if errors:
        error_type, error_detail = _map_schema_error(errors[0])
        return {
            "valid": False,
            "data": None,
            "error_type": error_type,
            "error_detail": error_detail,
        }

    return {
        "valid": True,
        "data": parsed,
        "error_type": None,
        "error_detail": None,
    }


def run_with_retry(
    provider: str,
    prompt: str,
    max_retries: int = 2,
    runner=None,
) -> dict:
    """Call model and retry up to max_retries times when JSON/schema validation fails."""
    if runner is None:
        from src.model_runner import call_model

        runner = call_model

    current_prompt = prompt
    total_latency_ms = 0
    total_input_tokens = 0
    total_output_tokens = 0
    last_model = ""
    last_raw_text = ""
    last_error = None
    last_validated = {
        "valid": False,
        "data": None,
        "error_type": "syntax",
        "error_detail": "No model call executed.",
    }

    for attempt in range(max_retries + 1):
        resp = runner(provider, current_prompt)
        last_model = resp.get("model", "")
        last_raw_text = resp.get("raw_text", "")
        last_error = resp.get("error")
        total_latency_ms += int(resp.get("latency_ms", 0) or 0)
        total_input_tokens += int(resp.get("input_tokens", 0) or 0)
        total_output_tokens += int(resp.get("output_tokens", 0) or 0)

        if last_error:
            return {
                "model": last_model,
                "raw_text": last_raw_text,
                "latency_ms": total_latency_ms,
                "input_tokens": total_input_tokens,
                "output_tokens": total_output_tokens,
                "error": last_error,
                "retry_count": attempt,
                "validated": {
                    "valid": False,
                    "data": None,
                    "error_type": "syntax",
                    "error_detail": last_error,
                },
            }

        last_validated = validate_output(last_raw_text)
        if last_validated["valid"] or attempt == max_retries:
            return {
                "model": last_model,
                "raw_text": last_raw_text,
                "latency_ms": total_latency_ms,
                "input_tokens": total_input_tokens,
                "output_tokens": total_output_tokens,
                "error": None,
                "retry_count": attempt,
                "validated": last_validated,
            }

        current_prompt = (
            f"{prompt}\n\n"
            f"[VALIDATION ERROR - retry {attempt + 1}/{max_retries}] "
            f"Previous output failed '{last_validated['error_type']}': "
            f"{last_validated['error_detail']}. "
            "Return ONLY raw valid JSON matching the schema (no markdown fences, no extra text)."
        )

    return {
        "model": last_model,
        "raw_text": last_raw_text,
        "latency_ms": total_latency_ms,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "error": last_error,
        "retry_count": max_retries,
        "validated": last_validated,
    }
