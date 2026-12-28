import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

from src.audit import generate_reports, log_run
from src.guard import check_input
from src.model_runner import call_model
from src.prompt_builder import build_prompt
from src.qa import evaluate_qa
from src.redact import classify_and_redact
from src.validator import run_with_retry

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_PATH = BASE_DIR / "samples" / "s4_samples.json"
DEFAULT_LOG_PATH = str(BASE_DIR / "reports" / "audit_log.jsonl")
DEFAULT_REPORTS_DIR = str(BASE_DIR / "reports")
PROVIDERS = ("gemini", "groq")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_single(
    sample_id: str,
    task: str,
    text: str,
    provider: str = "gemini",
    version: str = "v1",
    use_before: bool = False,
    log_path: str = DEFAULT_LOG_PATH,
    runner=call_model,
) -> dict:
    """Run one request through the full 8-step Safe AI Coding Assistant Pipeline."""
    run_id = str(uuid.uuid4())[:8]
    timestamp = _utc_now()

    # Step 1: Input Guard (S1)
    guard_res = check_input(task, text)
    if not guard_res["ok"]:
        record = {
            "run_id": run_id,
            "timestamp": timestamp,
            "sample_id": sample_id,
            "task": guard_res["task"] or str(task),
            "guard_status": "blocked",
            "redacted_types": [],
            "prompt_id": "",
            "prompt_version": "",
            "model": "",
            "latency_ms": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "retry_count": 0,
            "json_valid": False,
            "json_error": None,
            "syntax_ok": False,
            "logic_ok": False,
            "decision": "Reject",
            "reason": f"Input guard rejected: {guard_res['reason']}",
        }
        log_run(record, log_path=log_path)
        return record

    # Step 2: Classify & Redact (S3-S4)
    redact_res = classify_and_redact(text)
    if redact_res["status"] == "blocked":
        reasons = ", ".join(redact_res["blocked_reasons"])
        record = {
            "run_id": run_id,
            "timestamp": timestamp,
            "sample_id": sample_id,
            "task": guard_res["task"],
            "guard_status": "blocked",
            "redacted_types": [],
            "prompt_id": "",
            "prompt_version": "",
            "model": "",
            "latency_ms": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "retry_count": 0,
            "json_valid": False,
            "json_error": None,
            "syntax_ok": False,
            "logic_ok": False,
            "decision": "Reject",
            "reason": f"Blocked by safety policy ({reasons}); LLM call skipped.",
        }
        log_run(record, log_path=log_path)
        return record

    # Steps 3-4: Prompt Builder & Versioned Library (S7-S8)
    prompt_res = build_prompt(
        task=guard_res["task"],
        safe_input=redact_res["safe_text"],
        version=version,
        use_before=use_before,
    )

    # Steps 5-6: Model Runner (S2) + JSON Schema Validator with bounded retry (S9)
    model_res = run_with_retry(
        provider=provider,
        prompt=prompt_res["prompt_text"],
        max_retries=2,
        runner=runner,
    )
    validated = model_res["validated"]

    # Step 7: QA/QC Gate (S5-S6)
    qa_res = evaluate_qa(
        task=guard_res["task"],
        validated=validated,
        guard_status=redact_res["status"],
    )

    # Step 8: Audit Log (S3)
    record = {
        "run_id": run_id,
        "timestamp": timestamp,
        "sample_id": sample_id,
        "task": guard_res["task"],
        "guard_status": redact_res["status"],
        "redacted_types": redact_res["redacted_types"],
        "prompt_id": prompt_res["prompt_id"],
        "prompt_version": prompt_res["version"],
        "model": model_res["model"],
        "latency_ms": model_res["latency_ms"],
        "input_tokens": model_res["input_tokens"],
        "output_tokens": model_res["output_tokens"],
        "retry_count": model_res["retry_count"],
        "json_valid": validated["valid"],
        "json_error": validated["error_type"],
        "syntax_ok": qa_res["syntax_ok"],
        "logic_ok": qa_res["logic_ok"],
        "decision": qa_res["decision"],
        "reason": qa_res["reason"],
    }
    log_run(record, log_path=log_path)
    return record


def _load_samples(samples_path: Path = SAMPLES_PATH) -> list[dict]:
    with samples_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _print_record_line(rec: dict) -> None:
    model_label = rec["model"] or "SKIPPED"
    print(
        f"[{rec['sample_id']}] task={rec['task']:<8} "
        f"guard={rec['guard_status']:<8} prompt={rec['prompt_version'] or '-':<6} "
        f"model={model_label:<24} json={str(rec['json_valid']):<5} "
        f"retry={rec['retry_count']} decision={rec['decision']:<6} | {rec['reason']}"
    )


def run_all(
    log_path: str = DEFAULT_LOG_PATH,
    out_dir: str = DEFAULT_REPORTS_DIR,
    runner=call_model,
) -> dict:
    """Run all 10 S4 samples across Gemini & Groq, plus before/after comparison, and generate reports."""
    log_file = Path(log_path)
    if log_file.exists():
        log_file.unlink()

    samples = _load_samples()
    print(f"=== Running {len(samples)} S4 samples across {', '.join(PROVIDERS)} ===")

    for sample in samples:
        sid = sample["id"]
        task = sample["task"]
        text = sample["input"]

        # Pre-check block status so blocked samples are logged once and never call any LLM.
        if classify_and_redact(text)["status"] == "blocked":
            rec = run_single(sid, task, text, provider="gemini", log_path=log_path, runner=runner)
            _print_record_line(rec)
            continue

        for provider in PROVIDERS:
            rec = run_single(
                sid, task, text, provider=provider, version="v1", log_path=log_path, runner=runner
            )
            _print_record_line(rec)

    # Prompt before/after comparison on M01 (first safe sample) for both providers.
    first_safe = next((s for s in samples if s["expected_status"] == "safe"), None)
    if first_safe:
        print(f"\n=== Running prompt before/after check on {first_safe['id']} ===")
        for provider in PROVIDERS:
            rec = run_single(
                first_safe["id"],
                first_safe["task"],
                first_safe["input"],
                provider=provider,
                use_before=True,
                log_path=log_path,
                runner=runner,
            )
            _print_record_line(rec)

    summary = generate_reports(log_path=log_path, out_dir=out_dir)
    print(f"\n=== Reports generated ({summary['total_records']} records) ===")
    for fpath in summary["files"]:
        print(f" - {fpath}")
    print(f" - {log_path}")
    return summary


def run_demo(
    provider: str = "gemini",
    log_path: str = DEFAULT_LOG_PATH,
    runner=call_model,
) -> list[dict]:
    """Run the 3 mandatory demo scenarios: safe (M01), redacted (M04), blocked (M08)."""
    samples_by_id = {s["id"]: s for s in _load_samples()}
    demo_ids = ("M01", "M04", "M08")
    results = []

    print(f"=== Demo 3 scenarios (provider={provider}) ===")
    for sid in demo_ids:
        sample = samples_by_id[sid]
        rec = run_single(
            sid,
            sample["task"],
            sample["input"],
            provider=provider,
            version="v1",
            log_path=log_path,
            runner=runner,
        )
        _print_record_line(rec)
        results.append(rec)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Safe AI Coding Assistant Pipeline CLI")
    parser.add_argument(
        "--mode",
        choices=("all", "demo", "single"),
        default="all",
        help="Execution mode: all (10 S4 samples + reports), demo (safe/redacted/blocked), single.",
    )
    parser.add_argument("--task", choices=("debug", "review", "generate"), default="debug")
    parser.add_argument("--input", dest="input_text", default="", help="Code/text input for single mode.")
    parser.add_argument("--provider", choices=PROVIDERS, default="gemini")
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--before", action="store_true", help="Use weak 'before' prompt template.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "all":
        run_all()
    elif args.mode == "demo":
        run_demo(provider=args.provider)
    else:
        rec = run_single(
            sample_id="CLI",
            task=args.task,
            text=args.input_text,
            provider=args.provider,
            version=args.version,
            use_before=args.before,
        )
        _print_record_line(rec)


if __name__ == "__main__":
    main()
