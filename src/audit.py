from collections import Counter, defaultdict
import json
from pathlib import Path

RECORD_KEYS = (
    "run_id",
    "timestamp",
    "sample_id",
    "task",
    "guard_status",
    "redacted_types",
    "prompt_id",
    "prompt_version",
    "model",
    "latency_ms",
    "input_tokens",
    "output_tokens",
    "retry_count",
    "json_valid",
    "json_error",
    "syntax_ok",
    "logic_ok",
    "decision",
    "reason",
)

JSON_ERROR_TYPES = ("syntax", "missing_field", "enum", "length")
DECISIONS = ("Accept", "Fix", "Reject")


def _safe_rate(part: int, total: int) -> float:
    return round(part / total, 4) if total > 0 else 0.0


def _safe_avg(total_val: float, count: int) -> float:
    return round(total_val / count, 2) if count > 0 else 0.0


def _write_json(path: Path, data: dict) -> str:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(path)


def _read_records(log_path: str) -> list[dict]:
    path = Path(log_path)
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                records.append(item)
    return records


def log_run(record: dict, log_path: str = "reports/audit_log.jsonl") -> None:
    """Append one sanitized run record (whitelist of 19 keys) to audit_log.jsonl."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    clean = {k: record.get(k) for k in RECORD_KEYS}
    clean["redacted_types"] = list(clean["redacted_types"] or [])

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(clean, ensure_ascii=False) + "\n")


def _build_redaction_report(records: list[dict]) -> dict:
    status_counts = {"safe": 0, "redacted": 0, "blocked": 0}
    redacted_type_counts = Counter()
    blocked_samples = []

    for r in records:
        status = r.get("guard_status")
        if status in status_counts:
            status_counts[status] += 1
        for rtype in r.get("redacted_types") or []:
            redacted_type_counts[rtype] += 1
        if status == "blocked":
            blocked_samples.append(
                {
                    "sample_id": r.get("sample_id"),
                    "task": r.get("task"),
                    "llm_called": bool(r.get("model")),
                    "decision": r.get("decision"),
                }
            )

    return {
        "total_runs": len(records),
        "status_counts": status_counts,
        "redacted_type_counts": dict(redacted_type_counts),
        "blocked_samples": blocked_samples,
        "all_blocked_stopped": all(not b["llm_called"] for b in blocked_samples),
    }


def _build_model_comparison(records: list[dict]) -> dict:
    by_model = defaultdict(list)
    for r in records:
        model = r.get("model")
        if model:
            by_model[model].append(r)

    models_summary = {}
    for model, items in by_model.items():
        n = len(items)
        latencies = [int(x.get("latency_ms") or 0) for x in items]
        in_tokens = sum(int(x.get("input_tokens") or 0) for x in items)
        out_tokens = sum(int(x.get("output_tokens") or 0) for x in items)
        valid_count = sum(1 for x in items if x.get("json_valid") is True)
        decision_counts = {d: sum(1 for x in items if x.get("decision") == d) for d in DECISIONS}

        models_summary[model] = {
            "runs": n,
            "avg_latency_ms": _safe_avg(sum(latencies), n),
            "total_input_tokens": in_tokens,
            "total_output_tokens": out_tokens,
            "json_valid_rate": _safe_rate(valid_count, n),
            "decisions": decision_counts,
        }

    return {"total_model_runs": sum(len(v) for v in by_model.values()), "models": models_summary}


def _build_qa_report(records: list[dict]) -> dict:
    total = len(records)
    syntax_ok_count = sum(1 for r in records if r.get("syntax_ok") is True)
    logic_ok_count = sum(1 for r in records if r.get("logic_ok") is True)
    decisions = {d: sum(1 for r in records if r.get("decision") == d) for d in DECISIONS}
    labeled_count = sum(
        1
        for r in records
        if isinstance(r.get("syntax_ok"), bool)
        and isinstance(r.get("logic_ok"), bool)
        and r.get("decision") in DECISIONS
    )

    return {
        "total_runs": total,
        "syntax_ok_count": syntax_ok_count,
        "logic_ok_count": logic_ok_count,
        "decisions": decisions,
        "qa_labeled_count": labeled_count,
        "qa_labeled_rate": _safe_rate(labeled_count, total),
    }


def _build_json_validation_report(records: list[dict]) -> dict:
    model_runs = [r for r in records if r.get("model")]
    total = len(model_runs)
    valid_count = sum(1 for r in model_runs if r.get("json_valid") is True)
    invalid_count = total - valid_count
    error_counts = {e: sum(1 for r in model_runs if r.get("json_error") == e) for e in JSON_ERROR_TYPES}
    retries = [int(r.get("retry_count") or 0) for r in model_runs]
    rejected_after_retry = sum(
        1
        for r in model_runs
        if r.get("json_valid") is False and r.get("decision") == "Reject"
    )

    return {
        "total_runs": total,
        "valid_count": valid_count,
        "invalid_count": invalid_count,
        "valid_rate": _safe_rate(valid_count, total),
        "error_counts": error_counts,
        "total_retries": sum(retries),
        "avg_retries": _safe_avg(sum(retries), total),
        "rejected_after_retry": rejected_after_retry,
    }


def _build_prompt_before_after(records: list[dict]) -> dict:
    by_version = defaultdict(list)
    pairs = []

    for r in records:
        ver = r.get("prompt_version")
        if ver in ("before", "v1", "v2") and r.get("model"):
            by_version[ver].append(r)

    summary = {}
    for ver, items in by_version.items():
        n = len(items)
        valid_count = sum(1 for x in items if x.get("json_valid") is True)
        accept_count = sum(1 for x in items if x.get("decision") == "Accept")
        total_latency = sum(int(x.get("latency_ms") or 0) for x in items)
        total_out_tokens = sum(int(x.get("output_tokens") or 0) for x in items)

        summary[ver] = {
            "runs": n,
            "json_valid_rate": _safe_rate(valid_count, n),
            "accept_rate": _safe_rate(accept_count, n),
            "avg_latency_ms": _safe_avg(total_latency, n),
            "avg_output_tokens": _safe_avg(total_out_tokens, n),
        }

    grouped = defaultdict(dict)
    for r in records:
        ver = r.get("prompt_version")
        if ver in ("before", "v1") and r.get("model"):
            key = (r.get("sample_id"), r.get("task"), r.get("model"))
            grouped[key][ver] = {
                "json_valid": r.get("json_valid"),
                "decision": r.get("decision"),
                "latency_ms": r.get("latency_ms"),
                "output_tokens": r.get("output_tokens"),
            }

    for (sample_id, task, model), variants in grouped.items():
        pairs.append(
            {
                "sample_id": sample_id,
                "task": task,
                "model": model,
                "before": variants.get("before"),
                "after_v1": variants.get("v1"),
            }
        )

    return {"summary_by_version": summary, "comparisons": pairs}


def generate_reports(
    log_path: str = "reports/audit_log.jsonl",
    out_dir: str = "reports",
) -> dict:
    """Read audit_log.jsonl and generate all 5 JSON evidence reports in out_dir."""
    records = _read_records(log_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    report_builders = {
        "redaction_report.json": _build_redaction_report(records),
        "model_comparison.json": _build_model_comparison(records),
        "qa_report.json": _build_qa_report(records),
        "json_validation_report.json": _build_json_validation_report(records),
        "prompt_before_after.json": _build_prompt_before_after(records),
    }

    files = [_write_json(out / filename, payload) for filename, payload in report_builders.items()]
    return {"total_records": len(records), "files": files}
