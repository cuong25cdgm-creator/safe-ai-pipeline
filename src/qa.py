import ast
from src.discount_oracle import run_discount_tests

DISCOUNT_FUNC_NAMES = ("tinh_chiet_khau", "calc_discount")


def _qa_result(syntax_ok: bool, logic_ok: bool, decision: str, reason: str) -> dict:
    return {
        "syntax_ok": syntax_ok,
        "logic_ok": logic_ok,
        "decision": decision,
        "reason": reason,
    }


def _find_discount_func(tree: ast.AST, namespace: dict):
    defined = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name in DISCOUNT_FUNC_NAMES
    }
    for name in DISCOUNT_FUNC_NAMES:
        if name in defined and callable(namespace.get(name)):
            return namespace[name]
    return None


def evaluate_qa(task: str, validated: dict, guard_status: str) -> dict:
    """Evaluate AI output via ast.parse (Syntax) + Discount oracle (Logic) -> Accept/Fix/Reject."""
    if guard_status == "blocked":
        return _qa_result(False, False, "Reject", "Blocked by safety guard.")

    if not isinstance(validated, dict) or not validated.get("valid"):
        err_type = validated.get("error_type", "syntax") if isinstance(validated, dict) else "syntax"
        err_detail = validated.get("error_detail", "Invalid output.") if isinstance(validated, dict) else "Invalid output."
        return _qa_result(False, False, "Reject", f"Invalid JSON output ({err_type}): {err_detail}")

    data = validated.get("data") or {}
    code = data.get("code", "")
    confidence = data.get("confidence", "medium")

    if not isinstance(code, str) or not code.strip():
        return _qa_result(False, False, "Reject", "Empty code output.")

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return _qa_result(False, False, "Reject", f"Python syntax error: {exc.msg} (line {exc.lineno}).")

    # If the snippet defines a discount function, verify it against the Discount oracle.
    has_discount_def = any(
        isinstance(node, ast.FunctionDef) and node.name in DISCOUNT_FUNC_NAMES
        for node in ast.walk(tree)
    )
    if has_discount_def:
        namespace = {}
        try:
            exec(compile(tree, "<ai_code>", "exec"), namespace)
        except Exception as exc:
            return _qa_result(True, False, "Reject", f"Discount code runtime error: {type(exc).__name__}.")

        func = _find_discount_func(tree, namespace)
        if func is None:
            return _qa_result(True, False, "Reject", "Discount function could not be loaded.")

        report = run_discount_tests(func)
        if report["passed"]:
            return _qa_result(
                True,
                True,
                "Accept",
                f"Syntax OK and Discount oracle passed ({report['passed_count']}/{report['total']}).",
            )
        preview = "; ".join(report["failed_cases"][:2])
        return _qa_result(
            True,
            False,
            "Fix",
            f"Syntax OK, but Discount oracle failed ({report['passed_count']}/{report['total']}): {preview}.",
        )

    if confidence == "low":
        return _qa_result(
            True,
            True,
            "Fix",
            f"Syntax OK for task '{task}', but model confidence is low; manual review needed.",
        )

    return _qa_result(
        True,
        True,
        "Accept",
        f"Syntax OK for task '{task}' (non-discount snippet; oracle skipped).",
    )
