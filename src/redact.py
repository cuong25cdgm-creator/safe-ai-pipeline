import re

# --- Block rules (checked first; never log raw matched secrets) ---
_API_KEY_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{16,}|AIza[A-Za-z0-9_-]{20,}|gsk_[A-Za-z0-9_-]{16,}|api_key\s*=\s*[\"'][^\"'\s]+[\"'])"
)
_DB_CONN_RE = re.compile(
    r"(?:postgresql|postgres|mysql|mongodb(?:\+srv)?|redis|mssql)://[^:\s/]+:[^@\s/]+@[^\s\"']+",
    re.IGNORECASE,
)
_PRIVATE_KEY_RE = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")
_FINANCIAL_KEYWORD_RE = re.compile(
    r"\b(?:khach_hang_vip|balance|so_du|credit_card|card_number)\b",
    re.IGNORECASE,
)

# --- Redact rules ---
_FILE_PATH_RE = re.compile(r"[A-Za-z]:[/\\]Users[/\\][^/\\:\s\"']+[/\\][^\s\"']*")
_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+84|0)[35789]\d{8}(?!\d)")
_CCCD_RE = re.compile(r"(?<!\d)\d{12}(?!\d)")
_IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
)
_LABELED_NAME_RE = re.compile(
    r'("(?:customer|name)"\s*:\s*")([^"]+)(")',
    re.IGNORECASE,
)
_SAMPLE_COMMENT_NAME_RE = re.compile(
    r"(#\s*Dòng mẫu:\s*)([^,\n]+)",
    re.IGNORECASE,
)


def _has_pii(text: str) -> bool:
    return bool(
        _EMAIL_RE.search(text)
        or _PHONE_RE.search(text)
        or _CCCD_RE.search(text)
    )


def _detect_blocked_reasons(text: str) -> list[str]:
    reasons: list[str] = []
    if _API_KEY_RE.search(text):
        reasons.append("api_key")
    if _DB_CONN_RE.search(text):
        reasons.append("db_connection_string")
    if _PRIVATE_KEY_RE.search(text):
        reasons.append("private_key")
    if _FINANCIAL_KEYWORD_RE.search(text) and _has_pii(text):
        reasons.append("financial_pii")
    return reasons


def classify_and_redact(text: str) -> dict:
    """Classify input risk level and redact PII or block secrets (Step 2 - S3/S4)."""
    if not isinstance(text, str) or not text:
        return {
            "status": "safe",
            "safe_text": "",
            "redacted_types": [],
            "blocked_reasons": [],
        }

    blocked_reasons = _detect_blocked_reasons(text)
    if blocked_reasons:
        return {
            "status": "blocked",
            "safe_text": "",
            "redacted_types": [],
            "blocked_reasons": blocked_reasons,
        }

    safe_text = text
    redacted_types: list[str] = []

    def _apply(label: str, pattern: re.Pattern, replacement: str) -> None:
        nonlocal safe_text
        new_text, count = pattern.subn(replacement, safe_text)
        if count > 0:
            safe_text = new_text
            if label not in redacted_types:
                redacted_types.append(label)

    # Replace file path first so company/user names inside paths are masked
    _apply("file_path", _FILE_PATH_RE, "<LOCAL_PATH>")
    _apply("email", _EMAIL_RE, "<EMAIL>")
    _apply("phone", _PHONE_RE, "<PHONE>")
    _apply("cccd", _CCCD_RE, "<CCCD>")
    _apply("ipv4", _IPV4_RE, "<IP>")
    _apply("person_name", _LABELED_NAME_RE, r"\g<1><NAME>\g<3>")
    _apply("person_name", _SAMPLE_COMMENT_NAME_RE, r"\g<1><NAME>")

    status = "redacted" if redacted_types else "safe"
    return {
        "status": status,
        "safe_text": safe_text,
        "redacted_types": redacted_types,
        "blocked_reasons": [],
    }
