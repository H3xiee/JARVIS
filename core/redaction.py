"""Lightweight redaction helpers shared by audio and agent code."""

import re


_SECRET_PATTERNS = (
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+"),
    re.compile(r"(?i)\b(password|passwd|secret|client[_ -]?secret|token|access[_ -]?token|refresh[_ -]?token|api[_ -]?key)\b(\s*[:=]\s*|\s+is\s+)\S+"),
    re.compile(r"\b(?:sk|gsk|ghp|gho|xox[abpr]|ya29|AIza|nvapi)[-_.]?[A-Za-z0-9_\-]{12,}"),
)


def redact_secrets(text: str) -> str:
    """Strip strings that look like bearer tokens, keys, or passwords."""
    out = str(text or "")
    for pattern in _SECRET_PATTERNS:
        if pattern.groups >= 2:
            out = pattern.sub(lambda match: f"{match.group(1)} [redacted]", out)
        else:
            out = pattern.sub("[redacted]", out)
    return out
