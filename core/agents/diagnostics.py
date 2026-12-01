# core/agents/diagnostics.py
"""
What actually went wrong, recorded so JARVIS can say it truthfully.

Every failed model call (and every failed agent run) becomes a Diagnosis:
provider, model, HTTP status, the provider's own error type / code / message,
the limit that was hit (tokens or requests, per minute or per day) with its
numbers, retry-after, the provider request id, and how big our request was.

Rules this module enforces:
  * A failure is called a rate limit only when the provider's 429 response says
    so (body or rate-limit headers). Anything else is classified by its status,
    and what can't be classified is reported as UNDIAGNOSED, never guessed.
  * Skipping a model that is still cooling down is reported as that, citing the
    original 429, not as a fresh rate limit.
  * Nothing secret is kept: keys never reach here; organisation ids and similar
    identifiers in provider messages are masked.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional

KINDS = ("rate_limit", "cooldown", "auth", "model_unavailable", "bad_request", "too_large", "server_error",
         "timeout", "network", "empty_reply", "disabled", "no_key", "undiagnosed", "run_failed", "quota_low")

_LIMIT_NAMES = {"TPM": "tokens per minute", "RPM": "requests per minute", "TPD": "tokens per day",
                "RPD": "requests per day", "ASH": "audio seconds per hour", "ASD": "audio seconds per day"}


@dataclass
class Diagnosis:
    kind: str
    provider: str = "groq"
    model: str = ""
    status: Optional[int] = None
    error_type: str = ""
    error_code: str = ""
    message: str = ""                 # the provider's own words (masked, trimmed)
    limit_type: str = ""              # TPM / RPM / TPD / RPD
    limit: Optional[int] = None
    used: Optional[int] = None
    requested: Optional[int] = None
    retry_after_s: Optional[float] = None
    remaining_tokens: Optional[int] = None
    remaining_requests: Optional[int] = None
    reset_tokens_s: Optional[float] = None
    reset_requests_s: Optional[float] = None
    request_id: str = ""
    request_tokens_est: Optional[int] = None
    at: float = field(default_factory=time.time)
    context: Dict[str, Any] = field(default_factory=dict)   # e.g. {"task_id", "goal", "done_so_far"}

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v not in (None, "", {}, [])}

    # ── words ──────────────────────────────────────────────────
    def cause(self) -> str:
        """One plain sentence: what failed and why, from evidence only."""
        who = f"{self.provider}{' ' + self.model if self.model else ''}"
        if self.kind == "rate_limit":
            what = _LIMIT_NAMES.get(self.limit_type, "")
            nums = []
            if self.limit is not None:
                nums.append(f"limit {self.limit:,}")
            if self.used is not None:
                nums.append(f"used {self.used:,}")
            if self.requested is not None:
                nums.append(f"this request {self.requested:,}")
            s = f"{who} refused the request: {what + ' ' if what else ''}limit reached"
            if nums:
                s += f" ({', '.join(nums)})"
            wait = self.retry_after_s if self.retry_after_s is not None else (
                self.reset_tokens_s if self.limit_type.startswith("T") else self.reset_requests_s)
            if wait is not None:
                left = float(wait) - max(0.0, time.time() - float(self.at or time.time()))
                s += f"; it resets in {_dur(left)}" if left >= 1 else "; it should have reset by now"
            return s + "."
        if self.kind == "cooldown":
            orig = self.context.get("original") or {}
            if orig:
                first = Diagnosis(**{k: v for k, v in orig.items() if k in Diagnosis.__dataclass_fields__})
                return (f"{who} was not tried: it is still cooling down after it refused a request "
                        f"{_ago(orig.get('at'))} ({first.cause().split(': ', 1)[-1].rstrip('.')}).")
            return f"{who} was not tried: it is still cooling down after an earlier refusal."
        if self.kind == "quota_low":
            return (f"{who} was not tried: its last response said only {self.remaining_tokens:,} tokens are left "
                    f"this minute, and this request needs about {self.request_tokens_est:,}; "
                    f"it resets in {_dur(self.reset_tokens_s or 0)}.")
        if self.kind == "run_failed":
            return self.message or "The run failed without a recorded reason (undiagnosed)."
        if self.kind == "auth":
            return f"{who} rejected the API key (HTTP {self.status}{': ' + self.message if self.message else ''})."
        if self.kind == "model_unavailable":
            return f"{who} isn't available (HTTP {self.status}{': ' + self.message if self.message else ''})."
        if self.kind == "too_large":
            return f"The request to {who} was too large (HTTP {self.status}{': ' + self.message if self.message else ''})."
        if self.kind == "bad_request":
            return f"{who} rejected the request (HTTP {self.status}{': ' + self.message if self.message else ''})."
        if self.kind == "server_error":
            return f"{who} had a server error (HTTP {self.status})."
        if self.kind == "timeout":
            return f"{who} didn't answer in time."
        if self.kind == "network":
            return f"Couldn't reach {self.provider} ({self.error_type or 'network error'})."
        if self.kind == "empty_reply":
            return f"{who} answered with nothing."
        if self.kind == "disabled":
            return "The planning model is switched off (JARVIS_AGENT_LLM=0)."
        if self.kind == "no_key":
            return f"No {self.provider} API key is configured."
        status = f"HTTP {self.status}" if self.status else (self.error_type or "no details")
        return f"Undiagnosed failure from {who} ({status}{': ' + self.message if self.message else ''})."


def _dur(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 90:
        return f"{seconds:.0f} s" if seconds >= 1 else "under a second"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def _ago(ts: Optional[float]) -> str:
    if not ts:
        return "earlier"
    return f"{_dur(time.time() - float(ts))} ago"


# ── parsing provider responses ─────────────────────────────────
_ORG = re.compile(r"(organi[sz]ation|org|project|account)\s*[`'\"]?([A-Za-z0-9_-]{6,})[`'\"]?", re.I)
_NUM = r"(\d+(?:,\d{3})*)"  # 8000 or 8,000 (never swallows the list comma)
_LIMIT_RE = re.compile(r"\(([A-Z]{3})\)\s*:\s*Limit\s*" + _NUM + r"(?:,\s*Used\s*" + _NUM + r")?"
                       r"(?:,\s*Requested\s*" + _NUM + r")?", re.I)
_LIMIT_WORDS = re.compile(r"(tokens|requests)\s+per\s+(minute|day)", re.I)
_TRY_AGAIN = re.compile(r"try again in\s+(?:(\d+)h)?(?:(\d+)m)?([\d.]+)?(ms|s)?", re.I)


def mask(text: str) -> str:
    """Provider messages can name the organisation / project: keep the words, mask the ids."""
    text = _ORG.sub(lambda m: f"{m.group(1)} [id]", str(text or ""))
    text = re.sub(r"\b(?:sk|gsk|key|tok)[-_][A-Za-z0-9]{8,}\b", "[key]", text)
    return re.sub(r"\s+", " ", text).strip()[:300]


def parse_duration(value: Any) -> Optional[float]:
    """'2m59.56s', '7.66s', '120ms', '30' -> seconds."""
    if value is None:
        return None
    s = str(value).strip()
    try:
        return float(s)
    except ValueError:
        pass
    m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)(ms|s))?", s)
    if not m or not any(m.groups()):
        return None
    h, mi, num, unit = m.groups()
    total = int(h or 0) * 3600 + int(mi or 0) * 60
    if num:
        total += float(num) / (1000 if unit == "ms" else 1)
    return total


def _int(v: Any) -> Optional[int]:
    try:
        return int(str(v).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def from_response(resp, provider: str = "groq", model: str = "", request_tokens_est: Optional[int] = None
                  ) -> Diagnosis:
    """Classify a failed HTTP response (status >= 400) from its status, body and headers."""
    status = int(getattr(resp, "status_code", 0) or 0)
    headers = {k.lower(): v for k, v in dict(getattr(resp, "headers", {}) or {}).items()}
    body: Dict[str, Any] = {}
    raw = ""
    try:
        raw = resp.text or ""
        body = json.loads(raw) if raw.strip().startswith("{") else {}
    except Exception:
        body = {}
    err = body.get("error") if isinstance(body.get("error"), dict) else {}
    message = mask(err.get("message") or (raw if not body else ""))
    d = Diagnosis(kind="undiagnosed", provider=provider, model=model, status=status,
                  error_type=str(err.get("type") or ""), error_code=str(err.get("code") or ""), message=message,
                  request_id=str(headers.get("x-request-id") or headers.get("x-groq-request-id")
                                 or body.get("id") or "")[:80],
                  request_tokens_est=request_tokens_est,
                  retry_after_s=parse_duration(headers.get("retry-after")),
                  remaining_tokens=_int(headers.get("x-ratelimit-remaining-tokens")),
                  remaining_requests=_int(headers.get("x-ratelimit-remaining-requests")),
                  reset_tokens_s=parse_duration(headers.get("x-ratelimit-reset-tokens")),
                  reset_requests_s=parse_duration(headers.get("x-ratelimit-reset-requests")))
    text = f"{message} {d.error_code} {d.error_type}".lower()
    if status == 429:
        said_limit = ("rate limit" in text or "rate_limit" in text or d.error_code == "rate_limit_exceeded"
                      or any(h.startswith("x-ratelimit-") for h in headers) or "retry-after" in headers)
        if said_limit:
            d.kind = "rate_limit"
            m = _LIMIT_RE.search(err.get("message") or "")
            if m:
                d.limit_type = m.group(1).upper()
                d.limit, d.used, d.requested = _int(m.group(2)), _int(m.group(3)), _int(m.group(4))
            else:
                w = _LIMIT_WORDS.search(message)
                if w:
                    d.limit_type = f"{w.group(1)[0]}P{w.group(2)[0]}".upper()
                elif d.remaining_tokens == 0:
                    d.limit_type = "TPM"
                elif d.remaining_requests == 0:
                    d.limit_type = "RPM"
            if d.retry_after_s is None:
                t = _TRY_AGAIN.search(message)
                if t and any(t.groups()[:3]):
                    h, mi, num, unit = t.groups()
                    d.retry_after_s = int(h or 0) * 3600 + int(mi or 0) * 60 + (
                        float(num) / (1000 if unit == "ms" else 1) if num else 0)
        # a 429 that doesn't say why stays undiagnosed
    elif status in (401, 403):
        d.kind = "auth"
    elif status == 404 or "model_not_found" in text or "decommissioned" in text or "does not exist" in text:
        d.kind = "model_unavailable"
    elif status == 413 or "context_length" in text or "too large" in text or "maximum context" in text:
        d.kind = "too_large"
    elif status in (400, 422):
        d.kind = "bad_request"
    elif status >= 500:
        d.kind = "server_error"
    return d


def from_exception(exc: BaseException, provider: str = "groq", model: str = "") -> Diagnosis:
    name = type(exc).__name__
    kind = "timeout" if "timeout" in name.lower() or isinstance(exc, TimeoutError) else "network"
    return Diagnosis(kind=kind, provider=provider, model=model, error_type=name, message=mask(str(exc))[:160])


# ── the record ─────────────────────────────────────────────────
_LOCK = threading.Lock()
_RECENT: deque = deque(maxlen=100)
_COOLDOWN_CAUSE: Dict[str, Dict[str, Any]] = {}   # model -> the 429 that started its cooldown
_LAST_OK: Dict[str, float] = {}


def record(d: Diagnosis) -> Diagnosis:
    with _LOCK:
        _RECENT.append(d.to_dict())
        if d.kind == "rate_limit" and d.model:
            _COOLDOWN_CAUSE[d.model] = d.to_dict()
    _persist(d)
    return d


def record_ok(provider: str, model: str) -> None:
    with _LOCK:
        _LAST_OK[f"{provider}:{model}"] = time.time()


def cooldown_diagnosis(model: str, provider: str = "groq") -> Diagnosis:
    with _LOCK:
        orig = dict(_COOLDOWN_CAUSE.get(model) or {})
    return Diagnosis(kind="cooldown", provider=provider, model=model, context={"original": orig} if orig else {})


def _persist(d: Diagnosis) -> None:
    try:
        from core.agents.supervisor import agent_state_dir
        root = agent_state_dir()
        if root is None:
            return
        root.mkdir(parents=True, exist_ok=True)
        with open(root / "diagnostics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(d.at)), **d.to_dict()},
                               default=str) + "\n")
    except Exception:
        pass


def recent(n: int = 10, kinds: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """Newest first. Falls back to the persisted log after a restart."""
    with _LOCK:
        items = list(_RECENT)
    if not items:
        items = _load_persisted(200)
    if kinds:
        ks = set(kinds)
        items = [i for i in items if i.get("kind") in ks]
    return list(reversed(items))[:n]


def _load_persisted(limit: int) -> List[Dict[str, Any]]:
    try:
        from core.agents.supervisor import agent_state_dir
        root = agent_state_dir()
        if root is None or not (root / "diagnostics.jsonl").exists():
            return []
        lines = (root / "diagnostics.jsonl").read_text(encoding="utf-8").splitlines()[-limit:]
        return [json.loads(l) for l in lines if l.strip()]
    except Exception:
        return []


def last_failure() -> Optional[Dict[str, Any]]:
    items = recent(1, kinds=("run_failed",))
    return items[0] if items else None


def model_health() -> Dict[str, Any]:
    with _LOCK:
        return {"last_ok": {k: time.strftime("%H:%M:%S", time.localtime(v)) for k, v in _LAST_OK.items()},
                "cooldown_causes": {m: Diagnosis(**{k: v for k, v in d.items() if k in Diagnosis.__dataclass_fields__}
                                                 ).cause() for m, d in _COOLDOWN_CAUSE.items()}}


def reset() -> None:
    """Tests."""
    with _LOCK:
        _RECENT.clear()
        _COOLDOWN_CAUSE.clear()
        _LAST_OK.clear()


def explain(diags: Iterable[Diagnosis]) -> str:
    """The most informative cause among several attempts (one per model)."""
    diags = [d for d in diags if d is not None]
    if not diags:
        return "The cause wasn't recorded, so I can't say why: undiagnosed."
    order = {k: i for i, k in enumerate(["rate_limit", "quota_low", "auth", "too_large", "model_unavailable", "bad_request",
                                          "server_error", "timeout", "network", "empty_reply", "undiagnosed",
                                          "cooldown", "disabled", "no_key"])}
    # the same refusal from several models is said once, naming them all
    groups: Dict[tuple, List[Diagnosis]] = {}
    for d in sorted(diags, key=lambda d: order.get(d.kind, 99)):
        key = (d.kind, d.provider, d.status, d.limit_type, d.limit, d.used, d.requested,
               "" if d.kind in ("rate_limit", "cooldown") else d.message,  # provider text names the model
               (d.context.get("original") or {}).get("limit_type") if d.kind == "cooldown" else None)
        groups.setdefault(key, []).append(d)
    texts = []
    for members in groups.values():
        first = members[0]
        text = first.cause()
        models = [m.model for m in members if m.model]
        if len(models) > 1 and first.model:
            text = text.replace(f"{first.provider} {first.model}", f"{first.provider} {' and '.join(models)}", 1)
            text = text.replace(" was not tried: it is", " were not tried: they are", 1)
            text = text.replace(" refused the request:", " both refused the request:" if len(models) == 2
                                else " all refused the request:", 1)
            text = text.replace("after it refused", "after refusing", 1)
        texts.append(text)
    out = texts[0]
    if len(texts) > 1:
        out += " Also: " + "; ".join(t.rstrip(".") for t in texts[1:3]) + "."
    return out


def summary_kind(diags: Iterable[Diagnosis]) -> str:
    kinds = {d.kind for d in diags if d is not None}
    if kinds and kinds <= {"rate_limit", "cooldown", "quota_low"}:
        return "rate_limit"
    if "auth" in kinds:
        return "auth"
    return next(iter(kinds)) if len(kinds) == 1 else ("mixed" if kinds else "undiagnosed")
