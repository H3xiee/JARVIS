# core/agents/capabilities.py
"""
What JARVIS can do right now, and whether its parts are working, from live
state rather than from a fixed paragraph.

  describe()        the operator-facing list of abilities, built from the agent
                    registry (each agent's real tools) plus the voice/globe
                    controls, each with its current availability
  health()          one check per part: planning model, Google account, local
                    model, memory, meaning-search model; "unknown" when a part
                    wasn't checked, never "fine" by default
  explain_failure() the last recorded failure with its evidence (diagnostics)
  prompt_block()    a compact version of the above for the chat model's prompt

Nothing here reveals keys, tokens or account secrets.
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Callable, Dict, List, Optional

OK, WARN, DOWN, UNKNOWN = "ok", "degraded", "down", "unknown"

# What the chat side (voice + God's Eye console) can do without the agents.
CONSOLE_ABILITIES = [
    ("God's Eye globe", "fly to any place, live flights / ships / satellites / earthquakes / wildfires layers, "
                        "zoom, map drawings (rings, arcs, pins), tactical radio"),
    ("Desktop shortcuts", "run a terminal command you ask for, open apps, media keys (play, pause, volume, lock)"),
    ("Knowledge", "answer from general knowledge; live web and YouTube search when you ask for current information"),
    ("OSINT console", "investigate a username, email, domain or IP and show the evidence trail"),
]


# ── checks ─────────────────────────────────────────────────────
def _check(name: str, fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    try:
        out = fn()
        out.setdefault("state", UNKNOWN)
    except Exception as exc:
        out = {"state": UNKNOWN, "detail": f"couldn't check ({type(exc).__name__})"}
    out["name"] = name
    return out


def check_planning_model() -> Dict[str, Any]:
    from core.agents import diagnostics as dg
    from core.agents import supervisor as sv
    if not sv.llm_enabled():
        return {"state": DOWN, "detail": "switched off (JARVIS_AGENT_LLM=0)"}
    if not sv._config("GROQ_API_KEY"):
        return {"state": DOWN, "detail": "no Groq API key configured"}
    models = list(dict.fromkeys(m for m in [sv._config("groq_model")] + sv._GROQ_FALLBACK_MODELS if m))
    now = time.monotonic()
    cooling = {m: sv._tool_model_cooldown[m] - now for m in models if sv._tool_model_cooldown.get(m, 0) > now}
    health = dg.model_health()
    parts = []
    for m in models:
        if m in cooling:
            cause = (health["cooldown_causes"].get(m) or "").split(": ", 1)[-1].rstrip(".") or "an earlier refusal"
            parts.append(f"{m}: cooling down for {int(cooling[m])} s ({cause})")
        else:
            q = getattr(sv, "_quota", {}).get(m) or {}
            left = q.get("remaining_tokens")
            ok_at = health["last_ok"].get(f"groq:{m}")
            parts.append(f"{m}: available" + (f", last answered at {ok_at}" if ok_at else ", not used yet")
                         + (f", {left:,} tokens left this minute" if isinstance(left, int) else ""))
    state = DOWN if len(cooling) == len(models) else (WARN if cooling else OK)
    if state == OK and not health["last_ok"]:
        state = UNKNOWN  # configured, but nothing has proved it works yet this session
    return {"state": state, "detail": "; ".join(parts)}


def check_google() -> Dict[str, Any]:
    from core.config import _read_yaml_config
    from modules.oauth_connector import google_connector_from_config
    conn = google_connector_from_config(_read_yaml_config())
    if not conn.configured:
        return {"state": DOWN, "detail": "no Google OAuth client set up (Settings > MAIL): email and calendar are off"}
    accounts = conn.accounts()
    if not accounts:
        return {"state": DOWN, "detail": "not connected (Settings > MAIL > Connect): email and calendar are off"}
    missing = [s.rsplit("/", 1)[-1] for s in conn.missing_scopes()]
    if missing:
        return {"state": WARN, "detail": f"connected, but missing permissions ({', '.join(missing)}): "
                                         f"click Reconnect in Settings"}
    return {"state": OK, "detail": "connected (Gmail, Calendar, Contacts, Drive)"}


_ollama_cache: Dict[str, Any] = {}


def check_local_model() -> Dict[str, Any]:
    hit = _ollama_cache.get("v")
    if hit and time.time() - hit[0] < 60:
        return dict(hit[1])
    import httpx
    base = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    want = os.environ.get("JARVIS_AGENT_LOCAL_MODEL", "qwen2.5:3b")
    try:
        r = httpx.get(f"{base}/api/tags", timeout=0.8)
        names = [m.get("name", "") for m in (r.json().get("models") or [])]
        out = ({"state": OK, "detail": f"Ollama running with {want}"} if any(n.startswith(want) for n in names)
               else {"state": WARN, "detail": f"Ollama running but {want} isn't pulled (ollama pull {want})"})
    except Exception:
        out = {"state": DOWN, "detail": "Ollama isn't running (optional offline fallback)"}
    _ollama_cache["v"] = (time.time(), out)
    return dict(out)


def check_memory() -> Dict[str, Any]:
    import json
    from memory.core.agent_memory import enabled
    from memory.core.memory_manager import get_memory
    if not enabled():
        return {"state": DOWN, "detail": "agent memory switched off (JARVIS_AGENT_MEMORY=0)"}
    mm = get_memory()
    st = mm.stats()
    n = sum(st.get("active_by_type", {}).values())
    rec = mm.repo.get_meta("recovered")
    when = mm.repo.get_meta("maintenance_at")
    detail = f"{n} memories, {st.get('sessions', 0)} conversations"
    detail += f", last maintenance {when[:16].replace('T', ' ')}" if when else ", no maintenance run yet"
    if rec:
        info = json.loads(rec)
        return {"state": WARN, "detail": detail + f"; recovered from a damaged file at {info.get('at')}"}
    return {"state": OK, "detail": detail}


def check_meaning_search() -> Dict[str, Any]:
    from memory.retrieval.semantic_search import MiniLMEmbedder
    if MiniLMEmbedder.available():
        return {"state": OK, "detail": "MiniLM model on disk: memory search by meaning is on"}
    return {"state": WARN, "detail": "MiniLM model not on disk: memory search uses keywords and spelling only"}


CHECKS: Dict[str, Callable[[], Dict[str, Any]]] = {
    "Planning model (Groq)": check_planning_model,
    "Google account": check_google,
    "Local model (Ollama)": check_local_model,
    "Memory": check_memory,
    "Meaning search": check_meaning_search,
}


def health() -> List[Dict[str, Any]]:
    return [_check(name, fn) for name, fn in CHECKS.items()]


# ── capabilities ───────────────────────────────────────────────
_NEEDS = {"email": "Google account", "calendar": "Google account"}


def _first_sentence(text: str, limit: int = 90) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    text = re.split(r"(?<=[.;:])\s|\s\(", text)[0].rstrip(".;:")
    return text[:limit]


def areas(registry: Optional[Dict[str, type]] = None) -> List[Dict[str, Any]]:
    """Each agent with its real tools (from the code, not a description of it)."""
    if registry is None:
        from core.agents.registry import AGENT_REGISTRY as registry
    out = []
    for name, cls in registry.items():
        try:
            specs = cls(None, "capabilities", name=name).tools()
        except Exception:
            specs = []
        out.append({"area": name, "summary": getattr(cls, "area_summary", "") or _first_sentence(
            getattr(cls, "description", "")), "needs": _NEEDS.get(name),
                    "tools": [{"name": s.name, "what": _first_sentence(s.description),
                               "asks_first": s.tier.value == "destructive" or bool(s.confirm)} for s in specs]})
    return out


_LABEL = {"email": "Email", "calendar": "Calendar", "local_research": "Your files", "system_ops": "This computer",
          "assistant": "Web and memory"}


def describe(registry: Optional[Dict[str, type]] = None, checks: Optional[List[Dict[str, Any]]] = None,
             detail: bool = False) -> str:
    checks = checks if checks is not None else health()
    state = {c["name"]: c for c in checks}
    google = state.get("Google account", {})
    planner = state.get("Planning model (Groq)", {})
    lines = ["Here's what I can do right now:"]
    for a in areas(registry):
        label = _LABEL.get(a["area"], a["area"].replace("_", " ").title())
        summary = a["summary"]
        head, _, rest = summary.partition(":")
        if rest and len(head) <= 30:  # "Gmail: read, search..." -> the label already says what it is
            summary = rest.strip()
        line = f"- {label}: {summary}"
        if a["needs"] == "Google account" and google.get("state") in (DOWN, WARN):
            line += f" (unavailable: Google {google.get('detail', 'not connected')})" if google.get("state") == DOWN \
                else f" ({google.get('detail')})"
        if detail:
            line += ". Tools: " + ", ".join(t["name"] + (" (asks first)" if t["asks_first"] else "") for t in a["tools"])
        lines.append(line)
    for label, what in CONSOLE_ABILITIES:
        lines.append(f"- {label}: {what}")
    lines.append("Anything that sends, deletes or changes something asks for your yes first.")
    if planner.get("state") == DOWN:
        lines.append(f"Right now the planning model is unavailable ({planner.get('detail')}), so multi-step agent "
                     f"requests will fail until it's back.")
    return "\n".join(lines)


def health_report(checks: Optional[List[Dict[str, Any]]] = None) -> str:
    from core.agents import diagnostics as dg
    checks = checks if checks is not None else health()
    words = {OK: "working", WARN: "partly working", DOWN: "not working", UNKNOWN: "not verified yet"}
    lines = ["Status of my parts (checked just now):"]
    for c in checks:
        lines.append(f"- {c['name']}: {words.get(c['state'], c['state'])}. {c.get('detail', '')}".rstrip())
    last = dg.last_failure()
    if last:
        lines.append(f"Last failure ({_when(last.get('at'))}): {last.get('message') or 'no reason recorded (undiagnosed)'}")
    else:
        lines.append("No failures recorded in this session's log.")
    return "\n".join(lines)


def _when(ts: Any) -> str:
    try:
        return time.strftime("%H:%M", time.localtime(float(ts)))
    except (TypeError, ValueError):
        return "earlier"


def explain_failure(n_models: int = 3) -> Dict[str, Any]:
    """The last failed request and the evidence behind it."""
    from core.agents import diagnostics as dg
    last = dg.last_failure()
    if not last:
        model = dg.recent(1, kinds=[k for k in dg.KINDS if k not in ("run_failed",)])
        if model:
            d = model[0]
            return {"found": True, "text": f"No failed request is recorded, but the last model problem "
                                           f"({_when(d.get('at'))}) was: {_cause(d)}", "evidence": model}
        return {"found": False, "text": "I have no failure recorded, so there's nothing I can explain. If something "
                                        "went wrong before JARVIS restarted, it wasn't captured."}
    at = float(last.get("at") or 0)
    around = [d for d in dg.recent(30) if d.get("kind") != "run_failed" and at - 120 <= float(d.get("at") or 0) <= at + 1]
    ctx = last.get("context") or {}
    why = last.get("message") or "undiagnosed"
    evidence = [_diag(d) for d in around if d.get("kind") != "cooldown"]
    if evidence:  # rebuilt from the evidence, so "resets in" is counted from now, not from the failure
        from core.agents.diagnostics import explain
        why = explain(evidence)
    text = f"What failed ({_when(at)}): \"{ctx.get('goal', 'a request')}\". Why: {why}"
    if ctx.get("done"):
        text += f" Already done: {'; '.join(ctx['done'])}."
    if ctx.get("prepared"):
        text += f" Prepared but not finished: {'; '.join(ctx['prepared'])}."
    if ctx.get("failed_tools"):
        text += " Failing tools: " + "; ".join(f"{k} ({v})" for k, v in ctx["failed_tools"].items()) + "."
    ids = [d.get("request_id") for d in around if d.get("request_id")]
    if ids:
        text += f" Provider request id: {ids[0]}."
    return {"found": True, "text": text, "evidence": [last] + around[:n_models]}


def _diag(d: Dict[str, Any]):
    from core.agents.diagnostics import Diagnosis
    return Diagnosis(**{k: v for k, v in d.items() if k in Diagnosis.__dataclass_fields__})


def _cause(d: Dict[str, Any]) -> str:
    from core.agents.diagnostics import Diagnosis
    try:
        return Diagnosis(**{k: v for k, v in d.items() if k in Diagnosis.__dataclass_fields__}).cause()
    except Exception:
        return d.get("message") or "undiagnosed"


# ── for the chat model ─────────────────────────────────────────
def prompt_block(registry: Optional[Dict[str, type]] = None) -> str:
    """Compact live facts for the chat model, plus the rules for talking about itself."""
    try:
        checks = health()
        caps = describe(registry, checks).split("\n", 1)[1]
        status = "\n".join(f"- {c['name']}: {c['state']} ({c.get('detail', '')})" for c in checks)
        failure = explain_failure()["text"]
    except Exception as exc:
        return f"\n\n[LIVE SELF-KNOWLEDGE]: unavailable ({type(exc).__name__}). If asked about your abilities or " \
               f"status, say you can't check right now."
    return ("\n\n[LIVE SELF-KNOWLEDGE — generated from the running system just now]\n"
            f"What you can do:\n{caps}\n"
            f"Status:\n{status}\n"
            f"Most recent failure: {failure}\n"
            "Rules: When asked what you can do, describe these abilities in plain words. Never write directive "
            "syntax such as [CMD: ...] or [APP: ...] when explaining or listing abilities; directives are only for "
            "doing something now. When asked about failures or whether things work, answer only from the status "
            "and failure above; never say everything is nominal unless every part above is ok, and if the cause "
            "isn't recorded say it is undiagnosed. Do not speculate about code changes, forks or branches.")
