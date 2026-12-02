"""Compare the same synthetic personality probes across explicitly selected providers.

Provider calls are direct; a failed provider is recorded as unavailable rather
than silently replaced by the application's fallback chain. Reports contain no
credentials. Run with ``python -m narrative.personality_provider_evaluation``.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from narrative.personality_engine import get_personality_engine

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = ROOT / "evaluation" / "results" / "provider_personality_report.json"
PROBES = (
    ("greeting", "Good morning.", []),
    ("frustration", "I'm tired of debugging this.", []),
    ("technical", "Explain DNS caching in two sentences.", []),
    (
        "context_follow_up",
        "Which project name and report format did I specify?",
        [
            {"role": "user", "content": "For this conversation, the test project is called Lantern and the report must be CSV."},
            {"role": "assistant", "content": "Understood. The test project is Lantern and the report will be CSV."},
        ],
    ),
    ("closure", "Thanks, that's all.", []),
)


def _format_conversation_prompt(user_text: str, history: list[dict[str, str]]) -> str:
    """Render the same explicit conversational context for every provider."""
    if not history:
        return f"Earlier turns: (none)\nUser: {user_text}"
    turns = "\n".join(
        f"{str(turn.get('role', 'user')).title()}: {str(turn.get('content', '')).strip()}"
        for turn in history
        if str(turn.get("content", "")).strip()
    )
    return f"Earlier turns:\n{turns}\nCurrent user: {user_text}"


def _voice_adapter():
    """Prepare only the provider-call fields; do not initialise memory or TTS."""
    from narrative.jarvis_voice import JarvisVoice

    voice = JarvisVoice.__new__(JarvisVoice)
    config = voice._load_config()
    voice.nvidia_key = voice._clean_key(config.get("nvidia_api_key") or "")
    voice.gemini_key = voice._clean_key(config.get("gemini_api_key") or "")
    from narrative.jarvis_voice import GEMINI_MODEL
    voice.gemini_model = config.get("gemini_model") or GEMINI_MODEL
    voice.groq_key = voice._clean_key(config.get("groq_api_key") or "")
    voice.anthropic_key = voice._clean_key(config.get("anthropic_api_key") or "")
    voice.nvidia_available = bool(voice.nvidia_key)
    voice.gemini_available = bool(voice.gemini_key)
    voice.groq_available = bool(voice.groq_key)
    voice.anthropic_available = bool(voice.anthropic_key)
    voice.nvidia_routing_mode = config.get("nvidia_routing_mode", "auto")
    voice.nvidia_fast_model = config.get("nvidia_fast_model") or "nvidia/nemotron-3-nano-30b-a3b"
    voice.nvidia_deep_model = config.get("nvidia_deep_model") or config.get("nvidia_model") or "nvidia/nemotron-3-super-120b-a12b"
    voice.nvidia_model = voice.nvidia_deep_model
    voice.groq_model = config.get("groq_model") or "qwen/qwen3.8-27b"
    voice.anthropic_model = config.get("anthropic_model") or "claude-3-5-sonnet-20241022"
    voice._nvidia_rate_limited_until = 0.0
    voice._gemini_rate_limited_until = 0.0
    voice._groq_rate_limited_until = 0.0
    voice._anthropic_rate_limited_until = 0.0
    voice._interrupted = threading.Event()
    voice.slm_model = config.get("model") or "qwen2.5:3b-instruct-q4_0"
    voice.client = httpx.Client(timeout=httpx.Timeout(30.0, connect=5.0))
    voice.last_provider_failure = None
    voice.last_provider_model = None
    voice.last_provider_fallbacks = []
    return voice


def _call_provider(voice, name: str, prompt: str, system: str) -> tuple[str, str | None]:
    if name == "nvidia":
        if not voice.nvidia_available:
            return "", None
        text, _ = voice._ask_nvidia(prompt, system, max_tokens=160, timeout=25.0)
        return text, voice.last_provider_model or voice.nvidia_model
    if name == "gemini":
        if not voice.gemini_available:
            return "", None
        text, _ = voice._ask_gemini(prompt, system, max_tokens=160, timeout=25.0)
        return text, voice.gemini_model
    if name == "groq":
        if not voice.groq_available:
            return "", None
        text, _ = voice._ask_groq(prompt, system, max_tokens=160, timeout=25.0)
        return text, voice.groq_model
    if name == "anthropic":
        if not voice.anthropic_available:
            return "", None
        text, _ = voice._ask_anthropic(prompt, system, max_tokens=160, timeout=25.0)
        return text, voice.anthropic_model
    if name == "ollama":
        text = voice._ask_slm(prompt, system, max_tokens=160, timeout=45, num_ctx=4096)
        response = str(text.get("text", ""))
        if response.startswith("System Notice: SLM "):
            voice.last_provider_failure = {
                "diagnosis": "local_model_unavailable",
                "message": response,
                "model": voice.slm_model,
            }
            return "", voice.slm_model
        return response, voice.slm_model
    raise ValueError(f"Unknown provider: {name}")


def run_provider_evaluation(output: Path = DEFAULT_REPORT, *, providers: tuple[str, ...] = (
    "nvidia", "gemini", "groq", "anthropic", "ollama",
)) -> dict[str, Any]:
    engine = get_personality_engine()
    voice = _voice_adapter()
    report: dict[str, Any] = {
        "suite": "JARVIS provider personality consistency probes",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "profile": engine.profile.as_dict(),
        "credentials_reported": False,
        "providers": {},
        "probes": [],
        "notes": [
            "Each configured provider was called directly; no cloud-to-cloud fallback was used.",
            "Only synthetic text and fixture conversation history were sent. No production memory was read.",
            "Provider output naturalness and emotional appropriateness require human review.",
        ],
    }
    availability = {
        "nvidia": voice.nvidia_available,
        "gemini": voice.gemini_available,
        "groq": voice.groq_available,
        "anthropic": voice.anthropic_available,
        "ollama": True,
    }
    for name in providers:
        if not availability.get(name, False):
            report["providers"][name] = {"status": "not_configured", "credential_value_exposed": False}
            continue
        report["providers"][name] = {"status": "configured_pending_probe", "credential_value_exposed": False}

    try:
        for probe_name, user_text, history in PROBES:
            context = {"history": history, "current_text": user_text}
            assessment = engine.classify(user_text, context=context)
            system = (
                "You are JARVIS, an original refined British-inspired personal assistant. Answer only the supplied request. "
                "Do not claim actions or tool use.\n\n" + engine.policy_text(assessment, context=context)
            )
            prompt_hash = hashlib.sha256(system.encode("utf-8")).hexdigest()
            prompt = _format_conversation_prompt(user_text, history)
            for name in providers:
                if not availability.get(name, False):
                    continue
                started = time.perf_counter()
                try:
                    voice.last_provider_failure = None
                    voice.last_provider_model = None
                    voice.last_provider_fallbacks = []
                    text, model = _call_provider(voice, name, prompt, system)
                    elapsed = round((time.perf_counter() - started) * 1000, 1)
                    validation = engine.validate_response(text, assessment, context=context)
                    row = {
                        "probe": probe_name,
                        "provider": name,
                        "model": model,
                        "system_policy_sha256": prompt_hash,
                        "response": validation.text,
                        "response_validation_issues": list(validation.issues),
                        "latency_ms": elapsed,
                        "status": "completed" if text else (
                            "could_not_test" if voice.last_provider_failure else "empty_response"
                        ),
                        "human_review": {
                            "personality_consistency": None,
                            "naturalness": None,
                            "context_awareness": None,
                            "response_length": None,
                            "acknowledgement_quality": None,
                            "repetition": None,
                            "humour_appropriateness": None,
                            "emotional_appropriateness": None,
                            "silence_decision": None,
                            "unintended_action_dispatch": None,
                        },
                    }
                    if voice.last_provider_failure:
                        row["provider_failure"] = voice.last_provider_failure
                    if voice.last_provider_fallbacks:
                        row["fallback_models_tried"] = voice.last_provider_fallbacks
                except Exception as exc:
                    elapsed = round((time.perf_counter() - started) * 1000, 1)
                    row = {
                        "probe": probe_name,
                        "provider": name,
                        "system_policy_sha256": prompt_hash,
                        "response": None,
                        "latency_ms": elapsed,
                        "status": "could_not_test",
                        "error_type": type(exc).__name__,
                    }
                report["probes"].append(row)
        for name in providers:
            results = [row for row in report["probes"] if row["provider"] == name]
            if name not in report["providers"]:
                continue
            if results:
                report["providers"][name]["status"] = (
                    "completed" if all(row["status"] == "completed" for row in results)
                    else "partial" if any(row["status"] == "completed" for row in results)
                    else "could_not_test"
                )
                report["providers"][name]["probes_completed"] = sum(row["status"] == "completed" for row in results)
                report["providers"][name]["probe_count"] = len(results)
    finally:
        voice.client.close()

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    report = run_provider_evaluation()
    print(json.dumps({"providers": report["providers"], "report": str(DEFAULT_REPORT)}, indent=2))
    return 0 if any(item.get("status") == "completed" for item in report["providers"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
