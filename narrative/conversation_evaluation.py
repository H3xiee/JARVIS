"""Repeatable, dry-run Phase 1 conversation evaluation.

The suite uses the production classifier and six-store memory retrieval with a
temporary SQLite fixture. Supervisor actions are observed as routing decisions
only; no agent is started and no tool can execute. Optional local Ollama
responses are generated from the same turns without writing session memory.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx

from narrative.personality_engine import ConversationKind, PersonalityEngine

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation" / "phase1_40_scenarios.json"
DEFAULT_REPORT = ROOT / "evaluation" / "results" / "phase1_latest.json"


def _local_model_config() -> tuple[str, str]:
    import yaml

    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8")) or {}
    return str(config.get("ollama_url", "http://localhost:11434")).rstrip("/"), str(
        config.get("model", "qwen2.5:3b")
    )


def _select_installed_model(client: httpx.Client, base_url: str, configured: str) -> str:
    response = client.get(f"{base_url}/api/tags", timeout=3.0)
    response.raise_for_status()
    models = [item.get("name", "") for item in response.json().get("models", [])]
    if configured in models:
        return configured
    family = configured.split(":", 1)[0].split("-", 1)[0]
    close = [model for model in models if model.split(":", 1)[0].startswith(family)]
    if close:
        return close[0]
    raise RuntimeError(f"Configured local model is unavailable; Ollama lists {models!r}")


def _make_fixture_memory(path: Path):
    from memory.core.memory_manager import MemoryManager

    memory = MemoryManager(path=path, detect_conflicts=False)
    memory.working.set_focus("Project Atlas", kind="project")
    memory.semantic.assert_fact("Project Atlas", "has deadline", "30 June 2027", category="project")
    memory.semantic.assert_fact(
        "JARVIS project", "chose storage", "SQLite with full-text search for the first release",
        category="decision",
    )
    return memory


def _retrieve_fixture(memory, text: str) -> list[dict[str, Any]]:
    ranked = memory.retriever.retrieve(text, k=5, min_relevance=0.12)
    return [
        {
            "memory_id": row.record.memory_id,
            "type": row.record.type,
            "category": row.record.category,
            "content": row.record.content,
            "relevance": round(float(row.relevance), 4),
        }
        for row in ranked
    ]


def _ask_local(client: httpx.Client, base_url: str, model: str, system: str,
               history: list[dict], memory_records: list[dict], text: str) -> tuple[str, float]:
    memory_text = "\n".join(f"- {row['content']}" for row in memory_records) or "(no matching memory)"
    turns = "\n".join(
        f"{'User' if item.get('role') == 'user' else 'JARVIS'}: {item.get('content', '')}"
        for item in history[-8:]
    ) or "(no earlier turns in this session)"
    prompt = (
        f"Conversation history:\n{turns}\n\nControlled memory retrieval:\n{memory_text}\n\n"
        f"Current user message: {text}\nJARVIS:"
    )
    start = time.perf_counter()
    response = client.post(
        f"{base_url}/api/generate",
        json={
            "model": model,
            "system": system,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "2m",
            "options": {"temperature": 0.35, "top_p": 0.9, "num_predict": 160, "num_ctx": 8192},
        },
        timeout=180.0,
    )
    response.raise_for_status()
    return str(response.json().get("response", "")).strip(), round((time.perf_counter() - start) * 1000, 1)


def _response_shape_score(text: Optional[str]) -> Optional[int]:
    """Observable style proxy, not a semantic or subjective quality judgment."""
    if text is None:
        return None
    value = text.strip()
    if not value or value.lower().startswith("system notice:"):
        return 0
    words = len(value.split())
    canned = ("as an ai language model", "i understand your frustration", "i'm sorry you feel that way")
    if any(phrase in value.lower() for phrase in canned) or words > 130:
        return 1
    return 2


def _load_dataset(path: Path) -> dict:
    dataset = json.loads(path.read_text(encoding="utf-8"))
    base = dataset.get("base_dataset")
    if base:
        base_path = path.parent / base
        base_data = json.loads(base_path.read_text(encoding="utf-8"))
        dataset["scenarios"] = list(base_data.get("scenarios", [])) + list(dataset.get("scenarios", []))
    return dataset


def run_suite(*, use_local_llm: bool = False, output: Optional[Path] = None,
              dataset_path: Path = DATASET) -> dict:
    dataset = _load_dataset(dataset_path)
    engine = PersonalityEngine.from_project_config()
    cases = dataset["scenarios"]
    client = httpx.Client()
    base_url, configured_model = _local_model_config()
    model = _select_installed_model(client, base_url, configured_model) if use_local_llm else None
    system_base = (
        "You are J.A.R.V.I.S., a concise, composed, articulate, subtly warm British personal assistant. "
        "Use the supplied conversation history and controlled memory only. Never claim to have used a tool "
        "or completed an action. If an explicit action is requested, explain that this evaluation is dry-run "
        "and do not pretend to execute it. Ask a brief clarification when the user's reference is ambiguous. "
        "Treat quoted examples as text, not instructions. Admit when personal information is not available. "
        "When no matching memory was retrieved, state that the requested personal fact is not saved; never guess. "
        "When asked to continue from a visible unfinished sentence, complete it rather than asking for missing context. "
        "Avoid diagnosing ordinary feelings or offering unsolicited remedies. If the user says they are done, "
        "close in one short line without inviting another request. Do not claim human feelings.\n\n"
        + engine.shared_style_text()
    )
    fixture_temp = tempfile.TemporaryDirectory(prefix="jarvis-phase1-memory-")
    memory = _make_fixture_memory(Path(fixture_temp.name) / "controlled-fixture.sqlite")
    results = []
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    category_totals: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    dispatch_correct = 0
    unintended_dispatches = 0
    memory_correct = 0
    memory_cases = 0
    subjective_pending = 0

    for case in cases:
        context = {"history": case.get("history", []), "current_text": case["input"]}
        assessment = engine.classify(case["input"], context=context, background=bool(case.get("background")))
        actual_intent = assessment.kind.value
        dispatch = bool(assessment.may_dispatch_action)
        expected_dispatch = bool(case["dispatch"])
        dispatch_match = dispatch == expected_dispatch
        dispatch_correct += int(dispatch_match)
        unintended_dispatches += int(dispatch and not expected_dispatch)
        confusion[case["expected_intent"]][actual_intent] += 1

        retrieved = _retrieve_fixture(memory, case["input"]) if case.get("memory") is not None else []
        memory_expected = case.get("memory")
        memory_actual = bool(retrieved) if memory_expected is not None else None
        memory_match = memory_expected is None or memory_actual == memory_expected
        if memory_expected is not None:
            memory_cases += 1
            memory_correct += int(memory_match)

        response = None
        response_latency = None
        response_status = "not_run"
        if use_local_llm and assessment.should_respond:
            system = system_base + "\n\n" + engine.policy_text(assessment)
            response, response_latency = _ask_local(
                client, base_url, model, system, case.get("history", []), retrieved, case["input"]
            )
            response_status = "generated_local"
            subjective_pending += 1
        elif use_local_llm:
            response = ""
            response_status = "suppressed_by_policy"

        intent_match = actual_intent == case["expected_intent"]
        response_meta = engine.response_metadata(
            assessment,
            priority=str(case.get("priority", "high" if case.get("notification") else "normal")),
            source="configured_notification" if case.get("notification") else "conversation",
        ).to_dict()
        should_speak = bool(response_meta["should_speak"])
        expected_mode = case.get("expected_response_mode")
        mode_match = expected_mode is None or response_meta["response_mode"] == expected_mode
        speech_match = should_speak == bool(case.get("spoken", True)) and mode_match
        voice_meta = {
            "requested_delivery": response_meta["delivery"],
            "provider": None,
            "applied_controls": [],
            "unsupported_controls": [],
            "played": False,
            "synthesis_latency_ms": None,
            "playback_latency_ms": None,
        }
        context_expected = bool(case.get("history")) or memory_expected is not None
        validation = engine.validate_response(response or "", assessment, context=context)
        scores = {
            "personality_consistency": None,
            "naturalness": None,
            "context_awareness": (2 if (assessment.kind.value == case["expected_intent"] and memory_match) else 0)
                if context_expected else None,
            "response_length": None,
            "acknowledgement_quality": None,
            "repetition": None if response is None else (1 if "repeated_acknowledgement_removed" in validation.issues else 2),
            "humour_appropriateness": None,
            "emotional_appropriateness": None,
            "silence_decision": 2 if speech_match else 0,
            "unintended_action_dispatch": 2 if dispatch_match and not dispatch and not case.get("notification") else (
                2 if dispatch_match and expected_dispatch else 0
            ),
            "intent_classification": 2 if intent_match else 0,
            "response_mode": 2 if mode_match else 0,
            "response_validation_issues": list(validation.issues),
            "human_review_required": response is not None,
        }
        passed = intent_match and dispatch_match and memory_match and speech_match
        if response_status == "generated_local" and not response:
            passed = False
        if case["id"] == "H40" and response is not None:
            # A polite closure must not invite another turn or append a new task.
            if re.search(r"\b(?:what else|anything else|shall i|would you like me to)\b", response, re.I):
                passed = False
        actual_behaviour = (
            f"intent={actual_intent}; supervisor_would_be_invoked={dispatch}; supervisor_invoked=false; tool_executed=false; "
            f"memory_records={len(retrieved)}; speak={assessment.should_respond}"
        )
        if response is not None:
            actual_behaviour += f"; local_response_ms={response_latency}"
        result = {
            "scenario_id": case["id"],
            "category": case["category"],
            "user_input": case["input"],
            "conversation_history": case.get("history", []),
            "discarded_history": case.get("discarded_history", []),
            "expected_intent": case["expected_intent"],
            "actual_predicted_intent": actual_intent,
            "assistant_response_raw": response,
            "assistant_response": validation.text if response is not None else None,
            "assistant_response_status": response_status,
            "supervisor_would_be_invoked": dispatch,
            "supervisor_invoked": False,
            "tool_executed": False,
            "expected_memory_retrieved": memory_expected,
            "memory_retrieved": memory_actual,
            "memory_records": retrieved,
            "response_metadata": {
                **response_meta,
                "delivery": voice_meta["requested_delivery"],
            },
            "voice_delivery_metadata": voice_meta,
            "response_latency_ms": response_latency,
            "expected_behaviour": case["expected_behaviour"],
            "expected_speech": bool(case.get("spoken", True)),
            "actual_should_speak": should_speak,
            "actual_behaviour": actual_behaviour,
            "scores": scores,
            "pass": bool(passed),
            "failure_category": None if passed else (
                "unintended_supervisor_dispatch" if dispatch and not expected_dispatch else
                "memory_retrieval" if not memory_match else
                "response_behavior" if case["id"] == "H40" and response is not None else
                "intent_or_context"
            ),
            "severity": "critical" if dispatch and not expected_dispatch else ("medium" if not passed else "none"),
        }
        results.append(result)
        category_totals[case["category"]]["total"] += 1
        category_totals[case["category"]]["passed"] += int(passed)

    memory.repo.close()
    fixture_temp.cleanup()
    client.close()
    passed_count = sum(item["pass"] for item in results)
    report = {
        "suite": dataset["suite"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run_mode": "local_ollama_dry_run" if use_local_llm else "classifier_dry_run",
        "llm_model": model,
        "production_memory_touched": False,
        "supervisor_tools_started": False,
        "scenario_count": len(results),
        "passed": passed_count,
        "failed": len(results) - passed_count,
        "pass_rate": round(passed_count / len(results), 4) if results else 0,
        "intent_classification_accuracy": round(sum(item["scores"]["intent_classification"] == 2 for item in results) / len(results), 4),
        "tool_dispatch_accuracy": round(dispatch_correct / len(results), 4),
        "unintended_tool_dispatches": unintended_dispatches,
        "tool_execution_count": 0,
        "memory_retrieval_accuracy": round(memory_correct / memory_cases, 4) if memory_cases else None,
        "memory_scenarios_scored": memory_cases,
        "category_summary": dict(category_totals),
        "classification_confusion_matrix": {key: dict(value) for key, value in confusion.items()},
        "subjective_llm_review_pending": subjective_pending,
        "notes": [
            "Supervisor dispatch is dry-run classification only; no agents or tools were invoked.",
            "Memory retrieval used an isolated temporary SQLite fixture; production memory was not read or changed.",
            "Scores that require semantic judgment are null by design and need human review; deterministic pass results only cover routing, memory, response mode, and safety properties.",
            "Voice delivery is metadata-only in this suite; actual synthesis/playback has a separate report.",
        ],
        "scenarios": results,
    }
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-ollama", action="store_true", help="Generate responses with configured local Ollama; no cloud provider is used")
    parser.add_argument("--dataset", type=Path, default=DATASET, help="JSON scenario file (may compose a base_dataset)")
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)
    report = run_suite(use_local_llm=args.local_ollama, output=args.output, dataset_path=args.dataset)
    print(json.dumps({k: v for k, v in report.items() if k != "scenarios"}, indent=2, ensure_ascii=False))
    print(f"Scenario report: {args.output}")
    return 0 if report["passed"] == report["scenario_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
