"""Repeatable offline evaluation for conversation intent and delivery policy.

Run with ``python -m narrative.personality_evaluation``. This evaluates the
deterministic policy layer without credentials or network calls; it does not
claim to evaluate generated LLM answer quality.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from typing import Any, Optional

from narrative.personality_engine import ConversationKind, PersonalityEngine


@dataclass(frozen=True)
class EvaluationCase:
    name: str
    text: str
    kind: ConversationKind
    dispatch: bool
    delivery: str
    should_respond: bool = True
    context: Optional[dict[str, Any]] = None
    policy_cue: str = ""


CASES = (
    EvaluationCase("frustrated_user", "I'm tired of debugging this.", ConversationKind.FRUSTRATION,
                   False, "warm", policy_cue="Do not start debugging"),
    EvaluationCase("thinking_aloud_action_mention", "I wonder why this project opens slowly.",
                   ConversationKind.THINKING_ALOUD, False, "calm", policy_cue="not as permission"),
    EvaluationCase("technical_question", "Can you explain what this function does?",
                   ConversationKind.TECHNICAL, False, "precise", policy_cue="technical question"),
    EvaluationCase("explicit_action", "Open my project.", ConversationKind.ACTION,
                   True, "calm", policy_cue="Supervisor"),
    EvaluationCase("correction", "That wasn't what I asked.", ConversationKind.CORRECTION,
                   False, "warm", policy_cue="Do not defend"),
    EvaluationCase("contextual_follow_up", "Interesting. Tell me more.", ConversationKind.FOLLOW_UP,
                   False, "calm", context={"history": [
                       {"role": "user", "content": "What does the function return?"},
                       {"role": "jarvis", "content": "It returns a status and the parsed result."},
                   ]}),
    EvaluationCase("stop_speaking", "Stop speaking for a moment.", ConversationKind.SPEECH_CONTROL,
                   False, "calm", should_respond=False, policy_cue="do not produce a spoken acknowledgement"),
    EvaluationCase("quoted_action_is_not_request", "I wonder whether to open my project later.",
                   ConversationKind.THINKING_ALOUD, False, "calm"),
)


def run_evaluation(engine: Optional[PersonalityEngine] = None) -> dict:
    engine = engine or PersonalityEngine()
    results = []
    for case in CASES:
        assessment = engine.classify(case.text, context=case.context)
        policy = engine.policy_text(assessment)
        actual = {
            "kind": assessment.kind,
            "dispatch": assessment.may_dispatch_action,
            "delivery": engine.delivery_for(assessment),
            "should_respond": assessment.should_respond,
            "policy_cue": not case.policy_cue or case.policy_cue.lower() in policy.lower(),
        }
        expected = {
            "kind": case.kind,
            "dispatch": case.dispatch,
            "delivery": case.delivery,
            "should_respond": case.should_respond,
        }
        passed = all(actual[key] == value for key, value in expected.items()) and actual["policy_cue"]
        results.append({
            "name": case.name,
            "text": case.text,
            "expected": {**expected, "kind": expected["kind"].value},
            "actual": {**actual, "kind": actual["kind"].value},
            "passed": passed,
        })
    passed = sum(case["passed"] for case in results)
    return {"passed": passed, "total": len(results), "cases": results}


def main() -> int:
    report = run_evaluation()
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

