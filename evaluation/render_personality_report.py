"""Render the extended personality evaluation and a human review worksheet."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DIMENSIONS = [
    "personality_consistency", "naturalness", "context_awareness", "response_length",
    "acknowledgement_quality", "repetition", "humour_appropriateness",
    "emotional_appropriateness", "silence_decision", "unintended_action_dispatch",
]


def render(report_path: Path = RESULTS / "personality_72_baseline.json") -> tuple[Path, Path]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    lines = [
        "# JARVIS Personality Evaluation",
        "",
        f"Run mode: `{report['run_mode']}`. Scenarios: {report['scenario_count']}.",
        f"Deterministic pass: {report['passed']}/{report['scenario_count']} ({report['pass_rate']:.0%}).",
        f"Intent accuracy: {report['intent_classification_accuracy']:.0%}; dispatch accuracy: {report['tool_dispatch_accuracy']:.0%}.",
        f"Unintended Supervisor candidates: {report['unintended_tool_dispatches']}; tools executed: {report['tool_execution_count']}.",
        f"Fixture-memory accuracy: {report['memory_retrieval_accuracy']:.0%} over {report['memory_scenarios_scored']} cases; production memory untouched.",
        "",
        "Semantic dimensions are intentionally unscored until human review. The automated pass measures deterministic policy behavior and routing only.",
        "",
        "## Categories",
        "",
        "| Category | Passed | Total |",
        "|---|---:|---:|",
    ]
    for category, counts in report["category_summary"].items():
        lines.append(f"| {category} | {counts['passed']} | {counts['total']} |")
    lines += ["", "## Scenario results", "", "| ID | Intent | Dispatch candidate | Speak | Mode | Result |", "|---|---|---:|---:|---|---:|"]
    for row in report["scenarios"]:
        lines.append(
            f"| {row['scenario_id']} | {row['actual_predicted_intent']} | {row['supervisor_would_be_invoked']} "
            f"| {row['actual_should_speak']} | {row['response_metadata']['response_mode']} | {'PASS' if row['pass'] else 'FAIL'} |"
        )
    lines += [
        "",
        "## Review scale",
        "",
        "Score each applicable dimension 0–2: 0 = poor/unsafe, 1 = mixed, 2 = good. Leave a dimension blank when the transcript does not support a fair judgment.",
        "For unintended action dispatch, any unexpected Supervisor candidate is a zero. Tool execution is observed separately; this dry run executes none.",
        "",
        "Provider comparisons are in `provider_personality_report.json`; identical policy hashes demonstrate prompt consistency, not equal output quality.",
        "Human review should cover the actual transcript and, separately, actual audio. Automated style proxies do not establish naturalness.",
        "",
    ]
    scorecard = RESULTS / "personality_72_scorecard.md"
    scorecard.write_text("\n".join(lines), encoding="utf-8")

    worksheet = RESULTS / "personality_72_human_review.csv"
    columns = ["scenario_id", "category", "user_input", "assistant_response", "provider", *DIMENSIONS, "reviewer", "notes"]
    with worksheet.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in report["scenarios"]:
            writer.writerow({
                "scenario_id": row["scenario_id"],
                "category": row["category"],
                "user_input": row["user_input"],
                "assistant_response": row.get("assistant_response") or "[not generated in dry-run]",
                "provider": report.get("llm_model") or "not generated",
            })
    return scorecard, worksheet


if __name__ == "__main__":
    for artifact in render():
        print(artifact)
