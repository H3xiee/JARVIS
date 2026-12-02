"""Render human-readable Phase 1 artifacts from the repeatable JSON runs."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def _read(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def render() -> tuple[Path, Path]:
    classifier = _read("phase1_postfix_classifier.json")
    local = _read("phase1_final_local.json")
    voice = _read("phase1_voice_report.json")
    stream = _read("phase1_stream_report.json")
    interrupted = _read("phase1_stream_interrupt_report.json")

    lines = [
        "# JARVIS Phase 1 Conversation and Voice Evaluation",
        "",
        "## Deterministic conversation and routing checks",
        "",
        f"- Scenarios: {classifier['scenario_count']} across {len(classifier['category_summary'])} categories.",
        f"- Classifier pass: {classifier['passed']}/{classifier['scenario_count']} ({classifier['pass_rate']:.0%}).",
        f"- Intent accuracy: {classifier['intent_classification_accuracy']:.0%}; dispatch decision accuracy: {classifier['tool_dispatch_accuracy']:.0%}.",
        f"- Unintended Supervisor candidates: {classifier['unintended_tool_dispatches']}; tool executions: {classifier['tool_execution_count']}.",
        f"- Isolated fixture memory: {classifier['memory_retrieval_accuracy']:.0%} over {classifier['memory_scenarios_scored']} checks; production memory untouched.",
        "- Supervisor and tool execution were dry-run only; this does not certify end-to-end action execution.",
        "",
        "### Category results",
        "",
        "| Category | Passed | Total |",
        "|---|---:|---:|",
    ]
    for category, values in classifier["category_summary"].items():
        lines.append(f"| {category} | {values['passed']} | {values['total']} |")
    lines += ["", "### Confusion matrix", "", "Expected rows; predicted columns.", "", "```json",
              json.dumps(classifier["classification_confusion_matrix"], indent=2), "```", "",
              "### Local response probe", "",
              f"- Model: `{local['llm_model']}` via local Ollama; {local['passed']}/{local['scenario_count']} mechanical suite checks passed.",
              f"- No unexpected dispatch; {local['tool_execution_count']} tools executed. Production memory was untouched.",
              "- The one pre-fix response behavior failure was H40: the model added a follow-up invitation after the user closed. A dedicated closure classification and policy were then added; the focused regression test passes. The full local-model response probe was not rerun after that change.",
              "- Transcript quality scoring is not human semantic review. The small local model still showed repeated acknowledgements and some unnecessarily long answers. Read the transcripts before judging response quality.",
              "",
              "### Fish Audio and playback", "",
              f"- HTTP synthesis status: `{voice['status']}`; model `{voice['model']}`; {len(voice.get('samples', []))} delivery samples recorded.",
              f"- Live WebSocket stream: `{stream['status']}`, {stream['audio_frames']} PCM frames, first audio {stream['first_audio_ms_from_call_start']} ms, total {stream['total_stream_ms']} ms.",
              f"- Current interruption rerun: `{interrupted['status']}` ({interrupted.get('error_type') or 'no provider error'}); DNS prevented connecting, so interruption could not be verified in this rerun.",
              "- Saved sample playback completed through ffplay, but physical speaker output and acoustic text/audio alignment were not confirmed. Human listening review remains pending.",
              "- The provider accepted speed, volume, loudness normalization, temperature, and language normalization. Accent, configured voice identity beyond the reference, and precise sentence pause timing are not guaranteed controls.",
              "- Fish HTTP synthesis and streaming require network access and valid configured credentials. The current sandbox rerun could not resolve the Fish host.",
              "",
              "### Failure analysis and remaining limits", "",
              "- Baseline deterministic classifier: 18/40. Post-fix deterministic classifier: see the current classifier report above.",
              "- Fixed observed issues include quoted command text being treated as a request, contextual follow-ups, questions entering legacy action fast paths, memory over-retrieval, and an unclear conversation closure policy.",
              "- Automated 0–2 transcript style scores are proxies; response meaning, naturalness, and voice quality need human review.",
              "- Actual audio providers can fail or be unreachable. The configured runtime has no verified automatic fallback voice in this environment.",
              "- AgentBridge tests pass when run outside the sandbox (48/48). Sandboxed Windows asyncio loopback setup fails at socket startup, confirming an environment restriction. The current repository has no pytest integration marker and collects 48 tests in this file; there is no separately identifiable group of 15 integration tests in this checkout.",
              "- Read-only text operation works. Real-world conversation testing is ready for controlled human testing, with live voice and action paths requiring separate verification.",
              "",
              "### Reproduce", "",
              "```powershell",
              "python -m narrative.conversation_evaluation --output evaluation/results/phase1_postfix_classifier.json",
              "python -m narrative.voice_evaluation --stream",
              "python -m narrative.voice_evaluation --interrupt",
              "python -m pytest tests/test_conversation_evaluation.py tests/test_personality_engine.py tests/test_voice_engine.py tests/memory/test_memory_retrieval.py -q",
              "python evaluation/render_phase1_report.py",
              "```", "",
              "The voice commands call the configured Fish Audio provider. The conversation suite does not start tools or write production memory.", ""]
    scorecard = RESULTS / "phase1_scorecard.md"
    scorecard.write_text("\n".join(lines), encoding="utf-8")

    transcript_lines = ["# Phase 1 Local Model Transcripts", "",
                        f"Model: `{local['llm_model']}`. Responses are generated by a local-model dry run; no Supervisor or tools were invoked.", ""]
    for row in local["scenarios"]:
        transcript_lines += [f"## {row['scenario_id']} — {row['category']}", "",
                             f"**User:** {row['user_input']}", "",
                             f"**Classified:** `{row['actual_predicted_intent']}` (expected `{row['expected_intent']}`); Supervisor candidate `{row['supervisor_would_be_invoked']}`.", "",
                             f"**JARVIS:** {row['assistant_response'] or '[silent by speech policy]'}", ""]
    transcript_path = RESULTS / "phase1_transcripts.md"
    transcript_path.write_text("\n".join(transcript_lines), encoding="utf-8")
    return scorecard, transcript_path


if __name__ == "__main__":
    for path in render():
        print(path)
