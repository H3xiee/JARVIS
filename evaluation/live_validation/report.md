# Phase 2.5 — Live Personality Validation Report

**Run date:** 2 December 2026 (Asia/Calcutta)  
**Scope:** live desktop conversations, direct provider comparison, voice pipeline and interruption evidence  
**Repository state:** all work remains local; no files were staged or committed, and nothing was pushed or published.

## Findings

- The desktop handled casual chat, a technical explanation, frustration, a correction, multi-turn fact retention, closure, silence, and a speech interruption. The observed transcript is in [`transcripts.md`](transcripts.md).
- The correction response was direct and appropriately uncertain; the assistant retained “Lantern” and “CSV”; the silence instruction produced no reply.
- The interruption handler logged a barge-in while PCM streaming and produced no later PCM chunks in the next log poll. Acoustic audibility and stop-to-silence time were not measured.
- Repetition was noticeable: “Sir” recurred, and JARVIS offered another activity after the user declined an earlier offer. A local, sentence-level decline guard now suppresses unrelated invitations before text/TTS output; regression tests pass. This patch was not loaded into the already-running desktop instance, so repeat that turn after restarting.
- The provider prompt history bug and Ollama failure-status bug were corrected locally and regression-tested.

## Provider results

Identical synthetic probes were sent to each direct provider, with a matched Lantern/CSV history turn:

- NVIDIA: 5/5 completed, using `nvidia/nemotron-3.5-bolt-e4b` for four probes and `nvidia/nemotron-3-ultra-550b-a55b` for context. The initial `nvidia/nemotron-3-nano-30b-a3b` candidate returned HTTP 410 before provider fallback.
- Groq: 5/5 completed, using `openai/gpt-oss-120b` for greeting and `qwen/qwen3.8-27b` for four other probes.
- Gemini: 0/5; HTTP 503 on all probes. This is an availability failure, not a personality score.
- Local Ollama/Qwen: 0/5; all calls returned the local SLM failure notice and are now correctly represented as unavailable.
- Anthropic was not included in this run; the earlier report marks it not configured.

The completed NVIDIA/Groq outputs were similar in greeting and contextual recall, while empathy and closure wording differed. Five short probes do not establish long-form character consistency. Full output and individual latencies are in [`provider_comparison.md`](provider_comparison.md) and [`../results/live_provider_comparison.json`](../results/live_provider_comparison.json).

## Human evaluation and voice

No independent human score was recorded. The ten-dimension rubric is ready in [`human_scorecard.md`](human_scorecard.md), but scores remain blank rather than fabricated. Fish Audio was reported ready at startup, and the runtime emitted 24 kHz PCM. Per-turn TTS provider/model, physical audibility, perceptual voice identity, and prosody were not confirmed. See [`voice_validation.md`](voice_validation.md).

## Tests executed

Command:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_personality_engine.py tests/test_conversation_evaluation.py tests/test_voice_engine.py -q
```

Result: **35 passed**, one upstream `aifc` deprecation warning under Python 3.13. This includes the new tests for identical provider history, Ollama failure status, declined-offer removal, and suppression before streamed speech. These are focused automated tests; they do not substitute for the outstanding human listening review or post-restart desktop check.

## Changed files

- [`narrative/personality_engine.py`](../../narrative/personality_engine.py) — remove an unrelated invitation after a clear decline from final and streamed text.
- [`narrative/personality_provider_evaluation.py`](../../narrative/personality_provider_evaluation.py) — send fixture history to providers and classify local SLM error notices as failures.
- [`tests/test_personality_engine.py`](../../tests/test_personality_engine.py) — decline guard regression tests for final text and streamed output.
- [`tests/test_conversation_evaluation.py`](../../tests/test_conversation_evaluation.py) — verify context is sent identically and local model failure is not counted as output.
- `evaluation/results/live_provider_comparison.json` — direct provider probe results.
- `evaluation/live_validation/` — transcripts, provider comparison, rubric, voice notes, repetition analysis, and this report.

## Readiness and limits

JARVIS is ready for **supervised** real-world conversation testing after a restart to load the local guard. It is not yet ready for a claim of validated voice quality or provider-independent personality. The next useful checks are the declined-offer desktop retest, human audio scorecard, per-turn provider/TTS metadata capture, and provider retries when Gemini and Ollama are available.
