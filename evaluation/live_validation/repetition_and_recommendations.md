# Repetition Analysis and Recommendations

## Repetition observed

Across the casual exchange and the context-setting turn, the assistant repeatedly used “Sir” and appended a follow-up offer or question. The clearest example is the second casual reply: after the user declined a quiet environment and said tea would do, JARVIS offered playlists and ambient sounds. This is a repeated behaviour in live outputs, not merely a style concern inferred from prompt text.

The closure “Good, Sir. Standing by.” was concise and stopped the conversation, though the repeated title remained. No repetitive acknowledgement was observed in the correction reply. Five synthetic direct-provider probes are too small to support frequency estimates or robust phrase-level conclusions.

## Defects and limitations

1. **Live restraint defect — fixed locally, pending desktop recheck:** unsolicited invitations continued after a user declined an offer. A narrow guard now removes invitation sentences after a clear decline before they enter the displayed stream or TTS. Regression tests cover the final answer and sentence-streamed output. The desktop process used for the live transcript predates this edit, so restart JARVIS and repeat the turn before treating the fix as live-verified.
2. **Missing per-turn observability:** the desktop conversation did not capture provider/model, selected response mode, personality metadata, final fallback provider, or a TTS correlation ID beside each message. This prevented exact attribution for desktop answers.
3. **Audio evidence ceiling:** pipeline PCM and barge-in logs were available; human audibility and perceived prosody were not captured.
4. **Evaluation harness history bug:** provider probe history was recorded but omitted from the actual prompt. Corrected locally; the context probe now sends identical fixture history to each provider and a regression test verifies it.
5. **False local success in harness:** Ollama failure notice text was counted as a completed response. Corrected locally; provider failure notices now result in `could_not_test`, with a regression test.
6. **Availability:** Gemini returned HTTP 503 on all five calls, and local Qwen returned a local model failure notice on all five. These are not personality failures.

## Prioritised next steps

1. Add lightweight per-turn telemetry to the local desktop transcript: actual provider and model after fallback, response mode, delivery metadata, dispatch decision, TTS provider, and a shared text/audio turn ID. Do not log credentials or full private configuration.
2. Restart JARVIS and repeat the declined-offer turn to confirm the local guard in the running desktop, then retain a positive case where a follow-up question is useful.
3. Complete human audio review with the same output device and capture stop-to-silence delay, perceived voice continuity, and text/audio alignment.
4. Retry Gemini and Ollama only when service availability is restored; compare identical prompts and retain HTTP/local error evidence separately.
5. Repeat the provider scenarios across longer multi-turn conversations before claiming provider-independent character consistency.

## Readiness

The assistant is ready for supervised real-world conversation testing after restarting to load the local restraint fix: the desktop handled the tested conversational, technical, correction, context, closure, silence, and interruption flows. It is not yet ready to claim fully validated voice quality or provider-consistent personality. Both evaluation-harness defects and the observed unsolicited-offer defect are fixed locally with focused tests; the desktop recheck, human audio ratings, and missing live metadata remain open.
