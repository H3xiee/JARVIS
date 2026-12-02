# Desktop Voice Validation

## Observed

- At startup, the desktop log reported Fish Audio available and streaming-ready.
- During several completed assistant turns, the runtime emitted 24 kHz PCM chunks. This confirms audio data reached the playback pipeline; the per-turn TTS provider/model was not logged alongside each answer.
- During the long technical answer, the runtime logged `Barge-in detected during audio playback` when the user said “Stop speaking for a moment.” The next log poll had no additional PCM chunks or turn-completion line. The visible transcript showed no spoken stop acknowledgement.
- A “Please remain silent” instruction produced no assistant reply in the desktop conversation.
- Text-only operation remains available through the desktop message display; this validation did not toggle a text-only setting or independently exercise a provider outage fallback in the UI.

## Not verified by a human listener

- Whether sound was physically audible from the selected Windows output device.
- Whether one Fish Audio voice identity remained perceptually identical across all five delivery contexts.
- Whether prosody changed appropriately between casual, technical, frustration, and confirmation turns.
- Whether the final sample stopped at the speaker immediately, rather than only ceasing at the PCM producer. The log confirms pipeline interruption, not acoustic tail latency.
- Text/audio alignment at sentence level. PCM was observed but no audio-to-text timestamp map was captured.

## Voice result

Interruption handling is supported by a direct runtime event and cessation of subsequent PCM log output. Real-world voice quality and delivery remain unscored. Do not treat “streaming-ready” or PCM emission as proof of audible output or natural prosody.

## Manual completion steps

1. Restore the JARVIS window and select the expected Windows output device.
2. Play one casual line, one technical explanation, one frustration response, and one confirmation; note the audible voice identity and delivery for each.
3. Start a longer answer, say “Stop speaking for a moment” while it is playing, and record whether sound stops, how quickly, and whether displayed text stays consistent with the audio already heard.
4. Repeat the same scenarios with text-only output enabled and confirm the transcript remains usable.
5. Enter listener observations in `human_scorecard.md`; record the device and date here before treating voice validation as complete.
