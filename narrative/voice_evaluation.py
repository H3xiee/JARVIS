"""Small, explicit live-provider voice probe for the Phase 1 evaluation.

Only synthetic sentences are sent to Fish Audio. Audio and timing reports stay
under evaluation/results and never enter the six-store production memory.
"""

from __future__ import annotations

import hashlib
import json
import queue
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from core.config import get_config
from narrative.voice_engine import CallableTTSProvider, VoiceEngine, VoiceProfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "evaluation" / "results" / "voice_samples"
SAMPLE = "The check is complete. The local copy is ready for review."
DELIVERIES = ("calm", "precise", "warm", "firm", "wry")


def run_voice_probe(output_dir: Optional[Path] = None, *, playback: bool = False) -> dict:
    from narrative.jarvis_voice import JarvisVoice

    key = str(get_config("fish_audio_api_key", "") or "").strip()
    if key in {"YOUR_FISH_AUDIO_API_KEY_HERE", "NONE", "null"}:
        key = ""
    voice_id = str(get_config("fish_audio_voice_id", "") or "").strip()
    model = str(get_config("fish_audio_model", "s2.1-pro-free") or "s2.1-pro-free")
    base = {"model": model, "credential_available": bool(key), "voice_id_available": bool(voice_id)}
    if not key or not voice_id:
        return {
            **base,
            "status": "not_run_missing_configuration",
            "samples": [],
            "fallbacks": {"edge_tts_installed": _module_available("edge_tts"), "espeak_available": bool(shutil.which("espeak"))},
        }

    out = output_dir or DEFAULT_DIR
    out.mkdir(parents=True, exist_ok=True)
    voice = JarvisVoice.__new__(JarvisVoice)
    voice.fish_audio_available = True
    voice.fish_audio_key = key
    voice.fish_audio_model = model
    voice.fish_audio_voice_id = voice_id
    voice.voice_engine = VoiceEngine(
        CallableTTSProvider(lambda *_: None),
        profile=VoiceProfile(language="en-GB"),
    )
    import httpx
    voice.client = httpx.Client(timeout=30.0)
    samples = []
    for delivery in DELIVERIES:
        prosody = voice.voice_engine.prosody.resolve(delivery)
        started = time.perf_counter()
        audio = voice._synthesize_fish_audio(SAMPLE, prosody=prosody)
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        if audio:
            path = out / f"fish_{delivery}.mp3"
            path.write_bytes(audio)
            samples.append({
                "delivery": delivery,
                "status": "synthesized",
                "file": str(path.relative_to(ROOT)).replace("\\", "/"),
                "bytes": len(audio),
                "sha256": hashlib.sha256(audio).hexdigest(),
                "synthesis_latency_ms": latency_ms,
                "requested_controls": {
                    "speed": prosody.speed,
                    "volume_db": prosody.volume_db,
                    "temperature": prosody.temperature,
                    "language_normalization": "en-GB",
                },
                "provider_confirmed_controls": ["speed", "volume", "normalize_loudness", "temperature", "language normalization"],
                "unsupported_or_not_guaranteed": ["accent", "voice identity beyond configured reference voice", "sentence pause timing"],
                "playback_latency_ms": None,
                "human_listening_review": "pending",
            })
        else:
            samples.append({"delivery": delivery, "status": "synthesis_failed", "synthesis_latency_ms": latency_ms})
    voice.client.close()
    playback_result = {"status": "not_requested", "player_startup_ms": None, "player_process_ms": None}
    if playback:
        player = shutil.which("ffplay")
        calm = next((item for item in samples if item["delivery"] == "calm" and item["status"] == "synthesized"), None)
        if not player or not calm:
            playback_result["status"] = "unavailable"
        else:
            sample_path = ROOT / calm["file"]
            started = time.perf_counter()
            process = subprocess.Popen(
                [player, "-nodisp", "-autoexit", "-loglevel", "quiet", str(sample_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            playback_result["player_startup_ms"] = round((time.perf_counter() - started) * 1000, 1)
            code = process.wait(timeout=30.0)
            playback_result["player_process_ms"] = round((time.perf_counter() - started) * 1000, 1)
            playback_result["status"] = "player_completed" if code == 0 else f"player_exit_{code}"
            calm["playback_latency_ms"] = playback_result["player_startup_ms"]
            calm["playback_status"] = playback_result["status"]
    report = {
        **base,
        "status": "completed" if all(item["status"] == "synthesized" for item in samples) else "partial_or_failed",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "synthetic_text": SAMPLE,
        "samples": samples,
        "playback": playback_result,
        "fallbacks": {
            "edge_tts_installed": _module_available("edge_tts"),
            "offline_espeak_available": bool(shutil.which("espeak")),
            "fallback_behavior_covered_by_tests": True,
        },
        "limitations": [
            "This probe measures synthesis latency and saves MP3 samples; it does not measure speaker playback latency.",
            "Accent, perceived identity, pronunciation, pacing quality, and expressiveness require a listener review.",
            "Fish Audio delivery fields are requested settings; the API response does not prove the resulting acoustic quality.",
        ],
    }
    report_path = out.parent / "phase1_voice_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _module_available(name: str) -> bool:
    from importlib.util import find_spec
    try:
        return find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def play_saved_calm_sample() -> dict:
    """Play the existing calm sample once; makes no provider request."""
    report_path = DEFAULT_DIR.parent / "phase1_voice_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    calm = next((item for item in report.get("samples", []) if item.get("delivery") == "calm"), None)
    player = shutil.which("ffplay")
    if not calm or calm.get("status") != "synthesized" or not player:
        return {"status": "unavailable"}
    sample_path = ROOT / calm["file"]
    started = time.perf_counter()
    process = subprocess.Popen(
        [player, "-nodisp", "-autoexit", "-loglevel", "quiet", str(sample_path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    startup_ms = round((time.perf_counter() - started) * 1000, 1)
    code = process.wait(timeout=30.0)
    playback = {
        "status": "player_completed" if code == 0 else f"player_exit_{code}",
        "player_startup_ms": startup_ms,
        "player_process_ms": round((time.perf_counter() - started) * 1000, 1),
        "physical_output_confirmed": False,
    }
    calm["playback_latency_ms"] = startup_ms
    calm["playback_status"] = playback["status"]
    calm["human_listening_review"] = "pending"
    report["playback"] = playback
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return playback


def run_live_stream_probe(*, interrupt_after_first_audio: bool = False) -> dict:
    """Stream two synthetic sentences through the actual Fish live WebSocket."""
    from narrative.jarvis_voice import JarvisVoice, HAS_WEBSOCKET_TTS

    key = str(get_config("fish_audio_api_key", "") or "").strip()
    if key in {"YOUR_FISH_AUDIO_API_KEY_HERE", "NONE", "null"}:
        key = ""
    voice_id = str(get_config("fish_audio_voice_id", "") or "").strip()
    model = str(get_config("fish_audio_model", "s2.1-pro-free") or "s2.1-pro-free")
    if not key or not voice_id:
        return {"status": "not_run_missing_configuration"}
    if not HAS_WEBSOCKET_TTS:
        return {"status": "not_run_missing_websocket_dependencies"}

    voice = JarvisVoice.__new__(JarvisVoice)
    voice.fish_audio_available = True
    voice.fish_audio_key = key
    voice.fish_audio_model = model
    voice.fish_audio_voice_id = voice_id
    voice.fish_audio_ws_url = "wss://api.fish.audio/v1/tts/live"
    voice._warm_fish_ws_lock = threading.RLock()
    voice._warm_fish_ws = None
    voice._fish_ws_unhealthy_until = 0.0
    voice._interrupted = threading.Event()
    voice._playback_lock = threading.Lock()
    voice._current_player_proc = None
    voice.voice_engine = VoiceEngine(
        CallableTTSProvider(lambda *_: None), profile=VoiceProfile(language="en-GB")
    )
    clauses = []
    interrupt = threading.Event()
    frames = 0
    audio_bytes = 0
    first_audio_ms = None
    sample_rate = None
    start = time.perf_counter()
    error = None
    try:
        source = queue.Queue() if interrupt_after_first_audio else [
            "The check is complete.", "The local copy is ready for review."
        ]
        if interrupt_after_first_audio:
            source.put("The check is complete.")
        stream = voice.stream_fish_audio_pcm(
            source,
            is_interrupted_fn=interrupt.is_set,
            on_clause_sent=clauses.append,
            response={"delivery": "precise", "emotion": "neutral", "priority": "normal", "should_speak": True},
        )
        for pcm, rate in stream:
            if pcm:
                frames += 1
                audio_bytes += len(pcm)
                sample_rate = rate
                if first_audio_ms is None:
                    first_audio_ms = round((time.perf_counter() - start) * 1000, 1)
                if interrupt_after_first_audio:
                    interrupt.set()
                    break
        if interrupt_after_first_audio:
            stream.close()
    except Exception as exc:
        error = type(exc).__name__
    finally:
        voice.close_warm_fish_ws()
    report = {
        "status": "completed" if error is None and frames > 0 else "failed_or_no_audio",
        "model": model,
        "delivery": "precise",
        "interrupted_after_first_audio": interrupt_after_first_audio and first_audio_ms is not None,
        "sent_text_clauses": clauses,
        "expected_text_clauses": ["The check is complete.", "The local copy is ready for review."],
        "audio_frames": frames,
        "audio_bytes": audio_bytes,
        "sample_rate": sample_rate,
        "first_audio_ms_from_call_start": first_audio_ms,
        "total_stream_ms": round((time.perf_counter() - start) * 1000, 1),
        "error_type": error,
        "playback_tested": False,
        "text_audio_sync_review": "clause send callbacks and PCM arrival were captured; acoustic alignment requires listening review",
    }
    report_name = "phase1_stream_interrupt_report.json" if interrupt_after_first_audio else "phase1_stream_report.json"
    report_path = DEFAULT_DIR.parent / report_name
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--playback", action="store_true", help="Play the saved calm sample once through ffplay")
    parser.add_argument("--stream", action="store_true", help="Run two synthetic clauses through Fish live WebSocket")
    parser.add_argument("--interrupt", action="store_true", help="Interrupt the live stream after its first audio frame")
    args = parser.parse_args()
    if sum((args.playback, args.stream, args.interrupt)) > 1:
        parser.error("choose only one of --playback, --stream, or --interrupt")
    result = (
        play_saved_calm_sample() if args.playback else
        run_live_stream_probe(interrupt_after_first_audio=True) if args.interrupt else
        run_live_stream_probe() if args.stream else
        run_voice_probe()
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
