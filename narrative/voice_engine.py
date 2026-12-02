"""Provider-neutral speech preparation and synthesis boundary.

Playback remains owned by JarvisVoice and the desktop's existing playback
controller. This module prepares and synthesizes audio; it does not duplicate
queueing, cancellation, or device playback.
"""

from __future__ import annotations

import re
from datetime import date
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Protocol


@dataclass(frozen=True)
class VoiceProfile:
    identity: str = "original_jarvis_voice"
    language: str = "en-GB"
    accent: str = "british_received_pronunciation"
    pitch: str = "low_mid"
    resonance: str = "rich"
    texture: str = "smooth"
    articulation: str = "precise"
    pace: str = "measured"
    warmth: str = "moderate"

    @classmethod
    def from_mapping(cls, value: Optional[Mapping[str, object]]) -> "VoiceProfile":
        if not isinstance(value, Mapping):
            return cls()
        return cls(**{key: str(value[key]) for key in cls.__dataclass_fields__ if key in value})


@dataclass(frozen=True)
class Prosody:
    delivery: str = "calm"
    rate: str = "+0%"
    pitch: str = "-2Hz"
    speed: float = 0.96
    volume_db: float = 0.0
    temperature: float = 0.68
    supported_controls: tuple[str, ...] = ()


@dataclass(frozen=True)
class SpeechRequest:
    text: str
    delivery: str = "calm"
    pronunciation: Mapping[str, str] = field(default_factory=dict)
    response: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SynthesisResult:
    audio: bytes
    provider: str
    applied_controls: tuple[str, ...] = ()
    unsupported_controls: tuple[str, ...] = ()


class TTSProvider(Protocol):
    name: str
    supported_controls: tuple[str, ...]

    def synthesize(self, text: str, prosody: Prosody,
                   response: Mapping[str, Any]) -> Optional[bytes | SynthesisResult]: ...


class CallableTTSProvider:
    """Adapter for the repository's existing, ordered TTS fallback chain."""

    def __init__(self, callback: Callable[[str, Prosody, Mapping[str, Any]], Optional[bytes | SynthesisResult]], *, name: str = "jarvis-fallback"):
        self._callback = callback
        self.name = name
        # The adapter covers Fish Audio and Edge TTS fallbacks. SynthesisResult
        # reports which controls the provider selected for this actual audio.
        self.supported_controls = ("speed", "volume", "expressiveness", "rate", "pitch")

    def synthesize(self, text: str, prosody: Prosody,
                   response: Mapping[str, Any]) -> Optional[bytes | SynthesisResult]:
        return self._callback(text, prosody, response)


class SpeechPreprocessor:
    """Normalize common spoken forms without changing sentence boundaries."""

    _ABBREVIATIONS = (
        (re.compile(r"\bDr\.\s", re.I), "Doctor "),
        (re.compile(r"\bMr\.\s", re.I), "Mister "),
        (re.compile(r"\bMrs\.\s", re.I), "Misses "),
        (re.compile(r"\bMs\.\s", re.I), "Miss "),
        (re.compile(r"\be\.g\.(?=\s|$)", re.I), "for example"),
        (re.compile(r"\bi\.e\.(?=\s|$)", re.I), "that is"),
    )

    def __init__(self, pronunciation: Optional[Mapping[str, str]] = None):
        self.pronunciation = dict(pronunciation or {})

    def prepare(self, text: str) -> str:
        value = re.sub(r"\s+", " ", str(text or "")).strip()
        for pattern, replacement in self._ABBREVIATIONS:
            value = pattern.sub(replacement, value)
        for written, spoken in sorted(self.pronunciation.items(), key=lambda item: len(item[0]), reverse=True):
            if written:
                value = re.sub(re.escape(written), lambda _: str(spoken), value, flags=re.I)
        # ISO dates are unambiguous; leave other numeric dates to the provider
        # rather than guessing whether 03/04 means March or April.
        def _iso_date(match):
            try:
                parsed = date.fromisoformat(match.group(0))
                return f"{parsed.day} {parsed.strftime('%B')} {parsed.year}"
            except ValueError:
                return match.group(0)
        value = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", _iso_date, value)
        return value


class ProsodyController:
    """Map semantic delivery labels to controls known by the active adapter."""

    _MAP = {
        # (Edge rate, Edge pitch, Fish speed, Fish volume dB, Fish expressiveness)
        "calm": ("+0%", "-2Hz", 0.96, 0.0, 0.68),
        "precise": ("-2%", "-2Hz", 0.94, 0.0, 0.60),
        "emphasis": ("+0%", "+0Hz", 0.98, 0.4, 0.73),
        "firm": ("-2%", "-1Hz", 0.95, 0.2, 0.63),
        "warm": ("+0%", "+0Hz", 0.97, 0.0, 0.71),
        "wry": ("+0%", "-1Hz", 0.97, 0.0, 0.74),
        "neutral": ("+0%", "-2Hz", 0.96, 0.0, 0.65),
        "restrained": ("-2%", "-2Hz", 0.94, 0.0, 0.60),
    }

    def __init__(self, provider: TTSProvider):
        self.provider = provider

    def resolve(self, delivery: str = "calm") -> Prosody:
        rate, pitch, speed, volume_db, temperature = self._MAP.get((delivery or "calm").lower(), self._MAP["calm"])
        supported = tuple(c for c in ("speed", "volume", "expressiveness", "rate", "pitch")
                          if c in self.provider.supported_controls)
        return Prosody(delivery=delivery or "calm", rate=rate, pitch=pitch, speed=speed,
                       volume_db=volume_db, temperature=temperature, supported_controls=supported)


class VoiceEngine:
    """Speech preprocessing and provider selection without an LLM dependency."""

    def __init__(self, provider: TTSProvider, profile: Optional[VoiceProfile] = None,
                 preprocessor: Optional[SpeechPreprocessor] = None):
        self.provider = provider
        self.profile = profile or VoiceProfile()
        self.preprocessor = preprocessor or SpeechPreprocessor()
        self.prosody = ProsodyController(provider)
        self.last_synthesis: Optional[SynthesisResult] = None
        self.last_error: Optional[str] = None

    def synthesize(self, request: SpeechRequest | str) -> Optional[bytes]:
        if isinstance(request, str):
            request = SpeechRequest(request)
        preprocessor = self.preprocessor
        if request.pronunciation:
            preprocessor = SpeechPreprocessor(request.pronunciation)
        text = preprocessor.prepare(request.text)
        if not text:
            return None
        response = dict(request.response or {})
        delivery = str(response.get("delivery") or request.delivery or "calm")
        response.setdefault("delivery", delivery)
        response.setdefault("text", request.text)
        response.setdefault("should_speak", True)
        if not response["should_speak"]:
            self.last_synthesis = None
            self.last_error = None
            return None
        controls = self.prosody.resolve(delivery)
        try:
            result = self.provider.synthesize(text, controls, response)
        except Exception as exc:
            # Provider failures should not break the text response path. The
            # existing JarvisVoice adapter can continue its ordered fallbacks;
            # this boundary also protects alternate providers.
            self.last_error = type(exc).__name__
            self.last_synthesis = None
            print(f"[voice] speech synthesis failed: {self.last_error}")
            return None
        self.last_error = None
        if result is None:
            self.last_synthesis = None
            print("[voice] no provider returned audio for this reply")
            return None
        if isinstance(result, SynthesisResult):
            self.last_synthesis = result
            return result.audio
        self.last_synthesis = SynthesisResult(
            audio=result,
            provider=getattr(self.provider, "name", type(self.provider).__name__),
            applied_controls=(),
            unsupported_controls=controls.supported_controls,
        )
        return result

