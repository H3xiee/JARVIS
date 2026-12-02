"""One-shot playback of a local audio file for JARVIS speech.

On Linux and macOS this uses the first installed command-line player. On
Windows none of those ship by default, so it uses the built-in MCI audio API
(winmm.dll), which plays WAV and MP3 with no extra install.

Both paths return an object with the Popen-style ``poll``, ``wait``,
``terminate`` and ``kill`` methods that the callers already use, or None when
no player is available.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

_alias_counter = 0


def _mci(command: str) -> int:
    import ctypes
    return ctypes.windll.winmm.mciSendStringW(command, None, 0, None)


def _mci_text(command: str) -> str:
    import ctypes
    buf = ctypes.create_unicode_buffer(256)
    ctypes.windll.winmm.mciSendStringW(command, buf, 255, None)
    return buf.value


class _MciPlayer:
    """Plays one file through MCI and exposes a Popen-like interface."""

    def __init__(self, path: str):
        global _alias_counter
        _alias_counter += 1
        self.alias = f"jarvis_tts_{_alias_counter}"
        device = "waveaudio" if Path(path).suffix.lower() == ".wav" else "mpegvideo"
        if _mci(f'open "{path}" type {device} alias {self.alias}') != 0:
            raise OSError(f"could not open audio file {path}")
        if _mci(f"play {self.alias}") != 0:
            self._close()
            raise OSError(f"could not play audio file {path}")
        self.returncode = None

    def poll(self):
        if self.returncode is None and _mci_text(f"status {self.alias} mode") != "playing":
            self._close()
            self.returncode = 0
        return self.returncode

    def wait(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        while self.poll() is None:
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired("mci-playback", timeout)
            time.sleep(0.05)
        return self.returncode

    def terminate(self):
        if self.returncode is None:
            self._close()
            self.returncode = 1

    kill = terminate

    def _close(self):
        _mci(f"close {self.alias}")


def play_file(path: str):
    """Start playing ``path`` and return a Popen-like handle, or None if nothing can play it."""
    if sys.platform == "win32":
        try:
            return _MciPlayer(path)
        except OSError as exc:
            print(f"[audio] {exc}")
            return None

    suffix = Path(path).suffix.lower()
    if suffix == ".wav":
        candidates = [
            ("aplay", ["aplay", "-q", path]),
            ("ffplay", ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path]),
            ("mpv", ["mpv", "--no-video", "--really-quiet", path]),
        ]
    else:
        candidates = [
            ("ffplay", ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path]),
            ("mpv", ["mpv", "--no-video", "--really-quiet", path]),
            ("mpg123", ["mpg123", "-q", path]),
        ]
    for name, args in candidates:
        if shutil.which(name):
            return subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"[audio] No audio player found for {suffix} speech (install ffmpeg or mpg123).")
    return None
