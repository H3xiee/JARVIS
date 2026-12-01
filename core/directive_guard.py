# core/directive_guard.py
"""
Which bracketed directives in a model's reply may actually be executed.

The chat model drives the desktop with inline directives like [CMD: df -h] or
[NAV: Tokyo]. The same syntax also appears when it *talks about* them:
"shell commands via `[CMD: <bash command>]`". Executing those would run the
literal text "<bash command>" in a shell, and stripping them leaves an empty
"``" on screen.

A directive is NOT executed when
  * it is quoted: inside `inline code` or a ``` fenced block, or
  * its body is a placeholder: "<bash command>", "<app name>", "...", empty.

Such a directive is "defused": its opening bracket becomes the full-width
U+FF3B, so no executor or stripping regex matches it and it is shown as text.
"""

from __future__ import annotations

import re
from typing import List, Tuple

DIRECTIVES = ("CMD", "NAV", "LAYER", "ZOOM", "RADIO", "SFX", "ANNOTATE", "STYLE", "PATROL", "WINDOW", "MODE",
              "VOICEOS", "SEARCH", "YOUTUBE", "APP", "MEDIA", "ACTION")
DEFUSED_BRACKET = "［"   # ［

_DIRECTIVE = re.compile(r"\[\s*(" + "|".join(DIRECTIVES) + r")(?::|\s)\s*([^\]]*)\]", re.I)
_PLACEHOLDER_TOKEN = re.compile(r"<[^<>]{1,40}>")
_PLACEHOLDER_WORDS = {"command", "bash command", "shell command", "cmd", "app", "app name", "app_name",
                      "application", "action", "location", "location name", "query", "search query", "place",
                      "city", "layer", "layer_id", "directive", "url", "on|off", "in|out", "..."}


def is_placeholder(body: str) -> bool:
    """A template, not a real argument: '<bash command>', '...', 'app name', ''."""
    b = (body or "").strip()
    if not b or b in ("...", "…", "x", "X"):
        return True
    if _PLACEHOLDER_TOKEN.fullmatch(b) or b.startswith("<") and b.endswith(">"):
        return True
    if _PLACEHOLDER_TOKEN.search(b) and len(_PLACEHOLDER_TOKEN.sub("", b).strip(" |:,=")) < 3:
        return True  # e.g. "<layer_id> <on|off>"
    return b.lower() in _PLACEHOLDER_WORDS


def code_ranges(text: str) -> List[Tuple[int, int]]:
    """Spans of ```fenced``` blocks and `inline code` (start, end) in text."""
    ranges: List[Tuple[int, int]] = []
    for m in re.finditer(r"```.*?(?:```|$)", text, re.S):
        ranges.append((m.start(), m.end()))

    def covered(i: int) -> bool:
        return any(a <= i < b for a, b in ranges)
    i, n = 0, len(text)
    while i < n:
        if text[i] == "`" and not covered(i):
            j = text.find("`", i + 1)
            if j == -1:
                break
            if not any(a <= j < b for a, b in ranges):
                ranges.append((i, j + 1))
                i = j + 1
                continue
        i += 1
    return ranges


def executable(text: str, start: int, body: str, ranges=None) -> bool:
    ranges = code_ranges(text) if ranges is None else ranges
    if any(a <= start < b for a, b in ranges):
        return False
    return not is_placeholder(body)


def defuse(text: str) -> str:
    """The text with every non-executable directive's bracket replaced (see module doc)."""
    if not text or "[" not in text:
        return text
    ranges = code_ranges(text)
    out, last = [], 0
    for m in _DIRECTIVE.finditer(text):
        if not executable(text, m.start(), m.group(2), ranges):
            out.append(text[last:m.start()])
            out.append(DEFUSED_BRACKET)
            last = m.start() + 1
    out.append(text[last:])
    return "".join(out)


def defuse_one(directive: str) -> str:
    """A single captured '[KW: body]' rendered as inert text."""
    return DEFUSED_BRACKET + directive[1:] if directive.startswith("[") else directive
