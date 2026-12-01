# core/agents/regressions.py
"""
Fixed request cases for understanding, routing and honest reporting, run with
no network, no accounts and no real model (a scripted planning model stands in).

    python -m core.agents.regressions          # exit 1 if any case fails

Each case says what a request must lead to:
  self:<kind>        answered from live state by the assistant, with no planning-model call
                     (capabilities / failure / health)
  loop:<areas>       the tool loop starts and its first call offers exactly these areas' tools
                     (plus more_tools to load the rest)
  chat               not claimed by the agents (goes to the chat model)
and optionally text the spoken/displayed answer must or must not contain.
Add a case whenever a misunderstanding is found, so it can't come back.
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any, Dict, List

CASES: List[Dict[str, Any]] = [
    # what JARVIS can do: from the real agents, never stale text or directive syntax
    {"text": "what can you do?", "expect": "self:capabilities",
     "says": ["Email:", "Calendar:", "Your files:", "This computer:"], "never": ["``", "[CMD", "nominal"]},
    {"text": "What tools do you have", "expect": "self:capabilities", "says": ["Email:"]},
    # why something failed: from the recorded evidence, even while the planning model is down
    {"text": "What is the actual problem in the planning model Javis?", "expect": "self:failure",
     "setup": "rate_limited_failure", "says": ["tokens per minute", "send a mail to voiceoflaser"],
     "never": ["nominal", "functioning exactly as architected"]},
    {"text": "why did that fail", "expect": "self:failure", "says": ["no failure recorded"]},
    {"text": "is everything ok?", "expect": "self:health", "says": ["Status of my parts"], "never": ["nominal"]},
    # real work goes to the right agents' tools
    {"text": "Jarvis send a mail to voiceoflaser at gmail.com as hi", "expect": "loop:email"},
    {"text": "what's on my calendar tomorrow", "expect": "loop:calendar"},
    {"text": "find my budget notes", "expect": "loop:local_research"},
    {"text": "turn the volume down", "expect": "loop:system_ops"},
    {"text": "search the web for the latest python release", "expect": "loop:assistant"},
    # conversation stays conversation
    {"text": "tell me a joke about physicists", "expect": "chat"},
    {"text": "continue", "expect": "chat"},  # nothing stopped half-way: nothing to resume
]

# areas offered with each primary area (companions and the always-present assistant)
_WITH = {"email": {"email", "local_research", "assistant"}, "calendar": {"calendar", "assistant"},
         "local_research": {"local_research", "assistant"}, "system_ops": {"system_ops", "assistant"},
         "assistant": {"assistant"}}


class _Bus:
    def subscribe(self, *a):
        pass

    def emit(self, *a):
        pass


class _Narration:
    def __init__(self):
        self.said: List[str] = []

    def enqueue(self, text, priority=5, kind="info", task_id=None, context=None):
        self.said.append(text)

    def __getattr__(self, name):
        return lambda *a, **k: None


def _tool_owner() -> Dict[str, str]:
    from core.agents.registry import AGENT_REGISTRY
    owner = {}
    for name, cls in AGENT_REGISTRY.items():
        for t in cls(None, "regressions", name=name).tools():
            owner[t.name] = name
    return owner


def _setup(kind: str) -> None:
    from core.agents import diagnostics as dg
    if kind == "rate_limited_failure":
        d = dg.record(dg.Diagnosis(kind="rate_limit", model="openai/gpt-oss-120b", limit_type="TPM", limit=8000,
                                   used=6022, requested=5853))
        dg.record(dg.Diagnosis(kind="run_failed", provider="supervisor", message=dg.explain([d]),
                               context={"goal": "send a mail to voiceoflaser at gmail.com"}))


def run_case(case: Dict[str, Any], owner: Dict[str, str]) -> Dict[str, Any]:
    from core.agents import capabilities as cap
    from core.agents import diagnostics as dg
    from core.agents.registry import AGENT_REGISTRY
    from core.agents.supervisor import JarvisSupervisor
    import os
    import tempfile
    os.environ["JARVIS_AGENT_STATE_DIR"] = tempfile.mkdtemp(prefix="jarvis-regression-case-")  # nothing carries over
    dg.reset()
    _setup(case.get("setup", ""))
    calls: List[List[str]] = []

    async def llm(messages, tools):
        calls.append([t["function"]["name"] for t in tools])
        return {"content": "ok", "tool_calls": [], "tokens": 1, "message": {"role": "assistant", "content": "ok"}}

    narration = _Narration()
    sup = JarvisSupervisor(_Bus(), narration, dict(AGENT_REGISTRY), tool_llm=llm)
    saved_checks = cap.CHECKS
    cap.CHECKS = {"Planning model (Groq)": lambda: {"state": cap.UNKNOWN, "detail": "scripted for regressions"},
                  "Google account": lambda: {"state": cap.OK, "detail": "connected"}}

    async def go():
        ids = await sup.handle(case["text"], {})
        while sup.active:
            await asyncio.gather(*list(sup.active.values()), return_exceptions=True)
        return ids
    try:
        ids = asyncio.run(go())
    finally:
        cap.CHECKS = saved_checks
    expect = case["expect"]
    problems = []
    if expect == "chat":
        if ids:
            problems.append(f"claimed by agents ({ids}) instead of chat")
    elif expect.startswith("self:"):
        if not ids or not ids[0].startswith("assistant-"):
            problems.append(f"not answered by the assistant directly ({ids})")
        if calls:
            problems.append("called the planning model")
    elif expect.startswith("loop:"):
        area = expect.split(":", 1)[1]
        if not calls:
            problems.append("no tool loop started")
        else:
            offered = {owner.get(n, n) for n in calls[0]} - {"more_tools"}
            if offered != _WITH[area]:
                problems.append(f"offered areas {sorted(offered)}, expected {sorted(_WITH[area])}")
    said = " ".join(narration.said)
    problems += [f"missing '{w}'" for w in case.get("says", []) if w.lower() not in said.lower()]
    problems += [f"said '{w}'" for w in case.get("never", []) if w.lower() in said.lower()]
    return {"text": case["text"], "expect": expect, "ok": not problems, "problems": problems}


def run(cases: List[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    owner = _tool_owner()
    return [run_case(c, owner) for c in (cases or CASES)]


def main() -> int:
    import os
    import tempfile
    os.environ["JARVIS_AGENT_STATE_DIR"] = tempfile.mkdtemp(prefix="jarvis-regressions-")
    os.environ.setdefault("JARVIS_MEMORY_DB", os.path.join(os.environ["JARVIS_AGENT_STATE_DIR"], "memory.db"))
    os.environ.setdefault("JARVIS_MEMORY_EMBEDDER", "hash")
    os.environ["JARVIS_AGENT_LLM"] = "0"  # the router's own model is never called; the loop's is scripted
    results = run()
    for r in results:
        print(f"  {'PASS' if r['ok'] else 'FAIL'}  {r['expect']:<22} {r['text']}")
        for p in r["problems"]:
            print(f"          - {p}")
    failed = sum(not r["ok"] for r in results)
    print(f"\n  {len(results) - failed}/{len(results)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
