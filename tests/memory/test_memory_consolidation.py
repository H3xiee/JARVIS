"""Milestone 4: extraction, importance, contradictions, reflection, consolidation."""

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import pytest

from memory.core.memory_manager import MemoryManager
from memory.intelligence import contradiction_detector as cd
from memory.intelligence import importance_scorer, memory_reflector
from memory.intelligence.memory_consolidation import parse_due
from memory.intelligence.memory_extractor import LLMExtractor, RuleExtractor, contains_secret, extract, redact


@pytest.fixture
def mm(tmp_path):
    m = MemoryManager(path=tmp_path / "m.db")
    m.consolidator.use_llm = False
    yield m
    m.repo.close()


def kinds(text):
    return [(c.kind, c.content) for c in extract(text, use_llm=False)]


def _lease_holder_code():
    return (
        "import sys,time; from memory.core.memory_manager import MemoryManager; "
        "from memory.intelligence.consolidation_lease import ConsolidationLease; "
        "m=MemoryManager(path=sys.argv[1]); l=ConsolidationLease(m.repo,float(sys.argv[2])); "
        "ok,retry=l.acquire(); print('held' if ok else 'busy',flush=True); "
        "sys.stdin.readline() if ok and sys.argv[3]=='hold' else time.sleep(30) if ok else None; "
        "l.release() if ok and sys.argv[3]=='hold' else None; m.repo.close()"
    )


def _child_env():
    env = os.environ.copy()
    root = str(__import__("pathlib").Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    return env, root


# ── extraction ─────────────────────────────────────────────────
@pytest.mark.parametrize("text,kind,content", [
    ("Remember that the router is in the hallway.", "fact", "The router is in the hallway."),
    ("Call me Captain.", "preference", "Address the operator as 'Captain'."),
    ("I prefer tea over coffee.", "preference", "Prefers tea over coffee."),
    ("We decided to cache forecasts for ten minutes.", "decision", "Decision: cache forecasts for ten minutes."),
    ("Let's go with SQLite.", "decision", "Decision: SQLite."),
    ("Remind me to renew the domain tomorrow.", "commitment", "Renew the domain"),
    ("I'll send Ravi the budget sheet by Friday.", "commitment", "Send Ravi the budget sheet"),
    ("The weather dashboard is now in review.", "project_state", "Weather dashboard status: in review."),
    ("Ravi works at Acme.", "fact", "Ravi works at Acme."),
    ("My sister's name is Anya.", "fact", "My sister's name is Anya."),
    ("Ravi's birthday is on 3 March.", "fact", "Ravi's birthday is on 3 March."),
    ("I live in Pune.", "fact", "The operator lives in Pune."),
    ("Always ask before deleting files.", "rule", "Always ask before deleting files"),
    ("Next time, check the API quota first.", "lesson", "Check the API quota first."),
    ("No, my dog is called Max, not Bruno.", "correction", "My dog is called Max"),
])
def test_rule_extraction(text, kind, content):
    assert (kind, content) in kinds(text)


@pytest.mark.parametrize("text", ["open spotify", "what's the weather?", "where does Ravi work?",
                                  "thanks!", "Ravi's birthday was fun.", "I prefer to know"])
def test_nothing_extracted_from_chatter_and_questions(text):
    assert kinds(text) == []


def test_extraction_details():
    c = extract("No, the demo is on Monday, not Friday.", use_llm=False)[0]
    assert c.old_value == "Friday" and c.source_type == "user_confirmed"
    c = extract("Remind me to call the bank by 5pm tomorrow", use_llm=False)[0]
    assert c.due == "by 5pm tomorrow" and c.meta["owner"] == "jarvis" and c.explicit
    c = extract("I think Meera works at Globex.", use_llm=False)[0]
    assert c.hedged and c.confidence <= 0.5 and c.source_type == "user_stated"
    two = extract("Remember that backups run at 2 am. We decided to keep them for 30 days.", use_llm=False)
    assert [x.kind for x in two] == ["fact", "decision"]


def test_secrets_are_never_extracted():
    assert kinds("Remember that my wifi password is hunter2.") == []
    assert kinds("Note that the API key is gsk_abcdefghijklmnopqrstuv123456.") == []
    assert kinds("Remember that my card is 4111 1111 1111 1111.") == []
    assert contains_secret("the OTP is 123456") and not contains_secret("the router is in the hallway")
    assert "hunter2" not in redact("my password is hunter2") and "gsk_" not in redact("key gsk_abcdefghijklmnopqrstu")


class FakeLLM(LLMExtractor):
    def __init__(self, reply):
        super().__init__(chat=lambda *a, **k: reply)
        self.sent = []
        self._reply = reply

    def _call(self, system, user):
        self.sent.append(user)
        return self._reply


def test_model_extraction_is_grounded_and_redacted():
    reply = json.dumps({"memories": [
        {"kind": "fact", "content": "Meera leads the design team", "evidence": "Meera leads the design team"},
        {"kind": "fact", "content": "Meera is 34 years old", "evidence": "Meera is 34"},        # not said
        {"kind": "preference", "content": "Likes jazz", "evidence": "my password is"},          # secret
        {"kind": "nonsense", "content": "x", "evidence": "Meera"},
    ]})
    llm = FakeLLM(reply)
    out = extract("By the way Meera leads the design team, and my password is hunter2", use_llm=True, llm=llm)
    assert [c.content for c in out] == ["Meera leads the design team."]
    assert out[0].extractor == "llm" and out[0].confidence <= 0.9 and out[0].source_type == "user_stated"
    assert "hunter2" not in llm.sent[0]


def test_model_failures_and_noise_are_harmless():
    assert extract("I work on the radar project these days", use_llm=True, llm=FakeLLM("not json")) == []
    llm = FakeLLM('{"memories": []}')
    extract("open spotify please", use_llm=True, llm=llm)
    assert llm.sent == []  # no memory cue: never sent to the model


def test_model_extraction_is_off_under_tests():
    assert LLMExtractor.enabled() is False


# ── importance ─────────────────────────────────────────────────
def test_importance():
    explicit = RuleExtractor().extract("Remember that the router is in the hallway.")[0]
    hedged = RuleExtractor().extract("I think Meera works at Globex.")[0]
    assert importance_scorer.score(explicit) > importance_scorer.score(hedged)
    assert importance_scorer.worth_storing(explicit)


# ── contradictions ─────────────────────────────────────────────
def test_equal_trust_immutable_conflict_is_disputed_then_resolved(mm):
    a = mm.remember("Ravi's birthday is on 3 March.", category="contact_fact", entity="Ravi", source_type="user_stated")
    b = mm.remember("Ravi's birthday is on 13 March.", category="contact_fact", entity="Ravi", source_type="user_stated")
    assert {r.memory_id for r in cd.disputes(mm)} == {a.memory_id, b.memory_id}
    assert mm.get(a.memory_id).data["conflicts_with"] == [b.memory_id]
    pkg = mm.retriever.context("when is Ravi's birthday")
    assert "DISPUTED" in pkg.text
    cd.resolve(mm, b.memory_id)
    assert mm.get(b.memory_id).verification_status == "verified" and cd.disputes(mm) == []
    assert mm.get(a.memory_id).status == "superseded"
    assert [r.record.content for r in mm.retriever.retrieve("Ravi's birthday")] == ["Ravi's birthday is on 13 March."]


def test_operator_word_beats_an_inference(mm):
    a = mm.remember("Ravi's office is on floor 3.", category="contact_fact", entity="Ravi", source_type="agent")
    b = mm.remember("Ravi's office is on floor 5.", category="contact_fact", entity="Ravi",
                    source_type="user_confirmed")
    assert mm.get(a.memory_id).status == "superseded" and mm.get(b.memory_id).status == "active"
    c = mm.remember("Ravi's office is on floor 2.", category="contact_fact", entity="Ravi", source_type="agent")
    assert mm.get(c.memory_id).status == "superseded"  # the inference loses, the operator's word stays


def test_changeable_fact_said_later_is_an_update(mm):
    a = mm.remember("Ravi's team is Payments.", category="contact_fact", entity="Ravi", source_type="user_stated",
                    created_at="2026-01-01T00:00:00Z")
    b = mm.remember("Ravi's team is Search.", category="contact_fact", entity="Ravi", source_type="user_stated")
    assert mm.get(a.memory_id).status == "superseded" and mm.get(b.memory_id).verification_status != "disputed"


def test_no_false_conflicts(mm):
    mm.remember("Thread 1 fact 2")        # no entity: never compared
    mm.remember("Thread 3 fact 4")
    mm.remember("Active project: Atlas", category="ap", entity="me", valid_from="2026-10-01T00:00:00Z",
                valid_to="2026-11-01T00:00:00Z")
    mm.remember("Active project: Borealis", category="ap", entity="me", valid_from="2026-11-01T00:00:00Z")
    mm.remember("Ravi likes cricket", category="c", entity="Ravi")
    mm.remember("Ravi likes chess", category="c", entity="Ravi")
    assert cd.disputes(mm) == [] and mm.repo.count(status="superseded") == 0


# ── reflection ─────────────────────────────────────────────────
def test_reflector_is_idempotent(mm):
    for _ in range(2):
        mm.episodic.record("Send failed", outcome="failure", agent="email", goal="send email",
                           error="token expired", resolution="Reconnect Google")
    for _ in range(3):
        mm.procedural.learn("flaky", ["x"])
        mm.procedural.record_outcome("flaky", False)
    first = memory_reflector.reflect(mm)
    conf = {m: mm.get(m).confidence for m in first["lessons"] + first["insights"]}
    again = memory_reflector.reflect(mm)
    assert {m: mm.get(m).confidence for m in again["lessons"] + again["insights"]} == conf
    texts = [r.content for r in mm.reflective.all()]
    assert "When 'send email' failed (token expired): Reconnect Google." in texts
    assert any("failed at 'send email' 2 times" in t for t in texts)
    assert any("Don't rely on the 'flaky' workflow" in t for t in texts)


# ── consolidation ──────────────────────────────────────────────
def _session(mm, sid, msgs, ended=True, at="2026-11-20T09:00:00Z"):
    mm.repo.start_session(sid, started_at=at)
    for i, text in enumerate(msgs):
        mm.repo.add_message(sid, "user", text, at=f"2026-11-20T09:{i:02d}:00Z")
    if ended:
        mm.repo.end_session(sid, ended_at="2026-11-20T10:00:00Z")


def test_consolidation_stores_with_provenance_and_checkpoints(mm):
    _session(mm, "s1", ["Remember that the router is in the hallway.", "open spotify"])
    rep = mm.consolidate()
    assert rep["messages"] == 2 and [s["kind"] for s in rep["stored"]] == ["fact"]
    rec = mm.get(rep["stored"][0]["memory_id"])
    src = mm.repo.sources(rec.memory_id)[0]
    assert src["reference"].startswith("s1:") and "router is in the hallway" in src["excerpt"]
    assert rec.verification_status == "verified" and rec.created_at == "2026-11-20T09:00:00Z"
    assert len(rep["sessions"]) == 1
    again = mm.consolidate()
    assert again["messages"] == 0 and again["stored"] == [] and again["sessions"] == []
    mm.repo.add_message("s1", "user", "Remember that the printer is upstairs.", at="2026-11-20T09:59:00Z")
    assert [s["content"] for s in mm.consolidate()["stored"]] == ["The printer is upstairs."]


def test_single_session_consolidation(mm):
    _session(mm, "a", ["Remember that A is alpha."])
    _session(mm, "b", ["Remember that B is beta."])
    rep = mm.consolidate("b")
    assert [s["content"] for s in rep["stored"]] == ["B is beta."]


def test_per_session_checkpoints_do_not_skip_an_older_session(mm):
    from memory.intelligence.memory_consolidation import CHECKPOINT, SESSION_CHECKPOINT_PREFIX

    _session(mm, "older", ["Remember that the archive key is amber."])
    _session(mm, "newer", ["Remember that the archive key is cobalt."])
    newer_id = mm.repo.raw().execute(
        "SELECT MAX(message_id) FROM session_messages WHERE session_id='newer'",
    ).fetchone()[0]
    # Simulate the legacy global cursor that used to hide older session messages.
    mm.repo.set_meta(CHECKPOINT, str(newer_id))
    assert len(mm.consolidate("newer")["stored"]) == 1
    assert len(mm.consolidate("older")["stored"]) == 1
    assert mm.repo.get_meta(SESSION_CHECKPOINT_PREFIX + "older")
    assert mm.repo.get_meta(SESSION_CHECKPOINT_PREFIX + "newer")
    assert mm.repo.get_meta(CHECKPOINT) == str(newer_id)  # legacy metadata is left intact


def test_legacy_provenance_prevents_duplicate_when_old_session_is_replayed(mm):
    _session(mm, "legacy-replay", ["Remember that the archive key is amber."])
    # A previous version stored one source per message under this reference.
    mm.remember("The archive key is amber.", category="fact", source_type="user_confirmed",
                reference="legacy-replay:1", excerpt="Remember that the archive key is amber.")

    report = mm.consolidate("legacy-replay")

    assert report["retryable"] == [] and report["stored"] == []
    assert mm.repo.count(type="semantic", category="fact") == 1


def test_corrections_find_their_target(mm):
    mm.remember("The demo is on Friday.", category="fact", source_type="user_stated")
    _session(mm, "s", ["Actually, the demo is on Monday."])
    rep = mm.consolidate()
    assert rep["corrected"] and rep["corrected"][0]["was"] == "The demo is on Friday."
    assert [r.record.content for r in mm.retriever.retrieve("when is the demo")] == ["The demo is on Monday"]


def test_correction_with_nothing_to_correct_is_remembered(mm):
    _session(mm, "s", ["No, the garage code changes weekly."])
    rep = mm.consolidate()
    assert rep["corrected"] == [] and mm.get(rep["stored"][0]["memory_id"]).verification_status == "verified"


def test_commitments_are_dated_and_not_duplicated(mm):
    _session(mm, "s", ["I'll send Ravi the budget sheet by Friday.", "I'll send Ravi the budget sheet by Monday."])
    mm.consolidate()
    pending = mm.prospective.pending()
    assert len(pending) == 1 and pending[0].data["due_at"]
    assert datetime.fromisoformat(pending[0].data["due_at"].replace("Z", "+00:00")).astimezone().weekday() == 0


def test_decisions_attach_to_the_project_in_focus(mm):
    mm.working.set_focus("weather dashboard")
    _session(mm, "s", ["We decided to use OpenMeteo."])
    mm.consolidate()
    rec = mm.repo.find(category="decision")[0]
    assert mm.repo.get_entity(rec.entity_id)["name"] == "weather dashboard"


def test_near_duplicates_are_merged_but_different_values_kept(mm):
    a = mm.remember("The office printer is on the second floor near the kitchen", category="office",
                    source_type="user_confirmed")
    b = mm.remember("The office printer is on the second floor, near the kitchen area", category="office",
                    source_type="agent")
    c = mm.remember("The standup is at 9:30 on Tuesdays", category="office")
    d = mm.remember("The standup is at 10:30 on Tuesdays", category="office")
    assert mm.consolidator.merge_near_duplicates(threshold=0.8) == 1
    assert mm.get(b.memory_id).status == "superseded" and mm.get(b.memory_id).data["duplicate_of"] == a.memory_id
    assert mm.get(c.memory_id).status == "active" and mm.get(d.memory_id).status == "active"
    assert len(mm.repo.sources(a.memory_id)) == 2


def test_one_bad_item_does_not_stop_the_rest(mm, monkeypatch):
    real = mm.consolidator._apply

    def flaky(c, *a, **k):
        if "alpha" in c.content:
            raise RuntimeError("boom")
        return real(c, *a, **k)
    monkeypatch.setattr(mm.consolidator, "_apply", flaky)
    _session(mm, "s", ["Remember that A is alpha.", "Remember that B is beta."])
    rep = mm.consolidate()
    assert rep["stored"] == [] and rep["retryable"]
    assert rep["skipped"][0]["why"] == "error RuntimeError"
    monkeypatch.setattr(mm.consolidator, "_apply", real)
    rep = mm.consolidate("s")
    assert [s["content"] for s in rep["stored"]] == ["A is alpha.", "B is beta."]


def test_extraction_failure_is_retried_without_advancing_checkpoint(mm, monkeypatch):
    import memory.intelligence.memory_consolidation as mc
    from memory.intelligence.memory_consolidation import SESSION_CHECKPOINT_PREFIX

    _session(mm, "extract-retry", ["Remember that the archive key is amber."])
    real = mc.memory_extractor.extract
    monkeypatch.setattr(mc.memory_extractor, "extract", lambda *_a, **_k: (_ for _ in ()).throw(ValueError("extract")))
    first = mm.consolidate("extract-retry")
    assert first["retryable"] and mm.repo.get_meta(SESSION_CHECKPOINT_PREFIX + "extract-retry") is None
    monkeypatch.setattr(mc.memory_extractor, "extract", real)
    second = mm.consolidate("extract-retry")
    assert second["stored"] and not second["retryable"]


def test_persistence_failure_is_retried_without_duplicate_or_checkpoint_advance(mm, monkeypatch):
    from memory.intelligence.memory_consolidation import SESSION_CHECKPOINT_PREFIX

    _session(mm, "persist-retry", ["Remember that the archive key is amber."])
    real = mm.consolidator._apply
    monkeypatch.setattr(mm.consolidator, "_apply", lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk")))
    first = mm.consolidate("persist-retry")
    assert first["retryable"] and mm.repo.get_meta(SESSION_CHECKPOINT_PREFIX + "persist-retry") is None
    monkeypatch.setattr(mm.consolidator, "_apply", real)
    second = mm.consolidate("persist-retry")
    assert len(second["stored"]) == 1 and not second["retryable"]
    # A crash after persistence but before checkpoint must also be safe to replay.
    mm.repo.set_meta(SESSION_CHECKPOINT_PREFIX + "persist-retry", "0")
    replay = mm.consolidate("persist-retry")
    assert replay["stored"] == []
    assert mm.repo.count(type="semantic", category="fact") == 1


def test_concurrent_runs_are_skipped(mm):
    mm.consolidator._lock.acquire()
    try:
        assert mm.consolidate() == {"skipped": "already running"}
    finally:
        mm.consolidator._lock.release()


def test_concurrent_consolidation_call_is_skipped_while_first_run_is_active(mm, monkeypatch):
    import threading
    import memory.intelligence.memory_consolidation as mc

    _session(mm, "concurrent", ["Remember that the archive key is amber."])
    entered, release = threading.Event(), threading.Event()
    real = mc.memory_extractor.extract

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(3)
        return real(*args, **kwargs)

    monkeypatch.setattr(mc.memory_extractor, "extract", blocked)
    result = []
    worker = threading.Thread(target=lambda: result.append(mm.consolidate("concurrent")))
    worker.start()
    assert entered.wait(3)
    assert mm.consolidate("concurrent") == {"skipped": "already running"}
    release.set()
    worker.join(3)
    assert not worker.is_alive() and result[0]["stored"]


def test_second_process_cannot_consolidate_while_first_process_owns_the_lease(mm, monkeypatch):
    monkeypatch.setenv("JARVIS_MEMORY_CONSOLIDATION_LEASE_SECONDS", "0.3")
    _session(mm, "multiprocess", ["Remember that the test vault uses the Cedar key."])
    env, root = _child_env()
    holder = subprocess.Popen(
        [sys.executable, "-c", _lease_holder_code(), str(mm.repo.path), "0.3", "hold"],
        cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8",
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        time.sleep(0.45)
        assert float(mm.repo.get_meta("consolidation_lease_expires_at")) > time.time()
        second = subprocess.run(
            [sys.executable, "-c",
             "import json,sys; from memory.core.memory_manager import MemoryManager; "
             "m=MemoryManager(path=sys.argv[1]); print(json.dumps(m.consolidate('multiprocess'))); m.repo.close()",
             str(mm.repo.path)],
            cwd=root, env=env, capture_output=True, text=True, encoding="utf-8", timeout=10,
        )
        assert second.returncode == 0, second.stderr
        assert json.loads(second.stdout)["skipped"] == "consolidation lease held"
        assert mm.repo.get_meta("consolidated_message_id:multiprocess") is None
    finally:
        if holder.poll() is None:
            holder.stdin.write("release\n")
            holder.stdin.flush()
            holder.wait(timeout=10)
    report = mm.consolidate("multiprocess")
    assert [row["content"] for row in report["stored"]] == ["The test vault uses the Cedar key."]
    assert mm.repo.count(type="semantic", category="fact") == 1


def test_killed_consolidator_recovers_after_lease_expiry(mm, monkeypatch):
    monkeypatch.setenv("JARVIS_MEMORY_CONSOLIDATION_LEASE_SECONDS", "0.35")
    _session(mm, "crash-recovery", ["Remember that the test vault uses the Cedar key."])
    env, root = _child_env()
    holder = subprocess.Popen(
        [sys.executable, "-c", _lease_holder_code(), str(mm.repo.path), "0.35", "crash"],
        cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8",
    )
    try:
        assert holder.stdout.readline().strip() == "held"
        holder.terminate()
        holder.wait(timeout=10)
        time.sleep(0.45)
        report = mm.consolidate("crash-recovery")
        assert report["retryable"] == []
        assert len(report["stored"]) == 1
        assert mm.repo.get_meta("consolidation_lease_owner") is None
        assert mm.repo.count(type="semantic", category="fact") == 1
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait(timeout=10)


@pytest.mark.parametrize("text,check", [
    ("tomorrow at 9am", lambda d, now: (d - now).days in (0, 1) and d.hour == 9),
    ("by Friday", lambda d, now: d.weekday() == 4 and d > now),
    ("next Monday", lambda d, now: d.weekday() == 0 and (d - now).days >= 7),
    ("on 5 December", lambda d, now: d.month == 12 and d.day == 5),
    ("in 3 days", lambda d, now: 2 <= (d - now).days <= 3),
])
def test_parse_due(text, check):
    now = datetime(2026, 11, 22, 10, 0).astimezone()  # a Sunday
    due = parse_due(text, now)
    d = datetime.fromisoformat(due.replace("Z", "+00:00")).astimezone()
    assert check(d, now), (text, d)
    assert parse_due("someday", now) is None and parse_due(None) is None


def test_session_end_consolidates_in_the_background(tmp_path, monkeypatch):
    import narrative.session_memory as sm
    from datetime import timedelta
    from memory.core.memory_manager import get_memory
    import memory.intelligence.memory_consolidation as mc
    path = tmp_path / "session_history.json"
    monkeypatch.setattr(sm, "HISTORY_FILE", path)
    for name in ("LEGACY_MEMORY", "LEGACY_SESSIONS", "LEGACY_LESSONS"):
        monkeypatch.setattr(f"memory.maintenance.memory_migration.{name}", tmp_path / f"{name}.json")
    threads = []
    real = mc.consolidate_in_background
    monkeypatch.setattr(mc, "consolidate_in_background", lambda m, s=None: threads.append(real(m, s)) or threads[-1])
    s = sm.SessionMemory(path)
    s.add("user", "Remember that the spare key is under the mat.")
    s.history[-1]["at"] = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    s.add("user", "hello again")  # > 2 h later: the old session ends
    assert threads
    threads[0].join(timeout=10)
    assert [r.content for r in get_memory().semantic.search("spare key")] == ["The spare key is under the mat."]
