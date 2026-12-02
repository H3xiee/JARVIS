"""Milestone 3: retrieval intelligence — vectors, entity resolution, hybrid ranking, context building."""

import sqlite3
from datetime import datetime, timezone

import pytest

from memory.core.memory_manager import MemoryManager
from memory.intelligence.entity_resolver import EntityResolver, normalise
from memory.retrieval import context_builder
from memory.retrieval.query_analysis import analyse, time_window
from memory.retrieval.semantic_search import HashEmbedder, VectorIndex


@pytest.fixture
def mm(tmp_path):
    m = MemoryManager(path=tmp_path / "m.db")
    yield m
    m.repo.close()


# ── query analysis ─────────────────────────────────────────────
@pytest.mark.parametrize("text,intent", [
    ("Continue working on the assistant project", "continuation"),
    ("where did we leave off?", "continuation"),
    ("how do I reconnect google", "how_to"),
    ("what did I promise Ravi", "commitment"),
    ("what do I prefer for answers", "preference"),
    ("what happened with the backup last time", "history"),
    ("what mistakes did we make with files", "lesson"),
    ("Ravi's phone number", "recall"),
])
def test_intents(text, intent):
    assert analyse(text).intent == intent


def test_time_windows_and_phrases():
    now = datetime(2026, 11, 22, 12, 0, tzinfo=timezone.utc)
    s, u, v = time_window("what did I do yesterday", now)
    assert s < u and v is None
    s, u, v = time_window("what was I working on in October", now)
    assert s.startswith("2026-09-30") or s.startswith("2026-10-01")
    assert v and s < v < u
    s, u, v = time_window("back in December", now)
    assert s.startswith("2025-11-30") or s.startswith("2025-12-01")  # last December, not next
    assert time_window("what is the wifi name", now) == (None, None, None)
    qa = analyse('find "budget review" notes')
    assert qa.phrases == ["budget review"]
    assert analyse("where did Ravi use to work").historical and not analyse("where does Ravi work").historical


def test_literal_where_did_i_leave_object_is_not_project_continuation():
    assert analyse("Where did I leave my notebook?").intent != "continuation"
    assert analyse("Where did we leave off in the project?").intent == "continuation"


# ── entity resolution ──────────────────────────────────────────
def test_normalise():
    assert normalise("The Assistant Project's") == "assistant project"
    assert normalise("my  JARVIS!") == "jarvis"


def test_resolver(mm):
    r = EntityResolver(mm.repo)
    ravi = mm.repo.upsert_entity("Ravi Kumar", "person")
    kavi = mm.repo.upsert_entity("Kavi", "person")
    proj = mm.repo.upsert_entity("assistant project", "project", aliases=["JARVIS"])
    assert r.resolve("ravi kumar")["entity_id"] == ravi
    assert r.resolve("Ravi")["entity_id"] == ravi                 # unique first name
    assert r.resolve("Ravi Kumar's")["entity_id"] == ravi         # possessive
    assert r.resolve("Ravvi Kumar")["entity_id"] == ravi          # typo
    assert r.resolve("Kavi")["entity_id"] == kavi and r.resolve("Ravi")["entity_id"] != kavi
    assert r.resolve("the assistant")["entity_id"] == proj        # generic trailing noun dropped
    assert r.resolve("jarvis")["entity_id"] == proj               # alias
    assert r.resolve("Priya") is None and r.resolve("") is None
    assert r.resolve("Ravi", kind="project") is None


def test_ambiguous_first_name_is_not_guessed(mm):
    mm.repo.upsert_entity("Ravi Kumar", "person")
    mm.repo.upsert_entity("Ravi Shah", "person")
    assert EntityResolver(mm.repo).resolve("Ravi") is None


def test_resolve_or_create_records_the_alias(mm):
    r = EntityResolver(mm.repo)
    eid = mm.repo.upsert_entity("Ravi Kumar", "person")
    assert r.resolve_or_create("Ravi") == eid
    assert "Ravi" in mm.repo.get_entity(eid)["aliases"]
    new = r.resolve_or_create("Meera", kind="person")
    assert new != eid and mm.repo.get_entity(new)["kind"] == "person"


def test_mentions_in_text(mm):
    r = EntityResolver(mm.repo)
    mm.repo.upsert_entity("Ravi Kumar", "person")
    mm.repo.upsert_entity("assistant project", "project")
    names = [e["name"] for e in r.mentions("Tell Ravi the assistant project ships Friday")]
    assert sorted(names) == ["Ravi Kumar", "assistant project"]
    assert r.mentions("nothing relevant here") == []


def test_merge_entities(mm):
    r = EntityResolver(mm.repo)
    a = mm.repo.upsert_entity("Ravi Kumar", "person")
    b = mm.repo.upsert_entity("R. Kumar", "person")
    c = mm.repo.upsert_entity("Acme", "organization")
    mm.remember("works late", entity="R. Kumar")
    mm.repo.relate(b, "works at", c)
    r.merge(a, b)
    assert mm.repo.get_entity(b) is None and "R. Kumar" in mm.repo.get_entity(a)["aliases"]
    assert mm.about("Ravi Kumar")[0].content == "works late"
    assert mm.repo.relations(a)[0]["dst_name"] == "Acme"


# ── vector index ───────────────────────────────────────────────
def _vec_count(mm, mid=None):
    sql, p = "SELECT COUNT(*) FROM memory_vectors", []
    if mid:
        sql, p = sql + " WHERE memory_id=?", [mid]
    return mm.repo.raw().execute(sql, p).fetchone()[0]


def test_vectors_follow_writes(mm):
    vi = VectorIndex(mm.repo, HashEmbedder())
    rec = mm.remember("The office wifi is Stark-5G")
    assert _vec_count(mm, rec.memory_id) == 1
    h1 = mm.repo.raw().execute("SELECT content_hash FROM memory_vectors").fetchone()[0]
    mm.repo.update(rec.memory_id, content="The office wifi is Stark-6G")
    assert mm.repo.raw().execute("SELECT content_hash FROM memory_vectors").fetchone()[0] != h1
    assert vi.search("stark 6g wifi")[0][0] == rec.memory_id
    mm.forget(rec.memory_id)
    assert _vec_count(mm) == 0  # deleted with the memory


def test_reindex_backfills_and_search_respects_filters(mm):
    a = mm.remember("Backups run nightly", category="system_config")
    b = mm.remember("Backups of photos go to the NAS", category="personal")
    vi = VectorIndex(mm.repo, HashEmbedder())  # attached after the writes
    assert _vec_count(mm) == 0
    assert vi.reindex() == 2 and vi.reindex() == 0
    assert [m for m, _ in vi.search("backups", category="personal")] == [b.memory_id]
    assert vi.search("") == [] and vi.search("backups", candidate_ids=[]) == []
    assert {m for m, _ in vi.search("backups")} == {a.memory_id, b.memory_id}


def test_embedding_failure_never_blocks_a_write(mm):
    class Broken(HashEmbedder):
        def embed(self, texts):
            raise RuntimeError("model crashed")
    VectorIndex(mm.repo, Broken())
    assert mm.remember("still stored").content == "still stored"


def test_hash_embedder_tolerates_typos():
    import numpy as np
    h = HashEmbedder()
    v = h.embed(["how do I reconect my gogle acount", "To reconnect Google, open Settings", "The garage door code"])
    assert float(v[1] @ v[0]) > 0.25 > float(v[2] @ v[0])
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)


def test_schema_upgrade_from_v1(tmp_path):
    from memory.core.memory_schema import MIGRATIONS
    db = tmp_path / "old.db"
    conn = sqlite3.connect(str(db), isolation_level=None)
    conn.executescript("BEGIN;" + MIGRATIONS[1] + "PRAGMA user_version = 1; COMMIT;")
    conn.close()
    m = MemoryManager(path=db)
    assert m.repo.schema_version == 2
    m.remember("works after the upgrade")
    assert m.retriever.recall("upgrade")[0].content == "works after the upgrade"
    m.repo.close()


# ── hybrid retrieval and ranking ───────────────────────────────
def test_retrieval_combines_methods_and_explains(mm):
    mm.remember("Ravi prefers calls after 6 pm", entity="Ravi Kumar", entity_kind="person", source_type="user_stated")
    mm.remember("The office wifi is Stark-5G", category="system_config")
    res = mm.retriever.retrieve("when can I call Ravi")
    assert res[0].record.content.startswith("Ravi prefers") and "entity" in res[0].reasons
    assert all("wifi" not in r.record.content for r in res)


def test_graph_neighbour_survives_softmax_gap(mm):
    mm.semantic.assert_fact("Krish", "leads", "Project Atlas", subject_kind="person", object_kind="project")
    mm.semantic.assert_fact("Project Atlas", "ships on", "March 3", subject_kind="project")
    mm.semantic.assert_fact("Meera", "leads", "Project Borealis", subject_kind="person", object_kind="project")

    results = mm.retriever.recall("what is Krish working on", k=3)
    contents = [record.content for record in results]
    assert "Krish leads Project Atlas" in contents
    assert "Project Atlas ships on March 3" in contents
    assert not any("Borealis" in content for content in contents)


def test_nothing_relevant_returns_nothing(mm):
    mm.remember("The office wifi is Stark-5G", importance=1.0, source_type="user_confirmed")
    assert mm.retriever.retrieve("banana bread recipe") == []


def test_outdated_and_retracted_facts(mm):
    s = mm.semantic
    s.assert_fact("Ravi", "works at", "Acme", valid_from="2025-01-01T00:00:00Z")
    s.assert_fact("Ravi", "works at", "Globex", valid_from="2026-06-01T00:00:00Z")
    now = [r.record.content for r in mm.retriever.retrieve("where does Ravi work")]
    assert now == ["Ravi works at Globex"]
    past = [r.record.content for r in mm.retriever.retrieve("where did Ravi use to work")]
    assert "Ravi works at Acme" in past
    wrong = mm.remember("Ravi's birthday is 4 May", entity="Ravi")
    mm.correct(wrong.memory_id, "Ravi's birthday is 14 May")
    hist = [r.record.content for r in mm.retriever.retrieve("what was Ravi's birthday previously")]
    assert "Ravi's birthday is 4 May" not in hist and "Ravi's birthday is 14 May" in hist


def test_type_filter_and_intent_boost(mm):
    mm.procedural.learn("reconnect_google", ["Open Settings > MAIL", "Click Reconnect"],
                        description="Reconnect the Google account")
    mm.remember("Google account reconnected on Monday", type="episodic", dedupe=False)
    assert mm.retriever.retrieve("how do I reconnect the google account")[0].record.type == "procedural"
    assert {r.record.type for r in mm.retriever.retrieve("google account", filters={"type": "episodic"})} == {"episodic"}


def test_trust_breaks_ties(mm):
    mm.remember("The standup is at 9:30", category="a", source_type="agent")
    mm.remember("The standup is at 9:30 on Tuesdays", category="b", source_type="user_confirmed")
    assert mm.retriever.retrieve("when is the standup")[0].record.source.type == "user_confirmed"


def test_retrieval_is_logged_per_agent(mm):
    mm.remember("Prefers metric units")
    mm.retriever.retrieve("units", agent="calendar")
    assert mm.repo.access_log(1)[0]["actor"] == "calendar"


# ── context builder ────────────────────────────────────────────
def _project(mm):
    mm.remember("Assistant project status: milestone 3 is next", category="project_state",
                entity="assistant project", entity_kind="project", source_type="user_confirmed")
    mm.remember("Decision: SQLite is the primary store", category="decision", entity="assistant project",
                source_type="user_confirmed")
    mm.prospective.commit("Wire retrieval into the reasoning loop", counterpart="assistant project")
    mm.episodic.record("Tests touched real files", outcome="failure", entity="assistant project",
                       error="real data written", resolution="temp DB via JARVIS_MEMORY_DB")
    mm.reflective.learn("Never let tests write to data/", context="assistant project")
    mm.remember("Ravi likes cricket", entity="Ravi")


def test_project_continuation_package(mm):
    _project(mm)
    pkg = mm.retriever.context("Continue working on the assistant project")
    assert pkg.analysis["intent"] == "continuation" and pkg.analysis["entities"] == ["assistant project"]
    for section in ("Project state", "Decisions", "Open commitments", "Past errors and fixes"):
        assert section in pkg.sections, section
    assert "fixed by: temp DB via JARVIS_MEMORY_DB" in pkg.text and "cricket" not in pkg.text
    assert pkg.tokens <= 600


def test_continuation_uses_focus_when_no_project_named(mm):
    _project(mm)
    mm.working.set_focus("assistant project")
    pkg = mm.retriever.context("ok, let's carry on")
    assert "milestone 3 is next" in pkg.text


def test_context_lines_are_attributed_and_budgeted(mm):
    a = mm.remember("Prefers short answers", category="preference", source_type="user_confirmed")
    mm.remember("Probably prefers tea over coffee", category="preference", source_type="agent")
    pkg = mm.retriever.context("what do I prefer")
    assert f"you confirmed" in pkg.text and a.memory_id in pkg.text and "unconfirmed" in pkg.text
    assert pkg.text.startswith("[MEMORY CONTEXT")
    tiny = mm.retriever.context("what do I prefer", budget_tokens=pkg.tokens - 5)
    assert len(tiny.items) == len(pkg.items) - 1 and tiny.dropped_for_budget == 1 and tiny.tokens < pkg.tokens
    assert not mm.retriever.context("zebra migration routes")
    no_ids = mm.retriever.context("what do I prefer", include_ids=False)
    assert a.memory_id not in no_ids.text


def test_context_drops_near_duplicates(mm):
    from memory.retrieval.memory_ranker import RankedMemory
    r1 = mm.remember("The assistant project uses a supervisor and five agents", category="x")
    r2 = mm.remember("The assistant project uses a supervisor and five agents.", category="y")
    pkg = context_builder.build("q", [RankedMemory(r1, 1, 1, 1), RankedMemory(r2, 0.9, 1, 0.9)])
    assert len(pkg.items) == 1


def test_episode_errors_and_fixes_are_searchable_and_grounded_in_context(mm):
    mm.episodic.record("Calendar sync failed", outcome="failure", goal="sync calendar",
                       error="expired OAuth token", resolution="Reconnect the calendar account")
    pkg = mm.retriever.context("What failed during calendar sync and how did we fix it?")
    assert "error: expired OAuth token" in pkg.text
    assert "fixed by: Reconnect the calendar account" in pkg.text


def test_keyword_fallback_does_not_retrieve_personal_memory_for_stop_words(mm):
    mm.remember("The car is due for servicing in January.", category="personal", entity="car",
                source_type="user_confirmed")

    assert mm.retriever.retrieve("what does JARVIS know about restoring data", k=3) == []


def test_ordinary_chat_uses_relevant_unified_memory_across_database_sessions(tmp_path, monkeypatch):
    from narrative.jarvis_voice import conversation_memory_context

    path = tmp_path / "continuity.db"
    first = MemoryManager(path=path)
    first.consolidator.use_llm = False
    first.repo.start_session("continuity-one", started_at="2026-10-01T09:00:00Z")
    first.repo.add_message("continuity-one", "user",
                           "Remember that the test project is called Lantern and the report must be CSV.",
                           at="2026-10-01T09:01:00Z")
    first.repo.end_session("continuity-one", ended_at="2026-10-01T09:10:00Z")
    first.consolidate("continuity-one")
    first.remember("Ravi's birthday is 14 May.", type="semantic", category="contact_fact", entity="Ravi",
                   entity_kind="person", source_type="user_stated")
    first.repo.close()

    reopened = MemoryManager(path=path)
    try:
        reopened.repo.start_session("continuity-two", started_at="2026-10-02T09:00:00Z")
        reopened.repo.add_message("continuity-two", "user", "Which report format did I specify for Lantern?",
                                  at="2026-10-02T09:01:00Z")
        monkeypatch.delenv("JARVIS_AGENT_MEMORY", raising=False)
        context = conversation_memory_context("Which report format did I specify for Lantern?", memory=reopened)
        assert "report must be CSV" in context
        assert "Ravi's birthday" not in context
        monkeypatch.setenv("JARVIS_AGENT_MEMORY", "0")
        assert conversation_memory_context("Which format does the Lantern project use?", memory=reopened) == ""
    finally:
        reopened.repo.close()
