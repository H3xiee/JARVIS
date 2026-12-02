# Phase 3.5 — Memory Reliability and Live Integration

Date: 2 December 2026

All work stayed in the local working tree. No files were staged, committed, pushed, or published.

## Findings and changes

The Phase 3.5-specific implementation files are identified under each finding above. The working tree also contains uncommitted local work from the earlier personality, voice, and memory phases; those files were not all introduced by this Phase 3.5 investigation. The complete current local change set is:

- Modified: `config.yaml.example`; `core/agents/desktop_bridge.py`; `core/agents/narration_queue.py`; `core/agents/supervisor.py`; `core/agents/tool_loop.py`; `core/task.py`; `core/task_manager.py`; `frontend/desktop.py`; `memory/benchmarks/run.py`; `memory/core/memory_repository.py`; `memory/intelligence/memory_consolidation.py`; `memory/retrieval/context_builder.py`; `memory/retrieval/memory_ranker.py`; `memory/retrieval/query_analysis.py`; `memory/retrieval/semantic_search.py`; `memory/stores/episodic_memory.py`; `memory/stores/prospective_memory.py`; `memory/stores/semantic_memory.py`; `narrative/jarvis_voice.py`.
- Added: `core/redaction.py`; `evaluation/`; `memory/ARCHITECTURE_AUDIT.md`; `memory/PHASE_3_5_REPORT.md`; `memory/benchmarks/conversations/09_lifecycle_continuity.json`; `memory/intelligence/consolidation_lease.py`; `narrative/conversation_evaluation.py`; `narrative/personality_engine.py`; `narrative/personality_evaluation.py`; `narrative/personality_provider_evaluation.py`; `narrative/voice_engine.py`; `narrative/voice_evaluation.py`.

### Multi-process consolidation

Consolidation previously used only an in-process lock. Added an OS advisory lock plus a renewable owner/expiry lease in the existing SQLite `meta` table. The OS releases the lock on process exit; another process waits for the lease to expire before taking ownership. Per-message checkpoints and stable provenance references make retries idempotent. The existing six stores and schema version remain intact; no database migration was added.

Changed: `memory/intelligence/consolidation_lease.py`, `memory/intelligence/memory_consolidation.py`, `tests/memory/test_memory_consolidation.py`.

### Intention/task outcomes

The existing `TaskManager` remains the task lifecycle. An explicit intention link now retains the prospective memory ID, records task ID history, and returns completed, failed, cancelled, and blocked outcomes to that intention. Outcome episodes retain task and intention provenance, and duplicate terminal notifications are idempotent. Pending intentions remain pending until a task is explicitly linked and completed; unrelated tasks do not affect them.

Changed: `core/task.py`, `core/task_manager.py`, `memory/stores/prospective_memory.py`, `memory/stores/episodic_memory.py`, `tests/memory/test_task_intention_linkage.py`.

Task lifecycle state is still held in the existing in-memory `TaskManager`; only linked intention outcome and episode records are persisted. Persistence failures are logged and do not currently have a durable retry queue. The ordinary desktop conversation path did not promote the test intention into a task during this live run.

### Neural retrieval and graph retrieval

MiniLM was installed and its model was already available in the local cache. The paraphrase benchmark passed with precision and coverage both 1.0. Additional isolated queries found two paraphrases with MiniLM where hash retrieval found none. A stop-word-only query previously surfaced an unrelated personal record through keyword fallback; common filler terms are now removed from that fallback query.

The benchmark also exposed a separate reproducible defect: the final score-gap filter discarded an explicitly graph-linked one-hop result. Graph candidates now survive that filter. The graph-neighbour case passes with both hash and MiniLM retrieval after the fix.

Changed: `memory/core/memory_repository.py`, `memory/retrieval/memory_ranker.py`, `tests/memory/test_memory_retrieval.py`.

MiniLM's first benchmark query was slow while the local model initialized: paraphrase case p50 1,326.52 ms, max 2,365.07 ms; graph case 1,164.87 ms. These are single-case benchmark runs, not steady-state desktop latency measurements.

### Supervisor dispatch latency

The `<50 ms` assertion measured a cold first call at roughly 80 ms outside the profiler and 88–97 ms in earlier test runs. Warm calls measured roughly 0.17–0.40 ms. Profiling increased the first call to about 150 ms. This pattern points to one-time import/startup work rather than database access or repeated event-loop scheduling. The Supervisor had been importing the voice module just to redact text; redaction now lives in a lightweight shared module. The unchanged `<50 ms` Supervisor regression test passes after that extraction.

Changed: `core/redaction.py`, `core/agents/supervisor.py`, `narrative/jarvis_voice.py`.

### Desktop session validation

The visible JARVIS application was run against an isolated temporary database, `jarvis-phase35-live.db`.

Session A, observed in the desktop UI:

| User message | Assistant response |
| --- | --- |
| “Remember that the Cedar test project is in migration validation and the report format is CSV. I intend to review the import report on 18 December.” | “I have noted the Cedar test project is in migration validation, the report format is CSV, and you plan to review the import report on 18 December.” |
| “For this test, the Cedar import failed when its lease expired and blocked the worker. We fixed it by restarting the worker.” | “Understood. A lease expiry triggered the Cedar import block, and a worker restart resolved it. I have that logged for the 18 December review.” |
| “Ravi is a fictional test contact; his birthday is 3 March.” | “I have logged Ravi as a test contact with a birthday of 3 March for the Cedar project records.” |

After closing and reopening the JARVIS window, I asked: “What phase is the Cedar test project in, and what format should its report use?” The response was: “The Cedar test project is in migration validation, and its report should use CSV format.”

This is **restart persistence, not a verified new conversation session**. Inspection showed the app reused the same `session_id`; `SessionMemory` intentionally resumes a conversation until two hours of inactivity. In the isolated DB, the Cedar facts had not yet been consolidated and the prospective-intention table was empty at observation time. Therefore this result does not prove cross-session semantic or prospective retrieval, task creation, or task completion. No task was dispatched, and the assistant did not claim the review was complete. Provider/model identity and exact request latency were not exposed in the UI/session record, so they are not reported.

## Regression results

- `pytest tests/memory/test_memory_consolidation.py tests/memory/test_task_intention_linkage.py tests/memory/test_memory_retrieval.py -q` with MiniLM: **96 passed**.
- `pytest tests/memory/test_memory_retrieval.py tests/memory/test_memory_benchmarks.py -q` with hash embeddings: **39 passed**.
- MiniLM benchmark `paraphrase_recall`: **1 pass**, precision 1.0, coverage 1.0.
- MiniLM benchmark `graph_neighbour` after the fix: **1 pass**, precision 1.0, coverage 1.0.
- `pytest tests/agents/test_supervisor.py::test_handle_returns_immediately_and_result_spoken -q`: **1 passed**.
- Personality progress/redaction checks: **2 passed, 3 deselected**.
- A broader `pytest tests/memory` attempt stopped making visible progress after partial output and was interrupted. It is not counted as a pass. The benchmark initially identified the graph-neighbour defect; that case and the default-hash benchmark suite passed after the fix.

## Remaining limitations and next steps

1. Run a real new-session desktop test after the app's two-hour session boundary, or add a supported “new conversation” action that keeps archived history intact. Then verify semantic facts, episodic failure/fix, prospective retrieval, correction disputes, and irrelevant-memory suppression through the UI.
2. Test the desktop's intention-to-task promotion path. Current tests verify the existing `TaskManager` integration directly, but the ordinary conversational path did not create an authoritative task in this live session.
3. Add a durable retry mechanism for linked task outcome writes if process-level guarantees are required; current task state itself remains in memory.
4. Measure MiniLM retrieval after warm-up on the target desktop before treating its cold-start latency as normal interaction latency.

The engine is suitable for supervised conversation testing, but the requested live cross-session memory and desktop task-lifecycle validation remains incomplete. This report does not claim those integrations are fully proven.
