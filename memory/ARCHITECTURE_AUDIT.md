# JARVIS memory architecture audit

**Validation date:** 2 December 2026  
**Scope:** existing six-store memory system, lifecycle reliability, retrieval in ordinary chat, and agent execution history.  
**Persistence:** no schema migration; SQLite schema remains version 2. Per-session consolidation cursors use the existing `meta` table. All benchmark databases are temporary.

## Architecture

```mermaid
flowchart TD
    U[Conversation messages] --> S[Session messages]
    S --> C[Consolidator]
    C --> X[Extract, ground, redact, score]
    X -->|facts and preferences| SEM[Semantic]
    X -->|commitments| PROS[Prospective]
    X -->|rules and decisions| SEM
    X -->|experience| EP[Episodic]
    EP --> REF[Reflective lessons]
    W[Task scratchpad and focus] --> C
    PROC[Validated workflows] --> R[Hybrid retrieval]
    SEM --> R
    PROS --> R
    EP --> R
    REF --> R
    W --> R
    R --> CTX[Ranked, attributed context]
    CTX --> CHAT[Ordinary conversation]
    CTX --> AG[Agent memory profiles]
    AG --> SUP[Supervisor tool loop]
    SUP -->|finished run, task id, outcome| EP
    DB[(MemoryRepository / SQLite)] --- SEM
    DB --- PROS
    DB --- EP
    DB --- REF
    DB --- PROC
    DB --- W
```

All six stores are typed views through `MemoryManager` and `MemoryRepository`; the unified `memories` table and subtype tables hold the records. Repository writes keep source provenance, versions, access logs, entities, and relationships. Retrieval uses text, optional vectors, entity and temporal signals, then ranking and a bounded context builder. Agent profiles filter which memory types and trust classes each agent can see.

| Store | Purpose | Lifecycle |
|---|---|---|
| Working | Short-lived, scoped scratchpad and current focus | Key replacement and TTL expiry |
| Episodic | Conversation and agent events, outcomes, failures, fixes | Repeated events remain separate; task runs carry task IDs |
| Semantic | Facts, preferences, project state, and decisions | Provenance and version history; immutable conflicts can remain disputed |
| Procedural | Reusable named workflows and recorded outcomes | Steps are versioned; confidence follows observed results |
| Prospective | Commitments and reminders | Pending until completed/cancelled; archived outcomes remain inspectable |
| Reflective | Lessons and insights derived from episodes | Evidence-linked and reinforced idempotently |

## Findings and changes

- Replaced the global conversation-message checkpoint as the active cursor with a cursor per session. A newer session no longer skips messages from an older session. The legacy global metadata is left intact and ignored.
- Consolidation advances a session cursor only after extraction and all candidate writes succeed. A failure blocks later messages in that session for retry while other sessions can continue. Stable candidate provenance makes a replay after a partial write idempotent, including records written by the older one-reference-per-message format.
- Conversation episodes are reused by session provenance on replay, avoiding duplicate summaries after a crash between episode creation and session metadata update.
- Ordinary chat now requests a small, query-ranked memory context from the unified memory system rather than injecting broad legacy summaries and a prior session summary into every prompt. The agent memory switch still disables this context.
- Episodic error and resolution fields are included in search/context and secret-redacted before storage.
- Conflicting assertions for immutable predicates (for example, a birthday) remain disputed until an explicit correction/resolution instead of the later assertion silently superseding the earlier one.
- Expanded the repeatable conversation benchmark with 48 lifecycle, continuity, privacy, failure-recovery, and isolation scenarios. The existing 44 scenarios remain.

## Evaluation results

The full 92-case suite ran with the deterministic hash embedder in isolated temporary databases:

| Measure | Result |
|---|---:|
| Passed / failed / pending | 91 / 0 / 1 |
| Recall precision / coverage | 0.9903 / 1.0000 |
| Incorrect or forbidden retrieval rate | 0.0000 |
| Duplicate rate / write failures | 0.0000 / 0 |
| Context relevance | 1.0000 |
| Cross-session recall | 1.0000 |
| Memory-write case rate | 21/21 |
| Goal-state scenarios | 7/7 |
| Privacy-boundary scenarios | 5/5 |
| Contradiction scenarios | 5/5 |
| Consolidation reliability scenarios | 4/4 |
| Irrelevant personal-memory retrieval rate | 0.0000 |
| Recall latency p50 / max | 5.57 / 52.72 ms |
| Context tokens (suite aggregate) | 1,907 |

The one pending case is `paraphrase_recall`, which requires the optional neural MiniLM embedder. It was not counted as a pass or failure. “Memory-write case rate” is the pass rate over tagged scenarios, not record-level extraction precision. The recovery scenarios intentionally emit extraction/persistence failure warnings while verifying that retries succeed.

Completed tests:

- `pytest tests/memory -q`: **193 passed**.
- `pytest tests/agents/test_tool_loop.py tests/test_conversation_evaluation.py -q`: **35 passed**.
- `pytest tests/agents/test_supervisor.py -q`: **7 passed, 1 failed**. The failure is `test_handle_returns_immediately_and_result_spoken`: dispatch took 88–97 ms against its 50 ms assertion on two runs. It is reproducible in this environment and is not an asyncio startup failure; the test body ran. This memory task did not change Supervisor dispatch, so the latency issue is recorded for follow-up rather than changed here.
- Full benchmark: **91 passed, 0 failed, 1 pending** as detailed above.

The first in-sandbox pytest attempts stalled before the affected test body: a raw `asyncio.run(asyncio.sleep(0))` probe also hung while Windows created the event-loop socket pair. The identical probe succeeded outside the sandbox (`ProactorEventLoop`, `asyncio-run-ok`), and both pytest suites then completed outside it. This isolates the startup failure to the sandbox environment rather than the application’s async startup. No test was excluded to obtain the completed results.

## Task tracking and boundaries

Supervisor completion records are written as episodic history, attributed to the agent and linked to a `task_id`. The repository also has an in-memory `TaskManager` for active task state. Prospective memory is a separate commitment/reminder store. No durable authoritative task registry or reliable task-id link from prospective intentions was found; this work does not add a second task tracker or auto-complete intentions based on a vaguely similar agent episode. An explicit completion link remains future integration work.

## Remaining limitations

- Consolidation uses a per-instance thread lock. It prevents overlapping threads in one `MemoryConsolidator`, but is not a database lease for multiple application processes sharing the same database.
- The optional LLM extractor can fail back to deterministic rule extraction, so extraction quality depends on the configured provider and rules. The benchmark uses deterministic fixtures and does not measure production LLM extraction quality.
- Neural paraphrase retrieval remains unverified in this hash-embedder run.
- The first-use legacy migration can add latency. It is guarded by the existing migration path, but this benchmark does not measure a user’s full legacy dataset.
- A prospective intention can remain pending until it is explicitly completed or cancelled; task episodes do not automatically update it.
- The dedicated Supervisor suite exposes an initial dispatch latency regression (88–97 ms in the observed test versus a 50 ms threshold); this should be profiled and fixed separately.

## Manual verification

From the repository root, run the benchmark with the project virtual environment:

```powershell
$env:JARVIS_MEMORY_EMBEDDER = "hash"
.\.venv\Scripts\python.exe -m memory.benchmarks.run
```

Run the regression suites with:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/memory -q
.\.venv\Scripts\python.exe -m pytest tests/agents/test_tool_loop.py tests/test_conversation_evaluation.py -q
```

The benchmark runner creates temporary databases. The pytest suite also configures isolated database paths through test fixtures. On this Windows setup, run pytest in an environment where asyncio can create its local socket pair; the sandboxed invocation hung before the affected test body, while the same commands completed outside the sandbox.
