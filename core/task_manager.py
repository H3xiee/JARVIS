import threading
import time
import logging
from typing import Dict, List, Optional, Any
from core.task import Task, TaskState, TaskType, TaskFinding
from core.event_bus import get_event_bus

logger = logging.getLogger(__name__)

class TaskManager:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(TaskManager, cls).__new__(cls)
                cls._instance._tasks: Dict[str, Task] = {}
                cls._instance._active_task_id: Optional[str] = None
                cls._instance._bus = get_event_bus()
            return cls._instance

    def create_task(self, type_: str, title: str, data: Optional[Dict[str, Any]] = None,
                    intention_id: Optional[str] = None) -> Task:
        task_data = dict(data or {})
        intention_id = intention_id or task_data.get("memory_intention_id")
        task = Task(type=type_, title=title, data=task_data)
        if intention_id:
            task.data["memory_intention_id"] = str(intention_id)
            from memory.core.memory_manager import get_memory
            get_memory().prospective.link_task(str(intention_id), task.task_id)
        with self._lock:
            self._tasks[task.task_id] = task
            self._active_task_id = task.task_id

        payload = {"task": task.to_dict()}
        self._bus.emit("task.created", payload)
        self.update_state(task.task_id, TaskState.RUNNING.value, "Task started...")
        return task

    def create_task_for_intention(self, intention_id: str, type_: str = TaskType.GENERIC_SKILL.value,
                                  title: Optional[str] = None, data: Optional[Dict[str, Any]] = None) -> Task:
        """Promote one pending intention into the existing TaskManager lifecycle."""
        from memory.core.memory_manager import get_memory
        intention = get_memory().repo.get(str(intention_id))
        if intention is None or intention.type != "prospective" or intention.data.get("state") != "pending":
            raise KeyError(f"pending intention not found: {intention_id}")
        return self.create_task(type_, title or intention.content, data, intention_id=str(intention_id))

    def _record_linked_outcome(self, task: Task, state: str, note: str = "") -> None:
        intention_id = task.data.get("memory_intention_id")
        if not intention_id:
            return
        try:
            from memory.core.memory_manager import get_memory
            mm = get_memory()
            mm.prospective.record_task_outcome(intention_id, task.task_id, state, note)
            reference = f"task:{task.task_id}:{state.lower()}"
            with mm.repo._lock:
                exists = mm.repo.raw().execute(
                    "SELECT 1 FROM memory_sources WHERE reference=? LIMIT 1", (reference,)
                ).fetchone()
            if exists:
                return
            outcome = {"COMPLETED": "success", "FAILED": "failure", "CANCELLED": "cancelled",
                       "BLOCKED": "blocked"}[state]
            mm.episodic.record(
                f"Task {state.lower()}: {task.title}" + (f" — {note}" if note else ""),
                outcome=outcome, agent="task_manager", goal=task.title,
                details={"task_id": task.task_id, "intention_id": intention_id, "task_state": state},
                error=note if state == "FAILED" else None,
                source="system", reference=reference,
            )
        except Exception as exc:
            logger.warning("Could not persist linked task outcome (%s)", type(exc).__name__)

    def update_state(self, task_id: str, state: str, message: str = ""):
        task = self.get_task(task_id)
        if not task:
            return
        with self._lock:
            task.state = state
            task.updated_at = time.time()
            if message:
                task.progress_msg = message

        payload = {"task_id": task_id, "state": state, "message": message, "task": task.to_dict()}
        self._bus.emit("task.started" if state == TaskState.RUNNING.value else "task.updated", payload)

    def update_progress(self, task_id: str, progress_pct: int, message: str):
        task = self.get_task(task_id)
        if not task:
            return
        with self._lock:
            task.progress_pct = max(0, min(100, progress_pct))
            task.progress_msg = message
            task.updated_at = time.time()
            if message:
                logs = task.data.setdefault("logs", [])
                if not logs or logs[-1] != message:
                    logs.append(message)

        payload = {
            "task_id": task_id,
            "progress": task.progress_pct,
            "message": message,
            "logs": task.data.get("logs", []),
            "task": task.to_dict()
        }
        self._bus.emit("task.progress", payload)

    def add_log(self, task_id: str, message: str):
        task = self.get_task(task_id)
        if not task:
            return
        with self._lock:
            logs = task.data.setdefault("logs", [])
            if message and (not logs or logs[-1] != message):
                logs.append(message)
            task.progress_msg = message
            task.updated_at = time.time()

        payload = {
            "task_id": task_id,
            "message": message,
            "logs": task.data.get("logs", []),
            "task": task.to_dict()
        }
        self._bus.emit("task.progress", payload)

    def add_finding(self, task_id: str, finding: TaskFinding):
        task = self.get_task(task_id)
        if not task:
            return
        with self._lock:
            task.findings.append(finding)
            task.updated_at = time.time()

        payload = {
            "task_id": task_id,
            "finding": finding.to_dict(),
            "findings_count": len(task.findings),
            "task": task.to_dict()
        }
        self._bus.emit("task.finding", payload)

    def complete_task(self, task_id: str, summary: str = "", extra_data: Optional[Dict[str, Any]] = None):
        task = self.get_task(task_id)
        if not task:
            return
        with self._lock:
            task.state = TaskState.COMPLETED.value
            task.summary = summary or f"{len(task.findings)} items returned"
            task.progress_pct = 100
            task.updated_at = time.time()
            if extra_data:
                task.data.update(extra_data)

        self._record_linked_outcome(task, TaskState.COMPLETED.value, task.summary)

        payload = {
            "task_id": task_id,
            "summary": task.summary,
            "task": task.to_dict()
        }
        self._bus.emit("task.completed", payload)

    def fail_task(self, task_id: str, error_msg: str):
        task = self.get_task(task_id)
        if not task:
            return
        with self._lock:
            task.state = TaskState.FAILED.value
            task.summary = f"Failed: {error_msg}"
            task.updated_at = time.time()

        self._record_linked_outcome(task, TaskState.FAILED.value, error_msg)

        payload = {
            "task_id": task_id,
            "error": error_msg,
            "task": task.to_dict()
        }
        self._bus.emit("task.failed", payload)

    def cancel_task(self, task_id: str, reason: str = "Cancelled by operator"):
        task = self.get_task(task_id)
        if not task:
            return
        with self._lock:
            task.state = TaskState.CANCELLED.value
            task.summary = reason
            task.updated_at = time.time()
        self._record_linked_outcome(task, TaskState.CANCELLED.value, reason)
        self._bus.emit("task.cancelled", {"task_id": task_id, "reason": reason, "task": task.to_dict()})

    def block_task(self, task_id: str, reason: str):
        task = self.get_task(task_id)
        if not task:
            return
        with self._lock:
            task.state = TaskState.BLOCKED.value
            task.summary = reason
            task.updated_at = time.time()
        self._record_linked_outcome(task, TaskState.BLOCKED.value, reason)
        self._bus.emit("task.blocked", {"task_id": task_id, "reason": reason, "task": task.to_dict()})

    def minimize_task(self, task_id: Optional[str] = None):
        target_id = task_id or self._active_task_id
        if not target_id:
            return
        task = self.get_task(target_id)
        if not task:
            return
        with self._lock:
            task.is_minimized = True
            task.state = TaskState.MINIMIZED.value
            task.updated_at = time.time()

        payload = {"task_id": target_id, "task": task.to_dict()}
        self._bus.emit("task.minimized", payload)

    def expand_task(self, task_id: str):
        task = self.get_task(task_id)
        if not task:
            return
        with self._lock:
            task.is_minimized = False
            task.state = TaskState.RUNNING.value if task.progress_pct < 100 else TaskState.COMPLETED.value
            task.updated_at = time.time()
            self._active_task_id = task_id

        payload = {"task_id": task_id, "task": task.to_dict()}
        self._bus.emit("task.maximized", payload)

    def close_task(self, task_id: str):
        task = self.get_task(task_id)
        if not task:
            return
        with self._lock:
            if self._active_task_id == task_id:
                self._active_task_id = None
            if task_id in self._tasks:
                del self._tasks[task_id]

        payload = {"task_id": task_id}
        self._bus.emit("task.closed", payload)

    def select_task_item(self, task_id: str, index: int) -> Optional[TaskFinding]:
        task = self.get_task(task_id)
        if not task or not (0 <= index < len(task.findings)):
            return None
        with self._lock:
            task.selected_index = index
            task.updated_at = time.time()
            finding = task.findings[index]

        payload = {
            "task_id": task_id,
            "selected_index": index,
            "finding": finding.to_dict(),
            "task": task.to_dict()
        }
        self._bus.emit("task.updated", payload)
        return finding

    def get_task(self, task_id: str) -> Optional[Task]:
        with self._lock:
            return self._tasks.get(task_id)

    def get_active_task(self) -> Optional[Task]:
        with self._lock:
            if self._active_task_id:
                return self._tasks.get(self._active_task_id)
            return None

    def list_tasks(self) -> List[Task]:
        with self._lock:
            return list(self._tasks.values())

def get_task_manager() -> TaskManager:
    return TaskManager()
