"""Crash-released process lock and expiring SQLite lease for consolidation."""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from pathlib import Path

logger = logging.getLogger(__name__)

OWNER_KEY = "consolidation_lease_owner"
EXPIRES_KEY = "consolidation_lease_expires_at"


class ConsolidationLease:
    """Serialize consolidators across processes sharing one local SQLite file.

    The OS lock is the fencing mechanism: it is exclusive for the entire run
    and the kernel releases it if the process dies. SQLite metadata is a
    renewable lease; if a process dies, the next owner waits for that lease to
    expire before taking over. Per-message source references make crash replay
    idempotent after ownership transfers.
    """

    def __init__(self, repo, duration: float = 30.0):
        self.repo = repo
        self.duration = max(0.1, float(duration))
        self.owner = uuid.uuid4().hex
        self._fd: int | None = None
        self._heartbeat_stop = threading.Event()
        self._heartbeat: threading.Thread | None = None
        self._memory_only = str(repo.path) == ":memory:"

    @property
    def lock_path(self) -> Path:
        return Path(str(self.repo.path) + ".consolidation.lock")

    def acquire(self) -> tuple[bool, float]:
        """Return (acquired, seconds_until_stale_lease_expires)."""
        if not self._memory_only and not self._lock_file():
            return False, 0.0

        now = time.time()
        try:
            with self.repo._tx() as conn:
                meta = dict(conn.execute(
                    "SELECT key, value FROM meta WHERE key IN (?, ?)", (OWNER_KEY, EXPIRES_KEY)
                ).fetchall())
                existing_owner = meta.get(OWNER_KEY)
                try:
                    expires = float(meta.get(EXPIRES_KEY) or 0)
                except (ValueError, TypeError):
                    expires = 0.0
                if existing_owner and existing_owner != self.owner and expires > now:
                    retry = expires - now
                    self._unlock_file()
                    return False, retry
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (OWNER_KEY, self.owner))
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                              (EXPIRES_KEY, str(now + self.duration)))
            self._heartbeat_stop.clear()
            self._heartbeat = threading.Thread(target=self._renew_loop, name="memory-consolidation-lease",
                                               daemon=True)
            self._heartbeat.start()
            return True, 0.0
        except Exception:
            self._unlock_file()
            raise

    def _lock_file(self) -> bool:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
        fd = os.open(str(self.lock_path), flags, 0o600)
        if os.fstat(fd).st_size == 0:
            os.write(fd, b"\0")
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        self._fd = fd
        return True

    def _renew_loop(self) -> None:
        interval = max(0.05, self.duration / 3.0)
        while not self._heartbeat_stop.wait(interval):
            try:
                with self.repo._tx() as conn:
                    row = conn.execute("SELECT value FROM meta WHERE key=?", (OWNER_KEY,)).fetchone()
                    if row is None or row[0] != self.owner:
                        logger.error("[memory] consolidation lease ownership changed")
                        return
                    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                                 (EXPIRES_KEY, str(time.time() + self.duration)))
            except Exception as exc:
                logger.warning("[memory] consolidation lease renewal failed: %s", type(exc).__name__)

    def release(self) -> None:
        self._heartbeat_stop.set()
        if self._heartbeat is not None and self._heartbeat is not threading.current_thread():
            self._heartbeat.join(timeout=max(0.1, self.duration / 3.0 + 0.1))
        try:
            with self.repo._tx() as conn:
                row = conn.execute("SELECT value FROM meta WHERE key=?", (OWNER_KEY,)).fetchone()
                if row is not None and row[0] == self.owner:
                    conn.execute("DELETE FROM meta WHERE key IN (?, ?)", (OWNER_KEY, EXPIRES_KEY))
        except Exception as exc:
            logger.warning("[memory] consolidation lease release failed: %s", type(exc).__name__)
        self._unlock_file()

    def _unlock_file(self) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            os.close(fd)
