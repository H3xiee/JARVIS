"""The existing TaskManager is the authoritative task lifecycle for linked intentions."""

import pytest

from core.task_manager import TaskManager
from memory.core.memory_manager import get_memory


@pytest.fixture
def task_manager():
    TaskManager._instance = None
    manager = TaskManager()
    yield manager
    TaskManager._instance = None


def _linked_pair(task_manager):
    mm = get_memory()
    intention = mm.prospective.commit("Review the Cedar release notes")
    task = task_manager.create_task_for_intention(intention.memory_id, title="Review Cedar release notes")
    return mm, intention, task


def _task_episode(mm, task_id):
    return [ep for ep in mm.episodic.all(limit=100)
            if ep.data.get("details", {}).get("task_id") == task_id]


def test_pending_intention_is_not_falsely_completed_or_promoted(task_manager):
    mm = get_memory()
    intention = mm.prospective.commit("Review the Cedar release notes")

    assert mm.prospective.pending()[0].memory_id == intention.memory_id
    assert mm.repo.get(intention.memory_id).data.get("task_id") is None
    assert _task_episode(mm, "") == []


@pytest.mark.parametrize(
    "terminal,expected_memory_state,expected_outcome",
    [
        ("completed", "done", "success"),
        ("failed", "pending", "failure"),
        ("cancelled", "cancelled", "cancelled"),
        ("blocked", "pending", "blocked"),
    ],
)
def test_task_terminal_outcomes_return_to_linked_intention(
    task_manager, terminal, expected_memory_state, expected_outcome
):
    mm, intention, task = _linked_pair(task_manager)
    assert mm.repo.get(intention.memory_id).data["task_id"] == task.task_id
    assert task.data["memory_intention_id"] == intention.memory_id

    if terminal == "completed":
        task_manager.complete_task(task.task_id, summary="Reviewed and approved")
    elif terminal == "failed":
        task_manager.fail_task(task.task_id, "The release notes were unavailable")
    elif terminal == "cancelled":
        task_manager.cancel_task(task.task_id, "Operator cancelled the review")
    else:
        task_manager.block_task(task.task_id, "Waiting for the release build")

    updated = mm.repo.get(intention.memory_id)
    assert updated.data["state"] == expected_memory_state
    assert updated.data["task_state"] == task.state
    assert updated.data["task_id"] == task.task_id
    assert (updated.status == "archived") == (expected_memory_state in ("done", "cancelled"))
    episodes = _task_episode(mm, task.task_id)
    assert len(episodes) == 1 and episodes[0].data["outcome"] == expected_outcome
    source = mm.repo.sources(episodes[0].memory_id)[0]
    assert source["reference"] == f"task:{task.task_id}:{task.state.lower()}"
    assert episodes[0].data["details"]["intention_id"] == intention.memory_id

    # Re-delivery of the same terminal event is safe and does not add another episode.
    if terminal == "completed":
        task_manager.complete_task(task.task_id, summary="Reviewed and approved")
    elif terminal == "failed":
        task_manager.fail_task(task.task_id, "The release notes were unavailable")
    elif terminal == "cancelled":
        task_manager.cancel_task(task.task_id, "Operator cancelled the review")
    else:
        task_manager.block_task(task.task_id, "Waiting for the release build")
    assert len(_task_episode(mm, task.task_id)) == 1


def test_failed_attempt_can_be_retried_with_a_new_task_id(task_manager):
    mm, intention, failed = _linked_pair(task_manager)
    task_manager.fail_task(failed.task_id, "Build artifact was missing")
    retry = task_manager.create_task_for_intention(intention.memory_id, title="Retry Cedar release review")
    task_manager.complete_task(retry.task_id, summary="Review complete")

    updated = mm.repo.get(intention.memory_id)
    assert updated.data["task_ids"] == [failed.task_id, retry.task_id]
    assert updated.data["task_id"] == retry.task_id and updated.data["state"] == "done"
    assert {ep.data["outcome"] for ep in _task_episode(mm, failed.task_id) + _task_episode(mm, retry.task_id)} == {
        "failure", "success"
    }


def test_unlinked_task_does_not_change_any_prospective_intention(task_manager):
    mm = get_memory()
    intention = mm.prospective.commit("Review the Cedar release notes")
    task = task_manager.create_task("generic_skill", "Unrelated system check")
    task_manager.complete_task(task.task_id, summary="System check complete")

    current = mm.repo.get(intention.memory_id)
    assert current.data["state"] == "pending" and current.data.get("task_id") is None
