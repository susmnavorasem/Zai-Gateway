# -*- coding: utf-8 -*-

"""Regression tests for the GUI single-task guard (``_busy`` reset path).

Bug: ``AppController._busy`` is a single-task guard. It is set True in
``_run_task`` and is only cleared by the ``finished``/``failed`` slots. The
``Task`` is a ``QRunnable`` that the pool auto-deletes after ``run()`` returns;
nothing kept a strong reference to it, so the ``Task`` + its ``_TaskSignals``
``QObject`` could be garbage-collected before the queued terminal slot was
delivered on the GUI thread. The slot then never ran, ``_busy`` stayed True
forever, and every later action (including "Import local ZCode") was rejected
with "Another operation is in progress…".

The fix keeps a strong ref in ``self._active_tasks`` until a terminal slot fires
and resets the guard from BOTH the finished and failed paths via
``_release_task``. These tests drive the REAL guard methods (bound to a tiny
stub controller) with REAL ``Task``/``_TaskSignals`` objects, so the contract is
exercised, not a copy of it.

They need PySide6 (already required by the GUI); skipped cleanly if absent.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from gui.app import AppController  # noqa: E402
from gui.workers import Task  # noqa: E402


class _Sink:
    """Records the last call so assertions can read it back."""

    def __init__(self) -> None:
        self.messages: list[str] = []
        self.notes: list[tuple] = []
        self.emits = 0

    # window.flash_message / tray.notify shims
    def flash_message(self, msg: str) -> None:
        self.messages.append(msg)

    def notify(self, *args, **kwargs) -> None:
        self.notes.append((args, kwargs))

    # signal.emit shim
    def emit(self) -> None:
        self.emits += 1


class _StubController:
    """Minimal object exposing only what the guard methods touch.

    The real, unbound ``AppController`` methods are bound to this object, so the
    production logic is what runs — no reimplementation.
    """

    def __init__(self) -> None:
        self._busy = False
        self._active_tasks: set[Task] = set()
        self._window = _Sink()
        self._tray = _Sink()
        self._request_poll = _Sink()
        self._request_log_read = _Sink()
        self.started: list[Task] = []

        class _Pool:
            def __init__(self, owner: "_StubController") -> None:
                self._owner = owner

            def start(self, task: Task) -> None:
                # Do NOT auto-run; tests drive terminal signals explicitly.
                self._owner.started.append(task)

        self._pool = _Pool(self)

    # bind the real guard implementation
    _run_task = AppController._run_task
    _release_task = AppController._release_task
    _task_complete = AppController._task_complete
    _task_failed = AppController._task_failed


def _noop_task() -> Task:
    return Task(lambda: ("noop", None))


class TestTaskGuardReset:
    def test_run_task_sets_busy_and_keeps_strong_ref(self):
        c = _StubController()
        task = _noop_task()
        c._run_task(task, on_done=lambda r: None)

        assert c._busy is True
        assert task in c._active_tasks  # strong ref held -> no premature GC
        assert c.started == [task]

    def test_finished_clears_guard_and_drops_ref_and_calls_on_done(self):
        c = _StubController()
        task = _noop_task()
        seen = []
        c._run_task(task, on_done=lambda r: seen.append(r))

        # emit the REAL terminal signal -> direct (same-thread) slot fires now
        task.signals.finished.emit(("import", "result"))

        assert c._busy is False           # guard cleared
        assert task not in c._active_tasks  # ref dropped (no leak)
        assert seen == [("import", "result")]
        # post-action refresh fired
        assert c._request_poll.emits == 1
        assert c._request_log_read.emits == 1

    def test_failed_path_also_clears_guard(self):
        c = _StubController()
        task = _noop_task()
        c._run_task(task, on_done=lambda r: None)

        task.signals.failed.emit("boom")

        assert c._busy is False           # guard cleared on error too
        assert task not in c._active_tasks
        assert any("boom" in m for m in c._window.messages)

    def test_on_done_raising_still_leaves_guard_clear(self):
        """Even if the on_done callback explodes, _busy must already be False.

        ``_release_task`` runs BEFORE ``on_done`` in ``_task_complete``, so the
        guard is cleared regardless of what the callback does. (Qt's signal
        dispatch swallows the exception from the slot, printing a traceback, so
        ``emit`` itself does not propagate it — what matters is the guard state.)
        """
        c = _StubController()
        task = _noop_task()

        def boom(_):
            raise RuntimeError("callback failed")

        c._run_task(task, on_done=boom)
        task.signals.finished.emit(("x", None))

        assert c._busy is False
        assert task not in c._active_tasks

    def test_second_action_rejected_while_busy_then_allowed_after_finish(self):
        c = _StubController()
        first = _noop_task()
        c._run_task(first, on_done=lambda r: None)

        # A second action while busy must be rejected and never started.
        second = _noop_task()
        c._run_task(second, on_done=lambda r: None)
        assert second not in c._active_tasks
        assert c.started == [first]
        assert any("Another operation is in progress" in m for m in c._window.messages)

        # After the first finishes, the guard frees up and the next action runs.
        first.signals.finished.emit(("first", None))
        assert c._busy is False

        third = _noop_task()
        c._run_task(third, on_done=lambda r: None)
        assert c._busy is True
        assert third in c._active_tasks
        assert c.started == [first, third]
