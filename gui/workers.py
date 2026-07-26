"""Qt worker threads.

All blocking work (HTTP requests, process start/stop, log tailing) must run off
the GUI thread or the window freezes. Each worker is a ``QThread``-friendly
``QObject`` moved onto a thread, or a one-shot ``QRunnable``. Results are
delivered back to the UI exclusively via signals (thread-safe in Qt).
"""

from __future__ import annotations

import time
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, Signal, Slot

from .api import ApiResult, GatewayApiClient
from .gateway import GatewayProcess, ProcessActionResult
from .models import Config, GatewayStatus, connect_status_label


# --------------------------------------------------------------------------- #
# Generic one-shot task runner
# --------------------------------------------------------------------------- #
class _TaskSignals(QObject):
    finished = Signal(object)   # result (any)
    failed = Signal(str)        # error message


class Task(QRunnable):
    """Run an arbitrary callable on the global thread pool, emit the result."""

    def __init__(self, fn: Callable[[], Any]) -> None:
        super().__init__()
        self._fn = fn
        self.signals = _TaskSignals()

    @Slot()
    def run(self) -> None:  # noqa: D401
        try:
            result = self._fn()
        except Exception as exc:  # never let a worker crash the pool
            self.signals.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.signals.finished.emit(result)


# --------------------------------------------------------------------------- #
# Periodic poller (status + accounts) running on its own thread
# --------------------------------------------------------------------------- #
class Poller(QObject):
    status_ready = Signal(object)        # GatewayStatus
    accounts_ready = Signal(object)      # ApiResult(data=AccountsSnapshot) | ApiResult(error)
    tick_error = Signal(str)

    def __init__(
        self,
        config: Config,
        gateway: GatewayProcess,
        api: GatewayApiClient,
    ) -> None:
        super().__init__()
        self._config = config
        self._gateway = gateway
        self._api = api
        self._running = False

    @Slot()
    def start_loop(self) -> None:
        self._running = True
        self._poll_once()

    @Slot()
    def stop_loop(self) -> None:
        self._running = False

    @Slot()
    def poll_now(self) -> None:
        """Trigger an immediate out-of-band poll (e.g. after an action)."""
        self._poll_once()

    def _poll_once(self) -> None:
        try:
            status: GatewayStatus = self._gateway.status()
            self.status_ready.emit(status)
        except Exception as exc:
            self.tick_error.emit(f"status poll failed: {exc}")
            status = None  # type: ignore[assignment]

        # only hit the API when the port is actually up
        if status is not None and status.healthy:
            result = self._api.get_accounts()
            self.accounts_ready.emit(result)
        else:
            self.accounts_ready.emit(
                ApiResult(ok=False, error="gateway not running")
            )

    # The repeating cadence is driven by a QTimer in the main thread which calls
    # poll_now via a queued connection, keeping all socket work on this thread.


# --------------------------------------------------------------------------- #
# Log tailer
# --------------------------------------------------------------------------- #
class LogTailer(QObject):
    lines_ready = Signal(list)   # list[str]
    error = Signal(str)

    def __init__(self, config: Config, max_lines: int = 100) -> None:
        super().__init__()
        self._config = config
        self._max_lines = max_lines

    @Slot()
    def read_tail(self) -> None:
        path = self._config.log_file
        if path is None or not path.is_file():
            self.lines_ready.emit([])
            return
        try:
            lines = self._tail(path, self._max_lines)
        except OSError as exc:
            self.error.emit(f"cannot read log: {exc}")
            return
        self.lines_ready.emit(lines)

    @staticmethod
    def _tail(path, max_lines: int) -> list[str]:
        """Memory-bounded tail: read up to ~256 KB from the end of the file."""
        chunk = 256 * 1024
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            start = max(0, size - chunk)
            fh.seek(start)
            data = fh.read()
        text = data.decode("utf-8", errors="replace")
        lines = text.splitlines()
        return lines[-max_lines:]


# --------------------------------------------------------------------------- #
# OAuth "Add account" connect + poll worker
# --------------------------------------------------------------------------- #
class OAuthConnectWorker(QObject):
    """Drive the 3-step ZCode OAuth flow off the UI thread.

    1. POST /admin/accounts/connect  -> {flow_id, authorize_url, poll_interval, expires_at}
    2. emit ``authorize_ready`` so the controller can open the browser
    3. poll GET /admin/accounts/connect/{flow_id}/status every ``poll_interval``
       seconds until a terminal status, ``expires_at`` is passed, or cancelled.

    All results are delivered via signals (thread-safe). The worker performs no
    UI work itself. Raw tokens are never received from the backend.
    """

    started = Signal(str)            # authorize_url (browser should open)
    progress = Signal(str)           # human status text
    completed = Signal(str, str)     # account_id, display (email or name)
    failed = Signal(str)             # error message
    finished = Signal()              # always emitted last (for thread teardown)

    _TERMINAL_OK = {"completed"}
    _TERMINAL_BAD = {"failed", "expired", "error"}

    def __init__(self, api: "GatewayApiClient") -> None:
        super().__init__()
        self._api = api
        self._cancelled = False
        self._max_seconds = 600.0

    @Slot()
    def cancel(self) -> None:
        self._cancelled = True

    @Slot()
    def run(self) -> None:
        try:
            self._run()
        finally:
            self.finished.emit()

    def _run(self) -> None:
        self.progress.emit("Requesting login URL\u2026")
        start = self._api.connect_start()
        if not start.ok:
            # 429 = too many concurrent OAuth flows (backend cap). Give the user
            # a clear, actionable message instead of a raw HTTP error.
            if start.status_code == 429:
                self.failed.emit(
                    "Слишком много незавершённых входов. Завершите или "
                    "закройте текущие, затем попробуйте снова."
                )
            else:
                self.failed.emit(f"Could not start login: {start.error}")
            return

        data = start.data if isinstance(start.data, dict) else {}
        flow_id = data.get("flow_id")
        authorize_url = data.get("authorize_url")
        if not flow_id or not authorize_url:
            self.failed.emit("Gateway returned an incomplete login response.")
            return

        try:
            interval = float(data.get("poll_interval_sec") or 0)
        except (TypeError, ValueError):
            interval = 0.0
        if interval < 0.5:
            interval = 2.0

        try:
            expires_at = float(data.get("expires_at") or 0) or None
        except (TypeError, ValueError):
            expires_at = None

        self.started.emit(str(authorize_url))
        self.progress.emit("Waiting for browser login\u2026")

        deadline = time.time() + self._max_seconds
        if expires_at is not None:
            deadline = min(deadline, expires_at)

        while not self._cancelled:
            if time.time() >= deadline:
                self.failed.emit("Login timed out before completion.")
                return

            slept = 0.0
            while slept < interval and not self._cancelled and time.time() < deadline:
                step = min(0.25, interval - slept)
                time.sleep(step)
                slept += step
            if self._cancelled:
                break

            status_res = self._api.connect_status(str(flow_id))
            if not status_res.ok:
                self.progress.emit(f"Waiting for login\u2026 ({status_res.error})")
                continue

            payload = status_res.data if isinstance(status_res.data, dict) else {}
            status = str(payload.get("status", "pending")).lower()

            if status in self._TERMINAL_OK:
                account_id = str(payload.get("account_id") or "")
                display = str(payload.get("email") or payload.get("name") or account_id)
                self.completed.emit(account_id, display)
                return
            if status in self._TERMINAL_BAD:
                err = payload.get("error") or connect_status_label(status)
                self.failed.emit(str(err))
                return
            self.progress.emit(connect_status_label(status))

        if self._cancelled:
            self.failed.emit("Login cancelled.")


# --------------------------------------------------------------------------- #
# Convenience builders for gateway process actions (run via Task)
# --------------------------------------------------------------------------- #
def make_start_task(gateway: GatewayProcess) -> Task:
    return Task(lambda: ("start", gateway.start()))


def make_stop_task(gateway: GatewayProcess) -> Task:
    return Task(lambda: ("stop", gateway.stop()))


def make_restart_task(gateway: GatewayProcess) -> Task:
    return Task(lambda: ("restart", gateway.restart()))


def make_refresh_task(api: GatewayApiClient) -> Task:
    return Task(lambda: ("refresh", api.refresh_quotas()))


__all__ = [
    "Task",
    "Poller",
    "LogTailer",
    "OAuthConnectWorker",
    "ProcessActionResult",
    "make_start_task",
    "make_stop_task",
    "make_restart_task",
    "make_refresh_task",
]
