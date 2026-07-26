"""Application controller: wires window + tray + workers + gateway/API.

This is the single owner of application state. It runs the Qt event loop, owns
the worker thread for polling, and routes every user intent (from window or
tray) to the right background task. All cross-thread results return via signals
and are applied on the GUI thread.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import webbrowser
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, QThreadPool, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtWidgets import (
    QApplication,
    QInputDialog,
    QLineEdit,
    QMessageBox,
)

from .api import ApiResult, GatewayApiClient
from .gateway import GatewayProcess, ProcessActionResult
from .models import AccountsSnapshot, Config, GatewayStatus
from .tray import TrayController
from .window import AddAccountDialog, MainWindow
from .workers import (
    LogTailer,
    OAuthConnectWorker,
    Poller,
    Task,
    make_refresh_task,
    make_restart_task,
    make_start_task,
    make_stop_task,
)

APP_NAME = "ZAI Gateway Manager"


class AppController(QObject):
    # bridge signals to drive the poller thread via queued connections
    _request_poll = Signal()
    _request_log_read = Signal()

    def __init__(self, config: Config) -> None:
        super().__init__()
        self._config = config
        self._assets = config.gui_dir / "assets"

        self._gateway = GatewayProcess(config)
        self._api = GatewayApiClient(config)
        self._pool = QThreadPool.globalInstance()

        self._last_snapshot: AccountsSnapshot | None = None
        self._busy = False
        # Strong refs to in-flight one-shot tasks. A QRunnable is auto-deleted by
        # the pool once run() returns; without this set the Task (and its
        # _TaskSignals QObject) can be garbage-collected before the queued
        # finished/failed slot is delivered on the GUI thread, so the slot never
        # runs and _busy is never reset -> every later action is rejected with
        # "Another operation is in progress…". Holding the ref until the terminal
        # slot fires guarantees delivery and a clean guard reset.
        self._active_tasks: set[Task] = set()
        self._reauth_pending = False
        self._oauth_thread: QThread | None = None
        self._oauth_worker: OAuthConnectWorker | None = None
        self._add_dialog: AddAccountDialog | None = None
        # One-shot quota refresh after the first successful connection so the
        # grid is not blank on open (then the periodic GET poll keeps it fresh).
        self._connect_refresh_done = False

        self._window_icon = self._load_icon("icon.ico")
        self._window = MainWindow(APP_NAME, self._window_icon, self._assets)
        self._tray = TrayController(APP_NAME, self._assets)

        self._setup_poller_thread()
        self._setup_logtailer_thread()
        self._wire_window()
        self._wire_tray()

        # periodic cadence
        self._timer = QTimer(self)
        self._timer.setInterval(config.poll_interval_ms)
        self._timer.timeout.connect(self._request_poll.emit)
        self._timer.timeout.connect(self._request_log_read.emit)

    # ------------------------------------------------------------------ #
    def _load_icon(self, name: str) -> QIcon:
        p = self._assets / name
        return QIcon(str(p)) if p.is_file() else QIcon()

    # ------------------------------------------------------------------ #
    # worker threads
    # ------------------------------------------------------------------ #
    def _setup_poller_thread(self) -> None:
        self._poll_thread = QThread()
        self._poll_thread.setObjectName("poller")
        self._poller = Poller(self._config, self._gateway, self._api)
        self._poller.moveToThread(self._poll_thread)

        self._poller.status_ready.connect(self._on_status, Qt.ConnectionType.QueuedConnection)
        self._poller.accounts_ready.connect(self._on_accounts, Qt.ConnectionType.QueuedConnection)
        self._poller.tick_error.connect(self._on_tick_error, Qt.ConnectionType.QueuedConnection)

        self._request_poll.connect(self._poller.poll_now, Qt.ConnectionType.QueuedConnection)
        self._poll_thread.started.connect(self._poller.start_loop)
        self._poll_thread.start()

    def _setup_logtailer_thread(self) -> None:
        self._log_thread = QThread()
        self._log_thread.setObjectName("logtailer")
        self._log_tailer = LogTailer(self._config, max_lines=100)
        self._log_tailer.moveToThread(self._log_thread)
        self._log_tailer.lines_ready.connect(self._on_log_lines, Qt.ConnectionType.QueuedConnection)
        self._log_tailer.error.connect(
            lambda e: self._window.flash_message(f"log: {e}"),
            Qt.ConnectionType.QueuedConnection,
        )
        self._request_log_read.connect(
            self._log_tailer.read_tail, Qt.ConnectionType.QueuedConnection
        )
        self._log_thread.start()

    # ------------------------------------------------------------------ #
    # wiring
    # ------------------------------------------------------------------ #
    def _wire_window(self) -> None:
        w = self._window
        w.start_requested.connect(self.action_start)
        w.stop_requested.connect(self.action_stop)
        w.restart_requested.connect(self.action_restart)
        w.refresh_requested.connect(self.action_refresh)
        w.open_dashboard_requested.connect(self.action_dashboard)
        w.open_config_requested.connect(self.action_open_config)
        w.open_logs_requested.connect(self.action_open_logs)
        w.add_account_requested.connect(self.action_add_account)
        w.import_account_requested.connect(self.action_import_account)
        w.closed_to_tray.connect(self._on_window_closed_to_tray)

    def _wire_tray(self) -> None:
        t = self._tray
        t.show_hide_requested.connect(self.toggle_window)
        t.start_requested.connect(self.action_start)
        t.stop_requested.connect(self.action_stop)
        t.restart_requested.connect(self.action_restart)
        t.refresh_requested.connect(self.action_refresh)
        t.open_dashboard_requested.connect(self.action_dashboard)
        t.open_config_requested.connect(self.action_open_config_folder)
        t.exit_requested.connect(self.action_exit)

    # ------------------------------------------------------------------ #
    # lifecycle
    # ------------------------------------------------------------------ #
    def run(self, start_hidden: bool = False) -> None:
        self._tray.show()
        if not start_hidden:
            self._window.show()
        self._ensure_api_key()
        self._request_poll.emit()
        self._request_log_read.emit()
        self._timer.start()

    # ------------------------------------------------------------------ #
    # proxy API key (admin auth)
    # ------------------------------------------------------------------ #
    def _ensure_api_key(self) -> None:
        """Prompt for PROXY_API_KEY if missing, then persist + apply it.

        The admin API requires ``Authorization: Bearer <PROXY_API_KEY>``; without
        it /admin/accounts returns 401 and quotas never load.
        """
        if self._api.has_auth:
            return
        key, ok = QInputDialog.getText(
            self._window,
            f"{APP_NAME} - API key required",
            "Enter the gateway PROXY_API_KEY (Authorization: Bearer ...).\n"
            "This is the same value as PROXY_API_KEY in the gateway .env.",
            QLineEdit.EchoMode.Password,
        )
        if not ok:
            self._window.flash_message(
                "No API key set - admin calls will be unauthorized (401)."
            )
            return
        key = (key or "").strip()
        if not key:
            self._window.flash_message("Empty API key - admin calls will fail (401).")
            return
        self._config.proxy_api_key = key
        self._api.apply_auth()
        if self._persist_api_key(key):
            self._window.flash_message("API key saved to gui/gui_config.json.")
        else:
            self._window.flash_message("API key applied for this session.")

    def _persist_api_key(self, key: str) -> bool:
        """Write the key into gui/gui_config.json (best-effort)."""
        cfg_path = self._config.gui_dir / "gui_config.json"
        try:
            data: dict = {}
            if cfg_path.is_file():
                try:
                    data = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
                except (OSError, json.JSONDecodeError):
                    data = {}
            data["PROXY_API_KEY"] = key
            cfg_path.write_text(
                json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            return True
        except OSError:
            return False

    def toggle_window(self) -> None:
        if self._window.isVisible():
            self._window.hide()
        else:
            self._window.showNormal()
            self._window.raise_()
            self._window.activateWindow()

    def _on_window_closed_to_tray(self) -> None:
        self._tray.notify(
            APP_NAME,
            "Still running in the tray. Right-click the icon for options.",
        )

    # ------------------------------------------------------------------ #
    # status / accounts updates
    # ------------------------------------------------------------------ #
    def _on_status(self, status: GatewayStatus) -> None:
        self._window.update_status(status)
        count = len(self._last_snapshot.accounts) if self._last_snapshot else 0
        current = self._last_snapshot.current.name if (self._last_snapshot and self._last_snapshot.current) else None
        self._tray.update(status, count, current)

    def _on_accounts(self, result: ApiResult) -> None:
        if result.ok and isinstance(result.data, AccountsSnapshot):
            self._last_snapshot = result.data
            self._window.update_accounts(result.data)
            # First successful connect: force ONE quota refresh so per-model bars
            # are populated immediately, then rely on the periodic GET poll.
            if not self._connect_refresh_done:
                self._connect_refresh_done = True
                self._refresh_quotas_once_on_connect()
        else:
            # A 401 means the proxy API key is missing or wrong: offer to fix it.
            if result.status_code == 401 and not self._reauth_pending:
                self._reauth_pending = True
                self._config.proxy_api_key = ""  # force the prompt
                self._api.apply_auth()
                self._ensure_api_key()
                self._reauth_pending = False
                if self._api.has_auth:
                    self._request_poll.emit()
            self._window.update_accounts(None, error=result.error)

    def _on_tick_error(self, message: str) -> None:
        self._window.flash_message(message)

    def _on_log_lines(self, lines: list[str]) -> None:
        path = str(self._config.log_file) if self._config.log_file else ""
        self._window.set_logs(lines, path)

    # ------------------------------------------------------------------ #
    # actions
    # ------------------------------------------------------------------ #
    def _run_task(self, task: Task, on_done) -> None:
        if self._busy:
            self._window.flash_message("Another operation is in progress…")
            return
        self._busy = True
        # Keep a strong ref so the QRunnable + its signals object survive until
        # the terminal slot is delivered on the GUI thread (see _active_tasks).
        self._active_tasks.add(task)
        task.signals.finished.connect(lambda res: self._task_complete(task, res, on_done))
        task.signals.failed.connect(lambda msg: self._task_failed(task, msg))
        self._pool.start(task)

    def _release_task(self, task: Task) -> None:
        """Always-runs guard reset: clear busy + drop the strong task ref.

        Called from BOTH the finished and failed slots so the single-task guard
        can never stay stuck regardless of how the task terminated.
        """
        self._busy = False
        self._active_tasks.discard(task)

    def _task_complete(self, task: Task, result, on_done) -> None:
        self._release_task(task)
        try:
            on_done(result)
        finally:
            self._request_poll.emit()
            self._request_log_read.emit()

    def _task_failed(self, task: Task, message: str) -> None:
        self._release_task(task)
        self._window.flash_message(f"Operation failed: {message}")
        self._tray.notify(APP_NAME, message, warning=True)

    def action_start(self) -> None:
        self._window.flash_message("Starting gateway…")
        self._run_task(make_start_task(self._gateway), self._on_process_action)

    def action_stop(self) -> None:
        self._window.flash_message("Stopping gateway…")
        self._run_task(make_stop_task(self._gateway), self._on_process_action)

    def action_restart(self) -> None:
        self._window.flash_message("Restarting gateway…")
        self._run_task(make_restart_task(self._gateway), self._on_process_action)

    def _on_process_action(self, result) -> None:
        _, action_result = result if isinstance(result, tuple) else ("", result)
        if isinstance(action_result, ProcessActionResult):
            self._window.flash_message(action_result.message)
            self._tray.notify(APP_NAME, action_result.message, warning=not action_result.ok)

    def action_refresh(self) -> None:
        self._window.flash_message("Refreshing quotas…")
        self._run_task(make_refresh_task(self._api), self._on_refresh_done)

    def _on_refresh_done(self, result) -> None:
        _, api_result = result if isinstance(result, tuple) else ("", result)
        if isinstance(api_result, ApiResult):
            if api_result.ok:
                self._window.flash_message("Quota refresh requested.")
            else:
                self._window.flash_message(f"Refresh failed: {api_result.error}")

    def action_dashboard(self) -> None:
        webbrowser.open(self._config.dashboard_url)
        self._window.flash_message(f"Opened {self._config.dashboard_url}")

    def action_open_config(self) -> None:
        target = self._config.accounts_file
        if not target.exists():
            self._window.flash_message(f"Config not found: {target}")
            self._tray.notify(APP_NAME, f"accounts.json not found at {target}", warning=True)
            return
        self._open_in_editor(target)

    def action_open_config_folder(self) -> None:
        folder = self._config.accounts_file.parent
        self._open_path(folder)

    def action_open_logs(self) -> None:
        # refresh the in-app log view immediately, and also open the file
        self._request_log_read.emit()
        log = self._config.log_file
        if log and log.exists():
            self._open_in_editor(log)
        else:
            self._window.flash_message("No log file available yet.")

    def _open_in_editor(self, path: Path) -> None:
        editor = self._config.config_editor
        try:
            if editor:
                subprocess.Popen([editor, str(path)])
            else:
                self._open_path(path)
            self._window.flash_message(f"Opened {path}")
        except OSError as exc:
            self._window.flash_message(f"Cannot open {path}: {exc}")

    def _open_path(self, path: Path) -> None:
        try:
            if os.name == "nt":
                os.startfile(str(path))  # noqa: S606 - intended desktop behavior
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except OSError as exc:
            self._window.flash_message(f"Cannot open {path}: {exc}")

    # ------------------------------------------------------------------ #
    # account acquisition: import (local creds) + OAuth (browser login)
    # ------------------------------------------------------------------ #
    def action_import_account(self) -> None:
        """Import the locally logged-in ZCode account via the admin API.

        Runs the blocking HTTP call on the thread pool. 404 -> friendly "log
        into ZCode desktop first"; 422/500 -> show the backend error.
        """
        if not self._gateway.is_running():
            self._window.flash_message("Start the gateway before importing an account.")
            return
        self._window.flash_message("Importing current ZCode account\u2026")
        self._run_task(
            Task(lambda: ("import", self._api.import_account())),
            self._on_import_done,
        )

    def _on_import_done(self, result) -> None:
        _, api_result = result if isinstance(result, tuple) else ("", result)
        if not isinstance(api_result, ApiResult):
            return
        if api_result.ok:
            data = api_result.data if isinstance(api_result.data, dict) else {}
            acct = data.get("account") if isinstance(data.get("account"), dict) else {}
            who = acct.get("email") or acct.get("name") or data.get("id") or "account"
            msg = f"Imported ZCode account: {who}"
            self._window.flash_message(msg)
            self._tray.notify(APP_NAME, msg)
            self._request_poll.emit()  # refresh the grid
            return

        code = api_result.status_code
        if code == 404:
            text = (
                "No logged-in ZCode account found. Log into the ZCode desktop "
                "app first, then try Import again."
            )
        elif code == 422:
            text = f"ZCode credentials incomplete: {api_result.error}"
        else:
            text = f"Import failed: {api_result.error}"
        self._window.flash_message(text)
        self._tray.notify(APP_NAME, text, warning=True)
        QMessageBox.warning(self._window, "Import ZCode account", text)

    def _refresh_quotas_once_on_connect(self) -> None:
        """Fire a single POST /admin/accounts/refresh after the first connect.

        Guarded by ``_connect_refresh_done`` (set by the caller). Skipped while a
        process action is busy; the periodic GET poll still keeps the grid fresh.
        """
        if self._busy:
            return
        self._run_task(make_refresh_task(self._api), self._on_refresh_done)

    def action_add_account(self) -> None:
        """Open the non-blocking Add-account dialog and begin the OAuth flow.

        Only one flow runs at a time. The worker (on its own thread) emits the
        authorize URL (we open the browser AND show it in the dialog), human
        progress, and a terminal completed/failed. The dialog never blocks the
        UI thread; closing it cancels the worker so no thread leaks.
        """
        if not self._gateway.is_running():
            self._window.flash_message("Start the gateway before adding an account.")
            return
        if self._oauth_thread is not None:
            self._window.flash_message("An account login is already in progress\u2026")
            if self._add_dialog is not None:
                self._add_dialog.raise_()
                self._add_dialog.activateWindow()
            return

        # Build (or reuse) the modeless dialog.
        if self._add_dialog is None:
            self._add_dialog = AddAccountDialog(self._window)
            self._add_dialog.cancelled.connect(self._on_add_dialog_cancelled)
            self._add_dialog.retry_requested.connect(self._on_add_dialog_retry)
        self._add_dialog.set_url("")
        self._add_dialog.set_status("Запуск входа\u2026")
        self._add_dialog.show()
        self._add_dialog.raise_()
        self._add_dialog.activateWindow()

        self._start_oauth_worker()

    def _start_oauth_worker(self) -> None:
        self._oauth_thread = QThread()
        self._oauth_thread.setObjectName("oauth-connect")
        self._oauth_worker = OAuthConnectWorker(self._api)
        self._oauth_worker.moveToThread(self._oauth_thread)

        self._oauth_thread.started.connect(self._oauth_worker.run)
        self._oauth_worker.started.connect(
            self._on_oauth_started, Qt.ConnectionType.QueuedConnection
        )
        self._oauth_worker.progress.connect(
            self._on_oauth_progress, Qt.ConnectionType.QueuedConnection
        )
        self._oauth_worker.completed.connect(
            self._on_oauth_completed, Qt.ConnectionType.QueuedConnection
        )
        self._oauth_worker.failed.connect(
            self._on_oauth_failed, Qt.ConnectionType.QueuedConnection
        )
        self._oauth_worker.finished.connect(
            self._on_oauth_finished, Qt.ConnectionType.QueuedConnection
        )

        self._window.btn_add_account.setEnabled(False)
        self._window.flash_message("Starting ZCode login\u2026")
        self._oauth_thread.start()

    def _on_add_dialog_cancelled(self) -> None:
        """Dialog closed by the user: cancel any in-flight worker (no leak)."""
        if self._oauth_worker is not None:
            try:
                self._oauth_worker.cancel()
            except Exception:
                pass

    def _on_add_dialog_retry(self) -> None:
        """Retry after a failed/expired flow: start a fresh worker if idle."""
        if self._oauth_thread is not None:
            return  # a flow is already running
        if self._add_dialog is not None:
            self._add_dialog.show()
        self._start_oauth_worker()

    def _on_oauth_started(self, authorize_url: str) -> None:
        # Open the system browser AND surface the URL in the dialog as a fallback.
        opened = QDesktopServices.openUrl(QUrl(authorize_url))
        if not opened:
            webbrowser.open(authorize_url)
        if self._add_dialog is not None:
            self._add_dialog.set_url(authorize_url)
            self._add_dialog.set_status("Браузер открыт — ожидание входа\u2026")
        self._window.flash_message("Browser opened \u2014 waiting for login\u2026")
        self._tray.notify(APP_NAME, "Complete the ZCode login in your browser.")

    def _on_oauth_progress(self, text: str) -> None:
        if self._add_dialog is not None:
            self._add_dialog.set_status(text)
        self._window.flash_message(text)

    def _on_oauth_completed(self, account_id: str, display: str) -> None:
        who = display or account_id or "account"
        msg = f"Added ZCode account: {who}"
        if self._add_dialog is not None:
            self._add_dialog.mark_success(f"Аккаунт добавлен: {who}")
        self._window.flash_message(msg)
        self._tray.notify(APP_NAME, msg)
        self._request_poll.emit()  # refresh the grid

    def _on_oauth_failed(self, error: str) -> None:
        msg = f"Add account failed: {error}"
        if self._add_dialog is not None:
            self._add_dialog.mark_failure(error)
        self._window.flash_message(msg)
        self._tray.notify(APP_NAME, msg, warning=True)

    def _on_oauth_finished(self) -> None:
        self._teardown_oauth_thread()
        # btn_add_account stays disabled on purpose (OAuth browser flow is off —
        # upstream init endpoint removed by Z.AI). Do NOT re-enable it here.

    def _teardown_oauth_thread(self) -> None:
        thread, worker = self._oauth_thread, self._oauth_worker
        self._oauth_thread = None
        self._oauth_worker = None
        if thread is not None:
            try:
                thread.quit()
                thread.wait(3000)
            except Exception:
                pass
        if worker is not None:
            worker.deleteLater()

    # ------------------------------------------------------------------ #
    # exit
    # ------------------------------------------------------------------ #
    def action_exit(self) -> None:
        owned = (
            self._gateway._proc is not None
            and self._gateway._proc.poll() is None
        )
        if owned:
            reply = QMessageBox.question(
                self._window,
                "Exit ZAI Gateway Manager",
                "The gateway was started by this app. Stop it before exiting?",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes,
            )
            if reply == QMessageBox.StandardButton.Cancel:
                return
            if reply == QMessageBox.StandardButton.Yes:
                self._gateway.shutdown_owned()
        self._shutdown()

    def _shutdown(self) -> None:
        self._timer.stop()
        # stop any in-flight OAuth login cleanly before tearing threads down
        if self._oauth_worker is not None:
            try:
                self._oauth_worker.cancel()
            except Exception:
                pass
        self._teardown_oauth_thread()
        for thread, worker, stop in (
            (self._poll_thread, self._poller, getattr(self._poller, "stop_loop", None)),
            (self._log_thread, self._log_tailer, None),
        ):
            try:
                if stop:
                    stop()
                thread.quit()
                thread.wait(2000)
            except Exception:
                pass
        try:
            self._api.close()
        except Exception:
            pass
        self._tray.hide()
        QApplication.instance().quit()
