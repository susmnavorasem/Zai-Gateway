"""System tray integration using Qt's native QSystemTrayIcon.

Single event loop with the main window (no pystray/tkinter thread juggling).
The tray persists while the window is hidden, so the app keeps running in the
background.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QAction, QIcon
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

from .models import GatewayState, GatewayStatus


class TrayController(QObject):
    show_hide_requested = Signal()
    start_requested = Signal()
    stop_requested = Signal()
    restart_requested = Signal()
    refresh_requested = Signal()
    open_dashboard_requested = Signal()
    open_config_requested = Signal()
    exit_requested = Signal()

    def __init__(self, app_name: str, assets_dir: Path) -> None:
        super().__init__()
        self._app_name = app_name
        self._assets = assets_dir
        self._icons = {
            GatewayState.RUNNING: self._load("icon_running.ico"),
            GatewayState.STOPPED: self._load("icon_stopped.ico"),
            GatewayState.STARTING: self._load("icon_starting.ico"),
        }
        self._default_icon = self._load("icon.ico")

        self._tray = QSystemTrayIcon()
        self._tray.setIcon(self._icons.get(GatewayState.STOPPED, self._default_icon))
        self._tray.setToolTip(f"{app_name} — initializing")
        self._build_menu()
        self._tray.activated.connect(self._on_activated)

    # ------------------------------------------------------------------ #
    def _load(self, name: str) -> QIcon:
        path = self._assets / name
        if path.is_file():
            return QIcon(str(path))
        return QIcon()

    def _build_menu(self) -> None:
        menu = QMenu()

        self._act_toggle = QAction("Show / Hide Window", self)
        self._act_toggle.triggered.connect(self.show_hide_requested.emit)
        menu.addAction(self._act_toggle)
        menu.addSeparator()

        self._act_start = QAction("Start", self)
        self._act_start.triggered.connect(self.start_requested.emit)
        self._act_stop = QAction("Stop", self)
        self._act_stop.triggered.connect(self.stop_requested.emit)
        self._act_restart = QAction("Restart", self)
        self._act_restart.triggered.connect(self.restart_requested.emit)
        menu.addAction(self._act_start)
        menu.addAction(self._act_stop)
        menu.addAction(self._act_restart)
        menu.addSeparator()

        self._act_refresh = QAction("Refresh Quotas", self)
        self._act_refresh.triggered.connect(self.refresh_requested.emit)
        self._act_dashboard = QAction("Open Dashboard", self)
        self._act_dashboard.triggered.connect(self.open_dashboard_requested.emit)
        self._act_config = QAction("Open Config Folder", self)
        self._act_config.triggered.connect(self.open_config_requested.emit)
        menu.addAction(self._act_refresh)
        menu.addAction(self._act_dashboard)
        menu.addAction(self._act_config)
        menu.addSeparator()

        self._act_exit = QAction("Exit", self)
        self._act_exit.triggered.connect(self.exit_requested.emit)
        menu.addAction(self._act_exit)

        self._tray.setContextMenu(menu)

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.show_hide_requested.emit()

    # ------------------------------------------------------------------ #
    def show(self) -> None:
        self._tray.show()

    def hide(self) -> None:
        self._tray.hide()

    @property
    def icon(self) -> QIcon:
        return self._default_icon

    def update(self, status: GatewayStatus, accounts_count: int, current_name: str | None) -> None:
        icon = self._icons.get(status.state, self._default_icon)
        self._tray.setIcon(icon)

        if status.state == GatewayState.RUNNING:
            state_word = f"Running on port {status.port}"
        elif status.state == GatewayState.STARTING:
            state_word = f"Starting on port {status.port}"
        else:
            state_word = "Stopped"

        parts = [f"{self._app_name} — {state_word}"]
        if accounts_count:
            parts.append(f"{accounts_count} account{'s' if accounts_count != 1 else ''}")
        if current_name:
            parts.append(f"Current: {current_name}")
        self._tray.setToolTip(" | ".join(parts))

        running = status.state in (GatewayState.RUNNING, GatewayState.STARTING)
        self._act_start.setEnabled(not running)
        self._act_stop.setEnabled(running)
        self._act_refresh.setEnabled(status.healthy)
        self._act_dashboard.setEnabled(status.healthy)

    def notify(self, title: str, message: str, *, warning: bool = False) -> None:
        if self._tray.supportsMessages():
            level = (
                QSystemTrayIcon.MessageIcon.Warning
                if warning
                else QSystemTrayIcon.MessageIcon.Information
            )
            self._tray.showMessage(title, message, level, 4000)
