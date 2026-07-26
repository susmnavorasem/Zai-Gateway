"""Main window UI for the ZAI Gateway Manager.

Pure presentation + signal wiring. All blocking work is delegated to the
controller (app.py) through worker threads; this module never performs network
or process I/O directly.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QIcon
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .models import (
    Account,
    AccountsSnapshot,
    GatewayState,
    GatewayStatus,
    ModelBalance,
    QUOTA_STATE_EXHAUSTED,
    account_quota_state,
    humanize_cooldown,
    humanize_resets_in,
    humanize_updated_ago,
    load_color,
)

_STATE_TEXT = {
    GatewayState.RUNNING: ("Running", "#22c55e"),
    GatewayState.STOPPED: ("Stopped", "#ef4444"),
    GatewayState.STARTING: ("Starting", "#eab308"),
    GatewayState.STOPPING: ("Stopping", "#eab308"),
    GatewayState.ERROR: ("Error", "#ef4444"),
}

# Per-model quota columns (GLM-5.2, GLM-5-Turbo) render as colored progress bars.
# The permanently-null backend windows (session/weekly/time_limit) were removed
# and replaced with populated data: daily reset, circuit health, request stats,
# and "updated N ago".
COLUMNS = [
    "",            # 0  current/next-in-line badge
    "Account",     # 1  name (+ email tooltip)
    "ID",          # 2  account id
    "API Key",     # 3  masked
    "Pri",         # 4  priority
    "Status",      # 5  health badge
    "GLM-5.2",     # 6  per-model quota bar
    "GLM-5-Turbo", # 7  per-model quota bar
    "Resets",      # 8  daily reset countdown (expires_at_ms)
    "Circuit",     # 9  circuit_state / failures / cooldown
    "Requests",    # 10 total / ok / failed
    "Updated",     # 11 quota_checked_at -> "N ago"
]
COL_BADGE = 0
COL_NAME = 1
COL_ID = 2
COL_KEY = 3
COL_PRI = 4
COL_STATUS = 5
COL_GLM_52 = 6
COL_GLM_TURBO = 7
COL_RESETS = 8
COL_CIRCUIT = 9
COL_REQUESTS = 10
COL_UPDATED = 11


class StatCard(QFrame):
    def __init__(self, title: str) -> None:
        super().__init__()
        self.setObjectName("statCard")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(2)
        self._title = QLabel(title)
        self._title.setObjectName("statTitle")
        self._value = QLabel("—")
        self._value.setObjectName("statValue")
        f = QFont()
        f.setPointSize(13)
        f.setBold(True)
        self._value.setFont(f)
        lay.addWidget(self._title)
        lay.addWidget(self._value)

    def set_value(self, text: str, color: str | None = None) -> None:
        self._value.setText(text)
        if color:
            self._value.setStyleSheet(f"color: {color};")
        else:
            self._value.setStyleSheet("")


class AddAccountDialog(QDialog):
    """Non-blocking ZCode "add account" dialog.

    Pure view: it owns no threads and performs no I/O. The controller drives the
    OAuth worker (off the UI thread) and pushes updates here via the public
    ``set_*`` slots; the dialog only relays a cancel request (Close) back to the
    controller through the ``cancelled`` signal. The authorize URL is shown with
    a "Copy link" fallback in case the system browser does not open.
    """

    cancelled = Signal()
    retry_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Добавить аккаунт ZCode")
        self.setModal(False)
        self.setMinimumWidth(460)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 14)
        lay.setSpacing(10)

        intro = QLabel(
            "Войдите в аккаунт ZCode в открывшемся браузере. Если окно не "
            "открылось — скопируйте ссылку ниже и откройте её вручную."
        )
        intro.setWordWrap(True)
        lay.addWidget(intro)

        url_row = QHBoxLayout()
        self._url_field = QLineEdit()
        self._url_field.setReadOnly(True)
        self._url_field.setPlaceholderText("Получение ссылки для входа…")
        self.btn_copy = QPushButton("Копировать ссылку")
        self.btn_copy.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_copy.setEnabled(False)
        self.btn_copy.clicked.connect(self._copy_url)
        url_row.addWidget(self._url_field, 1)
        url_row.addWidget(self.btn_copy)
        lay.addLayout(url_row)

        self._status_label = QLabel("Запуск входа…")
        self._status_label.setObjectName("muted")
        self._status_label.setWordWrap(True)
        lay.addWidget(self._status_label)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.btn_retry = QPushButton("Повторить")
        self.btn_retry.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_retry.setVisible(False)
        self.btn_retry.clicked.connect(self._on_retry)
        self.btn_close = QPushButton("Закрыть")
        self.btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_close.clicked.connect(self.close)
        btn_row.addWidget(self.btn_retry)
        btn_row.addWidget(self.btn_close)
        lay.addLayout(btn_row)

        self._url = ""
        self._finished = False
        self.setStyleSheet(STYLE_SHEET)

    # -- controller-driven slots ------------------------------------------ #
    def set_url(self, url: str) -> None:
        self._url = url or ""
        self._url_field.setText(self._url)
        self.btn_copy.setEnabled(bool(self._url))

    def set_status(self, text: str) -> None:
        self._status_label.setText(text)

    def mark_success(self, text: str) -> None:
        self._finished = True
        self._status_label.setText(text)
        self._status_label.setStyleSheet("color: #22c55e;")
        self.btn_retry.setVisible(False)
        self.btn_close.setText("Готово")

    def mark_failure(self, text: str, *, allow_retry: bool = True) -> None:
        self._finished = True
        self._status_label.setText(text)
        self._status_label.setStyleSheet("color: #ef4444;")
        self.btn_retry.setVisible(allow_retry)

    # -- internal --------------------------------------------------------- #
    def _copy_url(self) -> None:
        if self._url:
            QGuiApplication.clipboard().setText(self._url)
            self._status_label.setText("Ссылка скопирована в буфер обмена.")

    def _on_retry(self) -> None:
        self._finished = False
        self.btn_retry.setVisible(False)
        self._status_label.setStyleSheet("")
        self._status_label.setText("Перезапуск входа…")
        self.set_url("")
        self.btn_close.setText("Закрыть")
        self.retry_requested.emit()

    def closeEvent(self, event):  # noqa: N802
        # Always let the controller cancel an in-flight poll so no thread leaks.
        self.cancelled.emit()
        super().closeEvent(event)


class MainWindow(QMainWindow):
    # user-intent signals consumed by the controller
    start_requested = Signal()
    stop_requested = Signal()
    restart_requested = Signal()
    refresh_requested = Signal()
    open_dashboard_requested = Signal()
    open_config_requested = Signal()
    open_logs_requested = Signal()
    add_account_requested = Signal()      # OAuth browser "add account"
    import_account_requested = Signal()   # import local ZCode credentials

    def __init__(self, app_name: str, icon: QIcon, assets_dir: Path) -> None:
        super().__init__()
        self._assets = assets_dir
        # id|name of the account the rotation will advance to next (or None).
        self._next_key: str | None = None
        self.setWindowTitle(app_name)
        self.setWindowIcon(icon)
        self.resize(960, 720)
        self.setMinimumSize(760, 560)
        self._build_ui()
        self._apply_style()

    # ------------------------------------------------------------------ #
    # construction
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 14, 16, 12)
        root.setSpacing(12)

        root.addWidget(self._build_header())
        root.addWidget(self._build_controls())

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self._build_accounts_panel())
        splitter.addWidget(self._build_logs_panel())
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        root.addWidget(splitter, 1)

        self._statusbar = self.statusBar()
        self._statusbar.showMessage("Initializing…")

    def _build_header(self) -> QWidget:
        wrap = QFrame()
        wrap.setObjectName("headerBar")
        grid = QGridLayout(wrap)
        grid.setContentsMargins(16, 12, 16, 12)
        grid.setHorizontalSpacing(12)

        title = QLabel("ZAI Gateway")
        tf = QFont()
        tf.setPointSize(16)
        tf.setBold(True)
        title.setFont(tf)
        # Electric-blue accent echoing the icon Z glow (flat, no effects).
        title.setStyleSheet("color: #4ab2ff;")

        self._mode_label = QLabel("—")
        self._mode_label.setObjectName("modeBadge")
        self._mode_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._card_status = StatCard("STATUS")
        self._card_pid = StatCard("PID")
        self._card_uptime = StatCard("UPTIME")
        self._card_port = StatCard("PORT")
        self._card_current = StatCard("CURRENT ACCOUNT")

        top = QHBoxLayout()
        top.addWidget(title)
        top.addSpacing(10)
        top.addWidget(self._mode_label)
        top.addStretch(1)

        grid.addLayout(top, 0, 0, 1, 5)
        grid.addWidget(self._card_status, 1, 0)
        grid.addWidget(self._card_pid, 1, 1)
        grid.addWidget(self._card_uptime, 1, 2)
        grid.addWidget(self._card_port, 1, 3)
        grid.addWidget(self._card_current, 1, 4)
        return wrap

    def _build_controls(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("controlBar")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(8)

        self.btn_start = QPushButton("Start Gateway")
        self.btn_start.setObjectName("primaryBtn")
        self.btn_stop = QPushButton("Stop Gateway")
        self.btn_stop.setObjectName("dangerBtn")
        self.btn_restart = QPushButton("Restart")
        self.btn_refresh = QPushButton("Refresh Quotas")
        self.btn_dashboard = QPushButton("Open Dashboard")
        self.btn_config = QPushButton("Open Config")
        self.btn_logs = QPushButton("Open Logs")

        self.btn_start.clicked.connect(self.start_requested.emit)
        self.btn_stop.clicked.connect(self.stop_requested.emit)
        self.btn_restart.clicked.connect(self.restart_requested.emit)
        self.btn_refresh.clicked.connect(self.refresh_requested.emit)
        self.btn_dashboard.clicked.connect(self.open_dashboard_requested.emit)
        self.btn_config.clicked.connect(self.open_config_requested.emit)
        self.btn_logs.clicked.connect(self.open_logs_requested.emit)

        for b in (
            self.btn_start, self.btn_stop, self.btn_restart, self.btn_refresh,
            self.btn_dashboard, self.btn_config, self.btn_logs,
        ):
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            lay.addWidget(b)
        lay.addStretch(1)
        return bar

    def _build_accounts_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("panel")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(8)

        head = QHBoxLayout()
        lbl = QLabel("Accounts")
        hf = QFont()
        hf.setPointSize(12)
        hf.setBold(True)
        lbl.setFont(hf)
        self._accounts_count = QLabel("")
        self._accounts_count.setObjectName("muted")
        head.addWidget(lbl)
        head.addSpacing(8)
        head.addWidget(self._accounts_count)
        head.addStretch(1)

        self.btn_add_account = QPushButton("Добавить аккаунт")
        self.btn_add_account.setObjectName("primaryBtn")
        # Вход через браузер (OAuth) временно отключён: Z.AI убрал upstream-эндпойнт
        # инициализации, поэтому кнопка намеренно неактивна (это не баг). Включить
        # обратно, когда OAuth снова заработает.
        self.btn_add_account.setEnabled(False)
        self.btn_add_account.setToolTip(
            "Вход через браузер временно недоступен: Z.AI изменил способ авторизации. "
            "Используйте «Импорт локального ZCode» — войдите в приложении ZCode и нажмите импорт."
        )
        self.btn_import_account = QPushButton("Импорт локального ZCode")
        self.btn_import_account.setToolTip(
            "Импортировать аккаунт, в который вы уже вошли в десктопном приложении ZCode."
        )
        self.btn_add_account.clicked.connect(self.add_account_requested.emit)
        self.btn_import_account.clicked.connect(self.import_account_requested.emit)
        for b in (self.btn_add_account, self.btn_import_account):
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            head.addWidget(b)
        lay.addLayout(head)

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for c in range(2, len(COLUMNS)):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        # The per-model quota columns host progress-bar widgets; give them a
        # fixed, readable width instead of shrinking to contents.
        for c in (COL_GLM_52, COL_GLM_TURBO):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeMode.Fixed)
            self.table.setColumnWidth(c, 132)
        self.table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        lay.addWidget(self.table, 1)
        return panel

    def _build_logs_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("panel")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(12, 10, 12, 12)
        lay.setSpacing(6)

        head = QHBoxLayout()
        lbl = QLabel("Logs")
        hf = QFont()
        hf.setPointSize(12)
        hf.setBold(True)
        lbl.setFont(hf)
        self._log_path_label = QLabel("")
        self._log_path_label.setObjectName("muted")
        head.addWidget(lbl)
        head.addStretch(1)
        head.addWidget(self._log_path_label)
        lay.addLayout(head)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(500)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        mono.setPointSize(9)
        self.log_view.setFont(mono)
        lay.addWidget(self.log_view, 1)
        return panel

    # ------------------------------------------------------------------ #
    # update slots (called by controller on UI thread)
    # ------------------------------------------------------------------ #
    def update_status(self, status: GatewayStatus) -> None:
        text, color = _STATE_TEXT.get(status.state, ("Unknown", "#8b909c"))
        self._card_status.set_value(text, color)
        self._card_pid.set_value(str(status.pid) if status.pid else "—")
        self._card_uptime.set_value(status.uptime_display)
        self._card_port.set_value(str(status.port))

        running = status.state in (GatewayState.RUNNING, GatewayState.STARTING)
        self.btn_start.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        self.btn_restart.setEnabled(True)
        self.btn_refresh.setEnabled(status.healthy)
        self.btn_dashboard.setEnabled(status.healthy)
        # Account acquisition needs a running, authenticated gateway.
        # NB: btn_add_account (OAuth browser flow) is intentionally kept disabled —
        # the upstream OAuth init endpoint was removed by Z.AI. Do NOT re-enable it
        # here; use "Импорт локального ZCode" instead.
        self.btn_import_account.setEnabled(status.healthy)

    def update_accounts(self, snapshot: AccountsSnapshot | None, error: str | None = None) -> None:
        if snapshot is None:
            self._accounts_count.setText(f"({error})" if error else "(unavailable)")
            self.table.setRowCount(0)
            self._card_current.set_value("—")
            self._mode_label.setText("—")
            return

        mode = "MULTI-ACCOUNT" if snapshot.multi_account else "SINGLE-ACCOUNT"
        self._mode_label.setText(mode)
        self._accounts_count.setText(f"{len(snapshot.accounts)} configured")

        current = snapshot.current
        self._card_current.set_value(current.name if current else (snapshot.current_name or "—"))

        # Mark the rotation's next pick (lowest-priority enabled, non-exhausted
        # account after the current one). Stored as id|name so _fill_row can flag
        # the matching row even when ids and names differ.
        nxt = snapshot.next_in_line
        self._next_key = (nxt.account_id or nxt.name) if nxt else None

        self.table.setRowCount(len(snapshot.accounts))
        for row, acc in enumerate(snapshot.accounts):
            self._fill_row(row, acc)

    def _fill_row(self, row: int, acc: Account) -> None:
        status = acc.status
        is_next = self._next_key is not None and self._next_key in (acc.account_id, acc.name)
        if acc.is_current:
            badge = "★"
        elif is_next:
            badge = "→"
        else:
            badge = ""

        # Circuit summary: show cooldown countdown when open, else state/failures.
        cooldown = humanize_cooldown(acc.cooldown_remaining_seconds)
        if acc.circuit_state == "open" and cooldown:
            circuit_text = f"open · {cooldown}"
        elif account_quota_state(acc) == QUOTA_STATE_EXHAUSTED:
            circuit_text = "exhausted"
        elif acc.circuit_state in ("", "closed"):
            circuit_text = "ok" if not acc.failures else f"closed ({acc.failures})"
        else:
            circuit_text = acc.circuit_state + (f" ({acc.failures})" if acc.failures else "")

        requests_text = (
            f"{acc.total_requests:,} · {acc.successful_requests:,}/{acc.failed_requests:,}"
            if acc.total_requests
            else "—"
        )

        # Daily-reset countdown from the populated per-model balance (prefer the
        # soonest reset across the two surfaced models).
        resets_text = self._resets_text(acc)

        # An exhausted account has a VALID balance but an EMPTY models[] list, so
        # there are no per-model bars and no expires_at_ms. Render a clear
        # "EXHAUSTED" indicator instead of empty/0% bars, and a generic daily-reset
        # hint (never fabricate a specific time we don't have).
        is_exhausted = account_quota_state(acc) == QUOTA_STATE_EXHAUSTED
        if is_exhausted and resets_text == "—":
            resets_text = "resets daily"

        # Plain-text cells keyed by column index; the two quota bars are widgets.
        text_cells = {
            COL_BADGE: badge,
            COL_NAME: acc.name,
            COL_ID: acc.account_id or "—",
            COL_KEY: acc.masked_key,
            COL_PRI: str(acc.priority),
            COL_STATUS: f"{status.emoji} {status.value}",
            COL_RESETS: resets_text,
            COL_CIRCUIT: circuit_text,
            COL_REQUESTS: requests_text,
            COL_UPDATED: humanize_updated_ago(acc.quota_checked_at),
        }
        right_aligned = {COL_PRI, COL_RESETS, COL_REQUESTS, COL_UPDATED}
        for col, value in text_cells.items():
            item = QTableWidgetItem(value)
            if col == COL_BADGE:
                item.setForeground(
                    Qt.GlobalColor.yellow if acc.is_current else QColor("#4ab2ff")
                )
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if is_next and not acc.is_current:
                    item.setToolTip("Next in line for rotation")
            if col == COL_STATUS:
                item.setForeground(QColor(status.color))
            if col == COL_CIRCUIT and (
                acc.circuit_state == "open"
                or account_quota_state(acc) == QUOTA_STATE_EXHAUSTED
            ):
                item.setForeground(QColor("#ef4444"))
            if col == COL_NAME and acc.email:
                item.setToolTip(acc.email)
            if col == COL_ID and acc.source:
                item.setToolTip(f"source: {acc.source}")
            if col in right_aligned:
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if acc.is_current:
                f = item.font()
                f.setBold(True)
                item.setFont(f)
            self.table.setItem(row, col, item)

        # Per-model quota progress bars (GLM-5.2, GLM-5-Turbo). The bar color is
        # banded by load (normal < 70%, warn >= 70%, danger >= 90%).
        self.table.setCellWidget(
            row,
            COL_GLM_52,
            self._make_quota_bar(acc.quota.model_for("GLM-5.2"), exhausted=is_exhausted),
        )
        self.table.setCellWidget(
            row,
            COL_GLM_TURBO,
            self._make_quota_bar(
                acc.quota.model_for("GLM-5-Turbo", "GLM-5 Turbo"), exhausted=is_exhausted
            ),
        )

    @staticmethod
    def _resets_text(acc: Account) -> str:
        """Soonest daily-reset countdown across the surfaced model balances."""
        candidates = [
            acc.quota.model_for("GLM-5.2"),
            acc.quota.model_for("GLM-5-Turbo", "GLM-5 Turbo"),
        ]
        deadlines = [
            mb.expires_at_ms for mb in candidates if mb is not None and mb.expires_at_ms
        ]
        if not deadlines:
            return "—"
        return humanize_resets_in(min(deadlines))

    def _make_quota_bar(
        self, mb: "ModelBalance | None", *, exhausted: bool = False
    ) -> QWidget:
        """Build a colored progress bar widget for a single model balance.

        ``mb`` is None when the account has no balance for that model. When
        ``exhausted`` is set the daily allotment is used up (the account has an
        empty models[] list), so the bar renders full/red with an "EXHAUSTED"
        label instead of a muted empty bar. Otherwise the chunk color follows the
        load band and the label shows ``used/total · pct%``.
        """
        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(6, 3, 6, 3)
        lay.setSpacing(0)
        bar = QProgressBar()
        bar.setRange(0, 100)
        bar.setTextVisible(True)
        if exhausted:
            bar.setValue(100)
            bar.setFormat("EXHAUSTED")
            bar.setToolTip("Daily Coding-Plan quota exhausted — resets daily")
            chunk = "#ef4444"
        elif mb is None:
            bar.setValue(0)
            bar.setFormat("—")
            chunk = "#333742"
        else:
            pct = int(round(mb.usage_pct))
            bar.setValue(min(100, max(0, pct)))
            bar.setFormat(f"{mb.used:,}/{mb.total:,} · {mb.usage_pct:g}%")
            bar.setToolTip(
                f"{mb.model}: used {mb.used:,} / {mb.total:,} "
                f"(remaining {mb.remaining:,}, {mb.usage_pct:g}%)"
            )
            chunk = load_color(mb.usage_pct)
        bar.setStyleSheet(
            "QProgressBar {"
            " background-color: #0e1014; border: 1px solid #333742;"
            " border-radius: 4px; color: #e2e8f0; font-size: 9px;"
            " text-align: center; min-height: 16px; }"
            "QProgressBar::chunk { background-color: " + chunk + "; border-radius: 3px; }"
        )
        lay.addWidget(bar)
        return container

    def set_logs(self, lines: list[str], log_path: str = "") -> None:
        self.log_view.setPlainText("\n".join(lines) if lines else "(no log output)")
        self.log_view.verticalScrollBar().setValue(
            self.log_view.verticalScrollBar().maximum()
        )
        if log_path:
            self._log_path_label.setText(log_path)

    def flash_message(self, text: str, timeout: int = 6000) -> None:
        self._statusbar.showMessage(text, timeout)

    # close -> hide to tray instead of quitting (wired by controller)
    closed_to_tray = Signal()

    def closeEvent(self, event):  # noqa: N802
        event.ignore()
        self.hide()
        self.closed_to_tray.emit()

    # ------------------------------------------------------------------ #
    def _apply_style(self) -> None:
        self.setStyleSheet(STYLE_SHEET)


STYLE_SHEET = """
QMainWindow, QWidget { background-color: #14161b; color: #e2e8f0; }
#headerBar, #controlBar, #panel { background-color: #232730; border-radius: 10px; }
#statCard { background-color: #1a1d24; border: 1px solid #333742; border-radius: 8px; }
#statTitle { color: #8b909c; font-size: 9px; letter-spacing: 1px; }
#statValue { color: #f8fafc; }
#muted { color: #8b909c; }
#modeBadge {
    background-color: #2a2d36; color: #cbd5e1; padding: 3px 10px;
    border-radius: 10px; font-size: 10px; font-weight: bold;
}
QPushButton {
    background-color: #2a2d36; color: #e2e8f0; border: none;
    padding: 8px 14px; border-radius: 6px; font-weight: 600;
}
QPushButton:hover { background-color: #333742; }
QPushButton:disabled { background-color: #1a1d24; color: #5a5f6b; }
#primaryBtn { background-color: #16a34a; }
#primaryBtn:hover { background-color: #22c55e; }
#dangerBtn { background-color: #b91c1c; }
#dangerBtn:hover { background-color: #ef4444; }
QTableWidget {
    background-color: #14161b; gridline-color: #232730;
    border: 1px solid #333742; border-radius: 6px;
}
QTableWidget::item { padding: 4px 6px; }
QTableWidget::item:selected { background-color: #1857c4; }
QHeaderView::section {
    background-color: #1a1d24; color: #8b909c; padding: 6px;
    border: none; border-bottom: 1px solid #333742; font-weight: bold;
}
QPlainTextEdit {
    background-color: #0e1014; color: #c3c8d2;
    border: 1px solid #333742; border-radius: 6px;
}
QStatusBar { background-color: #232730; color: #8b909c; }
QSplitter::handle { background-color: #14161b; height: 6px; }
"""
