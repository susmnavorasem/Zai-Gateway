"""Data models and configuration for the ZAI Gateway Manager GUI.

The backend ``/admin/accounts`` response is the source of truth (see
``routes/admin.py`` and ``zai/account_manager.list_accounts``). Parsers remain
*defensive*: they accept the canonical backend keys first, then fall back to
several alternate spellings and tolerate missing fields rather than raising.
This keeps the GUI robust against minor backend schema drift.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _first(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    """Return the first present, non-None value among ``keys``."""
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _to_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def mask_key(api_key: str | None) -> str:
    """Mask an API key, keeping a short prefix for identification.

    Keeps the first two characters and replaces the remainder with asterisks
    (e.g. ``za****************``). The backend already masks keys before they
    reach the GUI, but we re-mask defensively in case a raw key is ever read
    from a local ``accounts.json``.
    """
    if not api_key:
        return "—"
    s = str(api_key)
    return s[:2] + "*" * max(len(s) - 2, 0)


def humanize_uptime(seconds: float | int | None) -> str:
    if not seconds or seconds < 0:
        return "—"
    seconds = int(seconds)
    d, rem = divmod(seconds, 86400)
    h, rem = divmod(rem, 3600)
    m, s = divmod(rem, 60)
    if d:
        return f"{d}d {h}h {m}m"
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def humanize_ts(value: Any) -> str:
    """Best-effort human timestamp from epoch seconds/ms or ISO string."""
    if value in (None, "", 0):
        return "never"
    try:
        if isinstance(value, (int, float)):
            ts = float(value)
            if ts > 1e12:  # milliseconds
                ts /= 1000.0
            dt = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone()
        else:
            text = str(value).replace("Z", "+00:00")
            dt = datetime.fromisoformat(text).astimezone()
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, OSError, OverflowError):
        return str(value)


def humanize_updated_ago(checked_at: Any, now: float | None = None) -> str:
    """Render ``quota_checked_at`` (epoch seconds) as a relative "N ago" string.

    Pure + deterministic (``now`` is injectable for tests). Returns "never" when
    no check has happened yet, and clamps tiny/negative deltas to "just now".
    """
    ts = _to_float(checked_at)
    if ts <= 0:
        return "never"
    if ts > 1e12:  # tolerate accidental milliseconds
        ts /= 1000.0
    current = time.time() if now is None else now
    delta = current - ts
    if delta < 0:
        delta = 0.0
    if delta < 2:
        return "just now"
    if delta < 60:
        return f"{int(delta)}s ago"
    if delta < 3600:
        return f"{int(delta // 60)}m ago"
    if delta < 86400:
        return f"{int(delta // 3600)}h ago"
    return f"{int(delta // 86400)}d ago"


def humanize_resets_in(expires_at_ms: Any, now: float | None = None) -> str:
    """Render a daily-reset deadline (epoch *milliseconds*) as "in Xh"/"in Xm".

    Pure + deterministic. Returns "—" when unknown and "due" when the deadline
    has already passed (a refresh should clear it shortly).
    """
    if expires_at_ms in (None, "", 0):
        return "—"
    ms = _to_float(expires_at_ms)
    if ms <= 0:
        return "—"
    deadline = ms / 1000.0
    current = time.time() if now is None else now
    delta = deadline - current
    if delta <= 0:
        return "due"
    if delta < 60:
        return "<1m"
    if delta < 3600:
        return f"in {int(delta // 60)}m"
    if delta < 86400:
        hours = int(delta // 3600)
        mins = int((delta % 3600) // 60)
        return f"in {hours}h {mins}m" if mins else f"in {hours}h"
    days = int(delta // 86400)
    hours = int((delta % 86400) // 3600)
    return f"in {days}d {hours}h" if hours else f"in {days}d"


def humanize_cooldown(seconds: Any) -> str:
    """Render circuit-breaker ``cooldown_remaining_seconds`` as a short countdown."""
    secs = _to_float(seconds)
    if secs <= 0:
        return ""
    if secs < 60:
        return f"{int(secs)}s"
    if secs < 3600:
        return f"{int(secs // 60)}m {int(secs % 60)}s"
    return f"{int(secs // 3600)}h {int((secs % 3600) // 60)}m"


# OAuth flow status -> human label (pure; used by the Add-account dialog).
_CONNECT_STATUS_LABELS = {
    "started": "Starting login\u2026",
    "pending": "Waiting for browser login\u2026",
    "ready": "Authorizing\u2026",
    "completed": "Login completed",
    "failed": "Login failed",
    "expired": "Login expired",
    "error": "Login error",
}


def connect_status_label(status: Any) -> str:
    """Map an OAuth flow status token to a human-readable label."""
    key = str(status or "").strip().lower()
    if key in _CONNECT_STATUS_LABELS:
        return _CONNECT_STATUS_LABELS[key]
    return key.replace("_", " ").capitalize() if key else "Unknown"


# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #
class AccountStatus(str, Enum):
    ACTIVE = "ACTIVE"
    STANDBY = "STANDBY"
    CIRCUIT_OPEN = "CIRCUIT_OPEN"
    DISABLED = "DISABLED"
    UNKNOWN = "UNKNOWN"

    @property
    def emoji(self) -> str:
        # Explicit unicode escapes so the glyphs are encoding-independent
        # (avoids mojibake / "??" if the file is read as a non-UTF-8 codepage).
        return {
            AccountStatus.ACTIVE: "\U0001F7E2",        # 🟢 green circle
            AccountStatus.STANDBY: "\U0001F7E1",       # 🟡 yellow circle
            AccountStatus.CIRCUIT_OPEN: "\U0001F534",  # 🔴 red circle
            AccountStatus.DISABLED: "\U000026AA",      # ⚪ white circle
            AccountStatus.UNKNOWN: "\U000026AB",       # ⚫ black circle
        }[self]

    @property
    def color(self) -> str:
        return {
            AccountStatus.ACTIVE: "#22c55e",
            AccountStatus.STANDBY: "#eab308",
            AccountStatus.CIRCUIT_OPEN: "#ef4444",
            AccountStatus.DISABLED: "#8b909c",
            AccountStatus.UNKNOWN: "#5a5f6b",
        }[self]

    @classmethod
    def coerce(cls, raw: Any, *, enabled: bool = True, is_current: bool = False) -> "AccountStatus":
        if is_current:
            return cls.ACTIVE
        if raw is None:
            return cls.STANDBY if enabled else cls.DISABLED
        text = str(raw).strip().upper().replace("-", "_").replace(" ", "_")
        aliases = {
            "ACTIVE": cls.ACTIVE,
            "CURRENT": cls.ACTIVE,
            "PRIMARY": cls.ACTIVE,
            "STANDBY": cls.STANDBY,
            "IDLE": cls.STANDBY,
            "READY": cls.STANDBY,
            "AVAILABLE": cls.STANDBY,
            "CIRCUIT_OPEN": cls.CIRCUIT_OPEN,
            "OPEN": cls.CIRCUIT_OPEN,
            "TRIPPED": cls.CIRCUIT_OPEN,
            "COOLDOWN": cls.CIRCUIT_OPEN,
            "RATE_LIMITED": cls.CIRCUIT_OPEN,
            "ERROR": cls.CIRCUIT_OPEN,
            "DISABLED": cls.DISABLED,
            "INACTIVE": cls.DISABLED,
            "OFF": cls.DISABLED,
        }
        if text in aliases:
            return aliases[text]
        return cls.STANDBY if enabled else cls.DISABLED


class GatewayState(str, Enum):
    RUNNING = "RUNNING"
    STOPPED = "STOPPED"
    STARTING = "STARTING"
    STOPPING = "STOPPING"
    ERROR = "ERROR"


# --------------------------------------------------------------------------- #
# Quota
# --------------------------------------------------------------------------- #
# Load-band thresholds shared by the per-model balance bars (matches the
# backend's quota-aware switching intent: usage_pct drives rotation).
LOAD_WARN_PCT = 70.0
LOAD_DANGER_PCT = 90.0


def load_color(pct: float) -> str:
    """Map a usage percentage to a band color (normal/warn/danger)."""
    if pct >= LOAD_DANGER_PCT:
        return "#ef4444"  # danger (red)
    if pct >= LOAD_WARN_PCT:
        return "#eab308"  # warn (amber)
    return "#22c55e"      # normal (green)


@dataclass
class ModelBalance:
    """Per-model unit balance from the ZCode billing/balance endpoint.

    Mirrors ``zai/usage_monitor.ModelBalance.to_dict`` (canonical keys
    ``model/total/used/remaining/usage_pct``); alternate spellings from the
    raw balance shape (``show_name``, ``total_units`` ...) are tolerated.
    """

    model: str
    total: int = 0
    used: int = 0
    remaining: int = 0
    usage_pct: float = 0.0
    # Daily-reset deadline (epoch ms) from the balance source; None if unknown.
    expires_at_ms: int | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelBalance":
        total = _to_int(_first(d, "total", "total_units", "limit"))
        used = _to_int(_first(d, "used", "used_units"))
        remaining_raw = _first(d, "remaining", "remaining_units")
        remaining = (
            _to_int(remaining_raw) if remaining_raw is not None else max(0, total - used)
        )
        pct = _first(d, "usage_pct", "usage_percentage", "percentage")
        if pct is None:
            pct = (used / total * 100.0) if total > 0 else 0.0
        expires_raw = _first(d, "expires_at_ms", "expires_at", "expiresAtMs")
        expires_at_ms = _to_int(expires_raw) if expires_raw is not None else None
        return cls(
            model=str(
                _first(d, "model", "show_name", "model_code", "name", default="model")
            ),
            total=total,
            used=used,
            remaining=remaining,
            usage_pct=round(min(100.0, max(0.0, _to_float(pct))), 1),
            expires_at_ms=expires_at_ms,
        )

    @property
    def color(self) -> str:
        return load_color(self.usage_pct)

    def display(self) -> str:
        if self.total <= 0 and self.used <= 0 and self.remaining <= 0:
            return "—"
        return f"{self.used:,} / {self.total:,}"


@dataclass
class QuotaWindow:
    used: int = 0
    limit: int = 0

    @property
    def percent(self) -> float:
        if self.limit <= 0:
            return 0.0
        return min(100.0, round(self.used / self.limit * 100.0, 1))

    def display(self) -> str:
        if self.limit <= 0 and self.used <= 0:
            return "—"
        if self.limit <= 0:
            return f"{self.used:,}"
        return f"{self.used:,} / {self.limit:,} ({self.percent:g}%)"


@dataclass
class Quota:
    five_hour: QuotaWindow = field(default_factory=QuotaWindow)
    weekly: QuotaWindow = field(default_factory=QuotaWindow)
    web_searches: QuotaWindow = field(default_factory=QuotaWindow)
    models: list[ModelBalance] = field(default_factory=list)
    usage_pct: float = 0.0
    # Daily Coding-Plan allotment exhausted: the upstream returns a VALID balance
    # but with an EMPTY models[] list (see zai/usage_monitor.AccountQuota). Default
    # False for backward-compat when the backend omits the field.
    exhausted: bool = False

    def model_for(self, *names: str) -> "ModelBalance | None":
        """Find a per-model balance by display name (case/format tolerant)."""
        def norm(value: str) -> str:
            return value.lower().replace("-", "").replace("_", "").replace(" ", "")
        wanted = {norm(n) for n in names}
        for mb in self.models:
            if norm(mb.model) in wanted:
                return mb
        return None

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "Quota":
        d = d or {}

        def window(*paths: str) -> QuotaWindow:
            """Resolve a {used, limit} window from several possible containers.

            The backend emits ``{"used", "limit", "remaining", "percentage"}``
            (see ``zai/usage_monitor.AccountQuota.to_dict``); alternate spellings
            are accepted as a fallback.
            """
            for p in paths:
                node = d.get(p)
                if isinstance(node, dict):
                    return QuotaWindow(
                        used=_to_int(_first(node, "used", "tokens", "count", "value")),
                        limit=_to_int(_first(node, "limit", "max", "cap", "quota")),
                    )
            return QuotaWindow()

        # Backend canonical: session (5h) / weekly (7d) / time_limit (web tools).
        five = window("session", "five_hour", "5h", "fiveHour", "tokens_5h")
        if five.used == 0 and five.limit == 0:
            five = QuotaWindow(
                used=_to_int(_first(d, "tokens_5h_used", "used_5h", "fiveHourUsed")),
                limit=_to_int(_first(d, "tokens_5h_limit", "limit_5h", "fiveHourLimit")),
            )

        week = window("weekly", "week", "tokens_weekly", "weekly_tokens")
        if week.used == 0 and week.limit == 0:
            week = QuotaWindow(
                used=_to_int(_first(d, "weekly_used", "tokens_weekly_used")),
                limit=_to_int(_first(d, "weekly_limit", "tokens_weekly_limit")),
            )

        web = window(
            "time_limit", "web_searches", "web_search", "websearch", "search", "time"
        )
        if web.used == 0 and web.limit == 0:
            web = QuotaWindow(
                used=_to_int(_first(d, "web_searches_used", "websearch_used")),
                limit=_to_int(_first(d, "web_searches_limit", "websearch_limit")),
            )
        raw_models = d.get("models")
        models: list[ModelBalance] = []
        if isinstance(raw_models, list):
            models = [ModelBalance.from_dict(m) for m in raw_models if isinstance(m, dict)]
        usage_pct = _to_float(_first(d, "usage_pct", "usage_percentage"))
        if usage_pct <= 0.0 and models:
            usage_pct = max((m.usage_pct for m in models), default=0.0)
        exhausted = bool(_first(d, "exhausted", default=False))
        return cls(
            five_hour=five,
            weekly=week,
            web_searches=web,
            models=models,
            usage_pct=round(usage_pct, 1),
            exhausted=exhausted,
        )


# --------------------------------------------------------------------------- #
# Account
# --------------------------------------------------------------------------- #
@dataclass
class Account:
    name: str
    account_id: str = ""
    api_key: str = ""
    priority: int = 0
    enabled: bool = True
    is_current: bool = False
    status: AccountStatus = AccountStatus.UNKNOWN
    last_used: Any = None
    quota: Quota = field(default_factory=Quota)
    # Identity / provenance surfaced from the backend snapshot.
    email: str = ""
    user_id: str = ""
    source: str = ""
    # Circuit-breaker + quota health (see zai/account_manager.list_accounts).
    circuit_state: str = ""
    failures: int = 0
    cooldown_remaining_seconds: float = 0.0
    quota_exhausted: bool = False
    quota_checked_at: float = 0.0
    # Usage counters.
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def masked_key(self) -> str:
        return mask_key(self.api_key)

    @property
    def in_cooldown(self) -> bool:
        return self.cooldown_remaining_seconds > 0

    @classmethod
    def from_dict(cls, d: dict[str, Any], *, current_name: str | None = None) -> "Account":
        name = str(_first(d, "name", "label", "id", "account", default="(unnamed)"))
        account_id = str(_first(d, "id", "account_id", "accountId", default="") or "")
        api_key = str(_first(d, "api_key", "apiKey", "key", "token", default=""))
        enabled = bool(_first(d, "enabled", "active", "is_enabled", default=True))
        is_current = bool(_first(d, "is_current", "current", "isCurrent", default=False))
        # current_name carries the backend's current_account_id (an id), so match
        # it against either the account id or its display name.
        if current_name is not None and current_name in (account_id, name):
            is_current = True

        circuit_state = str(_first(d, "circuit_state", "circuit", default="") or "").lower()
        quota_exhausted = bool(_first(d, "quota_exhausted", default=False))
        # Derive status from the backend's circuit_state / quota_exhausted flags
        # before falling back to any explicit status/state field.
        raw_status = _first(d, "status", "state")
        if raw_status is None:
            if circuit_state == "open":
                raw_status = "CIRCUIT_OPEN"
            elif quota_exhausted:
                raw_status = "CIRCUIT_OPEN"
            # "closed"/"half-open" -> let coerce decide via enabled/is_current
        status = AccountStatus.coerce(raw_status, enabled=enabled, is_current=is_current)

        stats = _first(d, "stats", default={}) or {}
        if not isinstance(stats, dict):
            stats = {}

        quota_node = _first(d, "quota", "quotas", "usage", "limits", default=d)
        return cls(
            name=name,
            account_id=account_id,
            api_key=api_key,
            priority=_to_int(_first(d, "priority", "order", "rank", default=0)),
            enabled=enabled,
            is_current=is_current,
            status=status,
            last_used=_first(
                d, "last_used", "lastUsed", "last_used_at", "lastUsedAt",
                "quota_checked_at",
            ),
            quota=Quota.from_dict(quota_node if isinstance(quota_node, dict) else None),
            email=str(_first(d, "email", default="") or ""),
            user_id=str(_first(d, "user_id", "userId", default="") or ""),
            source=str(_first(d, "source", default="") or ""),
            circuit_state=circuit_state,
            failures=_to_int(_first(d, "failures", default=0)),
            cooldown_remaining_seconds=_to_float(
                _first(d, "cooldown_remaining_seconds", "cooldown", default=0.0)
            ),
            quota_exhausted=quota_exhausted,
            quota_checked_at=_to_float(_first(d, "quota_checked_at", default=0.0)),
            total_requests=_to_int(_first(stats, "total_requests", default=0)),
            successful_requests=_to_int(_first(stats, "successful_requests", default=0)),
            failed_requests=_to_int(_first(stats, "failed_requests", default=0)),
            raw=d,
        )


def _acc_key(acc: "Account") -> str:
    """Stable identifier for an account (id preferred, else display name)."""
    return acc.account_id or acc.name


# State labels surfaced by ``account_quota_state`` (pure; used by the table to
# decide whether to show EXHAUSTED styling instead of empty/0% quota bars).
QUOTA_STATE_EXHAUSTED = "EXHAUSTED"
QUOTA_STATE_OK = "OK"


def account_quota_state(account: "Account") -> str:
    """Classify an account's daily Coding-Plan quota into a clear state label.

    Pure + deterministic so it can be unit-tested without Qt. Returns
    :data:`QUOTA_STATE_EXHAUSTED` when the daily allotment is exhausted — either
    the backend's per-quota ``exhausted`` flag (empty ``models[]``) or the
    account top-level ``quota_exhausted`` flag is set — otherwise
    :data:`QUOTA_STATE_OK`. A missing/healthy quota yields "OK".
    """
    if account.quota.exhausted or account.quota_exhausted:
        return QUOTA_STATE_EXHAUSTED
    return QUOTA_STATE_OK


def compute_next_in_line(
    accounts: list["Account"], current: str | None
) -> "Account | None":
    """Return the account the rotation would advance to after ``current``.

    Pure + deterministic so it can be unit-tested without Qt. ``accounts`` is the
    priority-ordered ring (lowest priority first, as produced by
    ``AccountsSnapshot.from_payload``); ``current`` is the active account's id or
    name. Walks the ring starting just after the current account, wrapping once,
    and returns the first account that is enabled and not quota-exhausted. The
    current account is never returned (returns None when it is the only
    candidate). Falls back to the first eligible account when ``current`` is
    unknown/None.
    """
    eligible = [a for a in accounts if a.enabled and not a.quota_exhausted]
    if not eligible:
        return None

    # Locate the current account within the FULL ring (it may itself be
    # exhausted/disabled yet still be the sticky current).
    cur_idx = -1
    if current is not None:
        for i, a in enumerate(accounts):
            if current in (a.account_id, a.name):
                cur_idx = i
                break

    if cur_idx < 0:
        # Unknown current: the next pick is simply the first eligible account.
        return eligible[0]

    n = len(accounts)
    for step in range(1, n + 1):
        cand = accounts[(cur_idx + step) % n]
        if cand.enabled and not cand.quota_exhausted and _acc_key(cand) != _acc_key(
            accounts[cur_idx]
        ):
            return cand
    return None


@dataclass
class AccountsSnapshot:
    accounts: list[Account] = field(default_factory=list)
    multi_account: bool = False
    current_name: str | None = None
    source: str = ""  # "api" | "file" | ""
    error: str | None = None

    @property
    def current(self) -> Account | None:
        for a in self.accounts:
            if a.is_current:
                return a
        return None

    @property
    def next_in_line(self) -> Account | None:
        """The account rotation would advance to after the current one."""
        cur = self.current
        cur_key = (cur.account_id or cur.name) if cur else self.current_name
        return compute_next_in_line(self.accounts, cur_key)

    @classmethod
    def from_payload(cls, payload: Any, *, source: str) -> "AccountsSnapshot":
        """Parse either the admin API response or raw accounts.json contents."""
        current_name: str | None = None
        raw_list: list[Any] = []

        if isinstance(payload, dict):
            current_name = _first(
                payload,
                "current_account_id",  # backend canonical (routes/admin.py)
                "current",
                "current_account",
                "currentAccount",
                "active",
            )
            if isinstance(current_name, dict):
                current_name = _first(current_name, "name", "id", "label")
            container = _first(
                payload, "accounts", "items", "data", "list", default=None
            )
            if isinstance(container, list):
                raw_list = container
            elif isinstance(container, dict):
                # mapping of name -> account dict
                raw_list = [
                    {**v, "name": v.get("name", k)} if isinstance(v, dict) else {"name": k}
                    for k, v in container.items()
                ]
            elif isinstance(payload.get("accounts"), dict):
                raw_list = list(payload["accounts"].values())
        elif isinstance(payload, list):
            raw_list = payload

        accounts = [
            Account.from_dict(item, current_name=current_name)
            for item in raw_list
            if isinstance(item, dict)
        ]
        accounts.sort(key=lambda a: (a.priority, a.name.lower()))

        if current_name and not any(a.is_current for a in accounts):
            for a in accounts:
                if a.name == current_name:
                    a.is_current = True
                    a.status = AccountStatus.ACTIVE
                    break

        return cls(
            accounts=accounts,
            multi_account=len(accounts) > 1,
            current_name=current_name or (accounts[0].name if accounts else None),
            source=source,
        )


# --------------------------------------------------------------------------- #
# Gateway runtime status
# --------------------------------------------------------------------------- #
@dataclass
class GatewayStatus:
    state: GatewayState = GatewayState.STOPPED
    pid: int | None = None
    uptime_seconds: float = 0.0
    port: int = 12006
    healthy: bool = False
    detail: str = ""

    @property
    def uptime_display(self) -> str:
        return humanize_uptime(self.uptime_seconds)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def _parse_env_file(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if not path.is_file():
        return env
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            val = val.strip().strip('"').strip("'")
            env[key.strip()] = val
    except OSError:
        pass
    return env


@dataclass
class Config:
    """Resolved runtime configuration for the GUI.

    Resolution order (later overrides earlier):
        defaults  ->  gateway .env  ->  gui_config.json  ->  OS environment
    """

    gateway_root: Path
    gui_dir: Path
    port: int = 12006
    host: str = "localhost"
    proxy_api_key: str = ""
    accounts_file: Path = field(default=Path("accounts.json"))
    accounts_state_file: Path = field(default=Path("accounts_state.json"))
    log_file: Path | None = None
    start_command: list[str] = field(default_factory=list)
    poll_interval_ms: int = 5000
    config_editor: str = ""  # explicit editor override; empty => OS default

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def dashboard_url(self) -> str:
        return f"{self.base_url}/dashboard"

    @classmethod
    def load(cls, gui_dir: Path) -> "Config":
        gui_dir = gui_dir.resolve()
        root = gui_dir.parent
        env = _parse_env_file(root / ".env")

        gui_cfg: dict[str, Any] = {}
        cfg_path = gui_dir / "gui_config.json"
        if cfg_path.is_file():
            try:
                # utf-8-sig tolerates a UTF-8 BOM (some editors add one).
                gui_cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
            except (OSError, json.JSONDecodeError):
                gui_cfg = {}

        def pick(*keys: str, default: Any = None) -> Any:
            for k in keys:
                if k in os.environ and os.environ[k]:
                    return os.environ[k]
            for k in keys:
                if k in gui_cfg and gui_cfg[k] not in (None, ""):
                    return gui_cfg[k]
            for k in keys:
                if k in env and env[k]:
                    return env[k]
            return default

        port = _to_int(
            pick("ZAI_PORT", "GATEWAY_PORT", "SERVER_PORT", "PORT", default=12006), 12006
        )
        host = str(
            pick("ZAI_HOST", "GATEWAY_HOST", "SERVER_HOST", "HOST", default="localhost")
        )
        if host in ("0.0.0.0", "::"):  # bind-all -> reachable via localhost
            host = "localhost"

        # Proxy auth key: clients (and this GUI's admin calls) must send
        # "Authorization: Bearer <PROXY_API_KEY>" (see routes/admin.py).
        proxy_api_key = str(pick("PROXY_API_KEY", "ZAI_PROXY_API_KEY", default="") or "")

        def resolve_path(value: Any, fallback: str) -> Path:
            p = Path(str(value or fallback))
            return p if p.is_absolute() else (root / p)

        accounts_file = resolve_path(
            pick("ZAI_ACCOUNTS_FILE", "ACCOUNTS_CONFIG_FILE", "ACCOUNTS_FILE"),
            "accounts.json",
        )
        state_file = resolve_path(
            pick("ZAI_ACCOUNTS_STATE_FILE", "ACCOUNTS_STATE_FILE"),
            "accounts_state.json",
        )

        log_value = pick("ZAI_LOG_FILE", "LOG_FILE", "GATEWAY_LOG_FILE")
        log_file = resolve_path(log_value, "") if log_value else None

        start_cmd_raw = pick("ZAI_START_CMD", "GATEWAY_START_CMD", default=None)
        start_command: list[str] = []
        if isinstance(start_cmd_raw, list):
            start_command = [str(x) for x in start_cmd_raw]
        elif isinstance(start_cmd_raw, str) and start_cmd_raw.strip():
            import shlex

            start_command = shlex.split(start_cmd_raw, posix=(os.name != "nt"))
        if not start_command:
            # Sensible default: launch the gateway main.py with this interpreter.
            # Runs with the repo root as cwd (see gateway.GatewayProcess.start).
            start_command = [sys.executable, "main.py"]

        poll = _to_int(pick("ZAI_POLL_MS", default=gui_cfg.get("poll_interval_ms", 5000)), 5000)
        editor = str(pick("ZAI_CONFIG_EDITOR", "EDITOR", default="") or "")

        return cls(
            gateway_root=root,
            gui_dir=gui_dir,
            port=port,
            host=host,
            proxy_api_key=proxy_api_key,
            accounts_file=accounts_file,
            accounts_state_file=state_file,
            log_file=log_file,
            start_command=start_command,
            poll_interval_ms=max(1500, poll),
            config_editor=editor,
        )
