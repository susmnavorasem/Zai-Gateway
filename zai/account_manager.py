# -*- coding: utf-8 -*-

"""
Account manager for ZAI Gateway.

Manages multiple Z.AI API keys with:
- SEQUENTIAL rotation (NOT round-robin): use one account until its quota is
  exhausted or it errors, then advance to the next by priority order.
- Circuit breaker with exponential backoff for failing accounts.
- Quota-aware switching: when an account's token usage crosses
  QUOTA_SWITCH_THRESHOLD (default 95%), it is skipped in favour of the next.
- State persistence to accounts_state.json (atomic write).
- Priority-based ordering (lower `priority` number = tried first).

Account configuration (accounts.json) is a list of entries:
    [
      {"id": "acc1", "api_key": "sk-...", "priority": 0, "enabled": true},
      {"id": "acc2", "api_key": "sk-...", "priority": 1}
    ]
If `id` is omitted, a stable id is derived from a hash of the api_key.
"""

import asyncio
import hashlib
import json
import os
import random
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from loguru import logger

import config as _config
from config import (
    ACCOUNT_RECOVERY_TIMEOUT,
    ACCOUNT_MAX_BACKOFF_MULTIPLIER,
    ACCOUNT_PROBABILISTIC_RETRY_CHANCE,
    STATE_SAVE_INTERVAL_SECONDS,
    QUOTA_SWITCH_THRESHOLD,
    QUOTA_CACHE_TTL,
    QUOTA_POLL_INTERVAL,
    QUOTA_POLL_ACCOUNT_DELAY,
    WAF_COOLDOWN_SECONDS,
)
from zai.account_errors import ErrorType
from zai.usage_monitor import (
    UsageMonitor,
    AccountQuota,
    _normalize_model_name,
)
from zai.zcode_plan import map_model_id, ZCODE_PLAN_MODEL_MAP

# Lower bound for the quota poll cadence. Guards against a misconfigured
# QUOTA_POLL_INTERVAL=0 turning poll_quotas_periodically into a busy-loop.
_MIN_POLL_INTERVAL = 5.0

# Wire model ids the gateway tracks per-model (the values of the zcode-plan
# model map, e.g. GLM-5.2 / GLM-5-Turbo). Only these are eligible for
# per-model exhaustion; any other model id falls back to whole-account
# behavior (backward compatible with non-coding-plan models like glm-4.6).
_KNOWN_WIRE_MODELS = frozenset(ZCODE_PLAN_MODEL_MAP.values())


def _restrict_perms(path: Path) -> None:
    """
    Best-effort restrict a sensitive file to owner read/write only (0600).

    POSIX-only; on Windows os.chmod cannot express POSIX modes, so this is a
    no-op there. Never raises: permission hardening must not break persistence.
    """
    try:
        os.chmod(path, 0o600)
    except (OSError, NotImplementedError) as e:  # noqa: BLE001 - best-effort
        logger.debug(f"Could not chmod {path.name} to 0600: {type(e).__name__}")


def _format_duration(seconds: float) -> str:
    """Human-readable duration (e.g. '30s', '5m', '2h', '1d')."""
    if seconds < 60:
        return f"{int(seconds)}s"
    if seconds < 3600:
        return f"{int(seconds / 60)}m"
    if seconds < 86400:
        return f"{int(seconds / 3600)}h"
    return f"{int(seconds / 86400)}d"


def _coerce_models_exhausted(me: Any) -> Dict[str, float]:
    """
    Defensively rebuild a persisted per-model exhaustion map.

    A tampered/corrupted state file may carry a non-numeric inner value
    (e.g. ``{"GLM-5.2": "notanumber"}``). Float-coercing it inline would raise
    and crash gateway startup, so we drop any entry whose value cannot be
    coerced and keep the valid ones. Non-dict input -> {} (backward compatible).
    """
    if not isinstance(me, dict):
        return {}
    out: Dict[str, float] = {}
    for k, v in me.items():
        try:
            out[str(k)] = float(v)
        except (TypeError, ValueError):
            continue  # drop malformed entry, don't crash startup
    return out


# ZCode "Coding Plan" daily quota reset boundary. The plan resets at local
# Beijing midnight (UTC+8); the balance endpoint reports every model's
# ``expires_at`` as exactly one second before that boundary (e.g.
# 2026-06-26 23:59:59 +08:00). We use that boundary as the until-timestamp for a
# RUNTIME-1005 sticky exhaustion so the model becomes eligible again only after
# the daily reset (when a fresh generation can confirm). UTC+8, no DST.
_ZCODE_RESET_TZ = timezone(timedelta(hours=8))

# Floor guard: never set a runtime-1005 sticky window shorter than this. Protects
# against a clock/skew edge right at the reset boundary collapsing the sticky
# window to ~0s and reopening the oscillation for a few seconds.
_MIN_RUNTIME_STICKY_SECONDS = 60.0

# Upper-bound guard: never set a runtime-1005 sticky window LONGER than this.
# The until-epoch can come from an upstream balance ``expires_at`` that may be
# malformed/garbage (e.g. a far-future value); without a cap such a value could
# bench a model for days. 26h is comfortably past any single daily reset (24h
# cycle + slack), so a legitimate next-reset boundary is never clipped while a
# bad value can only stick until the next reset window.
_MAX_RUNTIME_STICKY_SECONDS = 26.0 * 3600.0


def _next_zcode_reset_epoch(now: Optional[float] = None) -> float:
    """
    Epoch (seconds) of the NEXT ZCode daily-reset boundary after ``now``.

    The Coding Plan resets at 00:00:00 Beijing time (UTC+8). Returns the epoch
    of the upcoming midnight boundary in that timezone; if ``now`` is already
    past today's boundary, returns tomorrow's. Pure/clock-only (no I/O), so it is
    safe to call under the manager lock and trivially monkeypatchable in tests.
    """
    ts = time.time() if now is None else now
    local = datetime.fromtimestamp(ts, _ZCODE_RESET_TZ)
    # Next local midnight (start of the following day in UTC+8).
    next_midnight = (local + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return next_midnight.timestamp()


def _normalize_balance_expiry(raw: Any) -> Optional[float]:
    """
    Coerce a balance ``expires_at`` value to an epoch in SECONDS.

    The field is documented as milliseconds (``expires_at_ms``) but live ZCode
    responses send epoch SECONDS (10 digits). Heuristic: a value that looks like
    milliseconds (>= 1e12, i.e. year ~2001+ in ms) is divided by 1000; otherwise
    it is treated as seconds. Returns None for missing/uncoercible/non-positive
    input so the caller falls back to the computed Beijing-midnight boundary.
    """
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if val <= 0:
        return None
    # >= 1e12 seconds would be year 33658; such a magnitude is milliseconds.
    if val >= 1e12:
        val /= 1000.0
    return val


def _runtime_exhaustion_expiry(account: "Account", wire: str) -> float:
    """
    Compute the until-epoch for a RUNTIME-1005 sticky per-model exhaustion.

    Prefers the model's own ``expires_at`` from the latest balance snapshot (the
    authoritative daily-reset boundary the ZCode plan itself reports); falls back
    to the computed next Beijing-midnight boundary when no snapshot/expiry is
    available. Floored to ``now + _MIN_RUNTIME_STICKY_SECONDS`` so a value at or
    behind ``now`` (already-elapsed or skewed) can never collapse the sticky
    window and reopen the oscillation.
    """
    now = time.time()
    expiry: Optional[float] = None
    quota = account.quota
    if quota is not None and quota.ok and quota.models:
        target = _normalize_model_name(wire)
        for m in quota.models:
            if _normalize_model_name(m.model) == target:
                expiry = _normalize_balance_expiry(m.expires_at_ms)
                break
    if expiry is None:
        expiry = _next_zcode_reset_epoch(now)
    # Floor: never shorter than the minimum sticky window.
    expiry = max(expiry, now + _MIN_RUNTIME_STICKY_SECONDS)
    # Upper cap: a malformed/garbage upstream ``expires_at`` (e.g. a far-future
    # epoch) must never bench a model for days. 26h sits comfortably past any
    # single daily reset (24h cycle + slack), so a legitimate next-reset value is
    # untouched while a bad value can only stick until the next reset window.
    return min(expiry, now + _MAX_RUNTIME_STICKY_SECONDS)


@dataclass
class AccountStats:
    """Usage statistics for an account."""
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0


@dataclass
class Account:
    """
    A single Z.AI account/token with runtime state.

    Attributes:
        id: Stable unique identifier.
        api_key: Z.AI API key (secret).
        priority: Ordering priority (lower = preferred).
        enabled: Whether the account participates in rotation.
        failures: Consecutive failure count (circuit breaker).
        last_failure_time: Epoch of last failure.
        quota: Last fetched quota snapshot (or None).
        quota_checked_at: Epoch when quota was last fetched.
        quota_exhausted: Sticky flag set when quota >= threshold.
        models_exhausted: Per-model runtime exhaustion map. Keyed by the WIRE
            model id (``GLM-5.2``/``GLM-5-Turbo``). The value is an
            exhausted-until epoch whose MAGNITUDE encodes the SOURCE:
              * ``value > now`` (a FUTURE epoch): RUNTIME-1005 sticky exhaustion.
                The live generation returned code 1005/1308/1113 (the model is
                REALLY spent), which is authoritative over the balance endpoint's
                (unreliable) "looks fine" number. Active until the daily-reset
                boundary; the balance poller MUST NOT clear it while still
                future. Only after expiry does the model become eligible again
                (a fresh generation then confirms).
              * ``value <= 0`` (``0.0``/negative): LEGACY sticky sentinel from
                old state files / pre-fix code. Clearable by the balance poller
                when balance recovers (backward compatible).
              * ``0 < value <= now`` (elapsed): an expired runtime entry; treated
                as clear and eligible for housekeeping removal by the poller.
            Lets one model bench without benching the whole account.
        stats: Usage statistics.
    """
    id: str
    api_key: str
    priority: int = 0
    enabled: bool = True
    failures: int = 0
    last_failure_time: float = 0.0
    quota: Optional[AccountQuota] = None
    quota_checked_at: float = 0.0
    quota_exhausted: bool = False
    models_exhausted: Dict[str, float] = field(default_factory=dict)
    stats: AccountStats = field(default_factory=AccountStats)
    # ZCode account metadata (safe to display: email/name/user_id). The
    # upstream auth token IS api_key (the ZCode JWT for Coding Plan accounts).
    email: str = ""
    name: str = ""
    user_id: str = ""
    source: str = "manual"          # "manual" | "import" | "oauth"
    zai_access_token: str = ""      # Z.AI OAuth access token (secret; not logged)

    def masked_key(self) -> str:
        """Return a masked form of the API key for display/logging."""
        if not self.api_key:
            return ""
        if len(self.api_key) <= 8:
            return "****"
        return f"{self.api_key[:4]}...{self.api_key[-4:]}"

    def is_model_exhausted(self, model: Optional[str]) -> bool:
        """
        Per-model exhaustion verdict for this account.

        Resolution order:
          1. ``model`` is None -> fall back to the per-account
             ``quota_exhausted`` flag (model-agnostic, backward compatible).
          2. Map the wire id (``glm-5.2`` -> ``GLM-5.2``) and consult the
             runtime ``models_exhausted`` store FIRST (set by the live 1005
             path). An entry with a zero/negative ("sticky") or still-future
             expiry counts as exhausted; an elapsed expiry is treated as clear.
          3. Otherwise consult the quota snapshot via
             ``AccountQuota.is_model_exhausted`` (True/False).
          4. If the snapshot can'"'"'t decide (no quota, empty ``models``, or the
             model isn'"'"'t in the balance) -> fall back to ``quota_exhausted``.

        Keeps an account spent on one model selectable for the other, while
        empty-balance / unknown-model cases stay safe by deferring to the
        whole-account flag.
        """
        if model is None:
            return self.quota_exhausted

        wire = map_model_id(model)

        until = self.models_exhausted.get(wire)
        if until is not None and (until <= 0 or until > time.time()):
            return True

        if self.quota is not None and self.quota.ok:
            verdict = self.quota.is_model_exhausted(wire, QUOTA_SWITCH_THRESHOLD)
            if verdict is not None:
                return verdict

        # Unknown model / no usable per-model data -> per-account flag.
        return self.quota_exhausted


class AccountManager:
    """
    Sequential, quota-aware account manager with circuit breaking.

    Selection (get_next_account) walks accounts in priority order starting from
    the current sticky index, skipping accounts that are: disabled, in circuit
    cooldown, quota-exhausted, or already tried in the current failover loop.
    The sticky index only advances on quota exhaustion / persistent failure,
    realizing "use one account until exhausted, then move on".
    """

    def __init__(self, credentials_file: str, state_file: str):
        self._credentials_file = credentials_file
        self._state_file = state_file
        self._accounts: Dict[str, Account] = {}
        self._order: List[str] = []  # account ids sorted by (priority, id)
        self._current_index: int = 0
        self._lock = asyncio.Lock()
        self._dirty = False
        self._shared_client: Optional[httpx.AsyncClient] = None
        self._monitor: Optional[UsageMonitor] = None
        # Anti-WAF pacing: epoch (time.time()) until which GENERATION requests
        # back off after an Aliyun WAF block was detected. 0.0 = no cooldown.
        # A simple float read/written without an await in between, so no extra
        # lock is needed (single-threaded asyncio event loop). Auto-expires.
        self._waf_blocked_until: float = 0.0
        # Self-heal (WARP egress IP rotation): when a WAF block opens a cooldown
        # we schedule ONE background warp_reconnect() to rotate to a fresh egress
        # IP. Debounced so a burst of N blocks spawns only ONE reconnect per
        # cooldown window. ``_warp_reconnect_until`` is the debounce deadline
        # (epoch); a reference to the live task is held in ``_warp_reconnect_task``
        # so the loop does not garbage-collect it mid-flight.
        self._warp_reconnect_until: float = 0.0
        self._warp_reconnect_task: Optional[asyncio.Task] = None
        # Per-chat sticky session pins: session_key -> (account_id, last_used).
        # An OpenCode chat sends a stable id (X-Session-Id / x-session-affinity)
        # on every request; we pin it to one account so the chat keeps the same
        # account (warm context, fewer jumps) until that account's model is
        # exhausted, while NEW chats spread least-loaded across the fleet.
        # IN-MEMORY ONLY (never persisted): the keys are opaque ses_... ids, no
        # secrets. Ordered for O(1) LRU eviction (move_to_end on touch, popitem
        # oldest-first on over-cap). Bounded by SESSION_STICKY_TTL (age) and
        # SESSION_STICKY_MAX (count). All access is under self._lock.
        self._session_assignments: "OrderedDict[str, Tuple[str, float]]" = (
            OrderedDict()
        )

    # ----------------------------------------------------------------------------
    # Loading
    # ----------------------------------------------------------------------------

    def set_shared_client(self, client: httpx.AsyncClient) -> None:
        """Attach a shared httpx client for quota polling."""
        self._shared_client = client
        self._monitor = UsageMonitor(shared_client=client)

    async def load_credentials(self) -> None:
        """Load accounts from the credentials file."""
        path = Path(self._credentials_file).expanduser()
        if not path.exists():
            logger.warning(f"Accounts file not found: {self._credentials_file}")
            return

        try:
            with open(path, "r", encoding="utf-8") as f:
                entries = json.load(f)
        except Exception as e:  # noqa: BLE001
            logger.error(f"Failed to load accounts file: {e}")
            return

        if not isinstance(entries, list):
            logger.error("Accounts file must contain a JSON array of accounts")
            return

        for entry in entries:
            if not isinstance(entry, dict):
                continue
            api_key = entry.get("api_key") or entry.get("apiKey") or ""
            if not api_key:
                logger.warning(f"Skipping account without api_key: {entry.get('id')}")
                continue
            if not entry.get("enabled", True):
                continue
            account_id = entry.get("id")
            if not account_id:
                digest = hashlib.sha256(api_key.encode()).hexdigest()[:16]
                account_id = f"acc_{digest}"
            self._accounts[account_id] = Account(
                id=account_id,
                api_key=api_key,
                priority=int(entry.get("priority", 0)),
                enabled=True,
                email=entry.get("email", "") or "",
                name=entry.get("name", "") or "",
                user_id=str(entry.get("user_id", "") or ""),
                source=entry.get("source", "manual") or "manual",
                zai_access_token=entry.get("zai_access_token", "") or "",
            )

        self._rebuild_order()
        logger.info(f"Loaded {len(self._accounts)} account(s)")

    def _rebuild_order(self) -> None:
        """
        Sort account ids by (priority, id) for deterministic sequencing.

        Preserves the sticky current account across rebuilds (e.g. when an
        account is added/removed at runtime): the current index is repointed to
        the new position of whichever account id was sticky before the rebuild,
        so adding a higher-priority account never silently shifts selection to a
        different account. If the previously sticky id is gone, the index is
        merely clamped into range.
        """
        previous_id = self.get_current_account_id() if self._order else None
        self._order = sorted(
            self._accounts.keys(),
            key=lambda aid: (self._accounts[aid].priority, aid),
        )
        if not self._order:
            self._current_index = 0
            return
        if previous_id is not None and previous_id in self._order:
            self._current_index = self._order.index(previous_id)
        else:
            self._current_index %= len(self._order)

    # ----------------------------------------------------------------------------
    # State persistence
    # ----------------------------------------------------------------------------

    async def load_state(self) -> None:
        """Restore runtime state (failures, sticky index, stats) from disk."""
        path = Path(self._state_file)
        if not path.exists():
            logger.debug("State file not found, starting fresh")
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read()
        except OSError as e:
            logger.error(f"Failed to read state file: {e}")
            return

        # Empty or whitespace-only file -> treat as fresh state.
        if not raw.strip():
            logger.warning("State file is empty; starting with fresh state")
            return

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            logger.error(f"State file is not valid JSON ({e}); starting fresh")
            return
        except Exception as e:  # noqa: BLE001
            logger.error(f"Failed to load state: {e}")
            return

        # Defensively coerce non-dict payloads (e.g. a legacy "[]") to a dict so
        # the gateway never crashes on a malformed/empty state file.
        if not isinstance(data, dict):
            logger.warning(
                "State file did not contain a JSON object; ignoring its contents"
            )
            data = {}

        self._current_index = data.get("current_index", 0)
        for account_id, adata in data.get("accounts", {}).items():
            acc = self._accounts.get(account_id)
            if not acc:
                continue
            acc.failures = adata.get("failures", 0)
            acc.last_failure_time = adata.get("last_failure_time", 0.0)
            acc.quota_exhausted = adata.get("quota_exhausted", False)
            # Per-model runtime exhaustion (backward compatible: missing -> {}).
            # Tolerate non-coercible inner values: drop them instead of raising
            # so a corrupted/tampered state file never crashes startup.
            acc.models_exhausted = _coerce_models_exhausted(
                adata.get("models_exhausted", {})
            )
            sd = adata.get("stats", {})
            acc.stats = AccountStats(
                total_requests=sd.get("total_requests", 0),
                successful_requests=sd.get("successful_requests", 0),
                failed_requests=sd.get("failed_requests", 0),
            )
        # Clamp index into range.
        if self._order:
            self._current_index %= len(self._order)
        logger.info(f"Loaded state for {len(self._accounts)} account(s)")

    async def _save_state(self) -> None:
        """Atomically persist runtime state to disk."""
        data = {
            "current_index": self._current_index,
            "accounts": {
                acc.id: {
                    "failures": acc.failures,
                    "last_failure_time": acc.last_failure_time,
                    "quota_exhausted": acc.quota_exhausted,
                    "models_exhausted": dict(acc.models_exhausted),
                    "stats": {
                        "total_requests": acc.stats.total_requests,
                        "successful_requests": acc.stats.successful_requests,
                        "failed_requests": acc.stats.failed_requests,
                    },
                }
                for acc in self._accounts.values()
            },
        }
        path = Path(self._state_file)
        tmp = path.with_suffix(".json.tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            tmp.replace(path)
            logger.debug("State saved")
        except Exception as e:  # noqa: BLE001
            logger.error(f"Failed to save state: {e}")
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    async def save_state_periodically(self) -> None:
        """Background loop: persist state when dirty."""
        while True:
            await asyncio.sleep(STATE_SAVE_INTERVAL_SECONDS)
            if self._dirty:
                async with self._lock:
                    await self._save_state()
                    self._dirty = False

    # ----------------------------------------------------------------------------
    # Quota
    # ----------------------------------------------------------------------------

    async def _refresh_quota(self, account: Account) -> None:
        """Fetch and apply quota for an account (updates exhausted flag)."""
        if self._monitor is None:
            self._monitor = UsageMonitor(shared_client=self._shared_client)
        quota = await self._monitor.fetch_quota(account.api_key)
        account.quota = quota
        account.quota_checked_at = time.time()
        if quota.ok:
            pct = quota.usage_pct
            was_exhausted = account.quota_exhausted
            # An account is exhausted when EITHER usage is at/above the switch
            # threshold OR the Coding Plan balance came back valid but with zero
            # spendable per-model rows (daily allotment exhausted/expired until
            # reset). The latter would otherwise read as 0% (usage_pct falls back
            # to 0.0 with no model rows) and falsely clear the exhausted flag.
            # When the daily reset later returns non-empty low-usage balances,
            # both conditions are False again, so the flag clears (auto-recovery).
            empty_exhausted = quota.exhausted
            account.quota_exhausted = empty_exhausted or pct >= QUOTA_SWITCH_THRESHOLD
            # Daily-reset recovery for per-model runtime exhaustion: clear the
            # runtime flag for any model the fresh balance shows back under the
            # switch threshold WITH spendable remaining. Normalized so the
            # wire-id store key matches the balance display name. Only runs when
            # there is something to clear and real model rows exist (empty
            # models[] -> whole-account exhausted path handled above).
            #
            # CRITICAL (oscillation fix): a RUNTIME-1005 sticky entry (value is a
            # FUTURE epoch) is AUTHORITATIVE and must NOT be cleared here even if
            # the balance shows that model under threshold with remaining>0 -- the
            # balance number is unreliable and disagrees with the actual 1005
            # generation result. Clearing it is exactly what re-selected the
            # account, solved a fresh captcha, and re-1005'd in a loop (the
            # captcha storm). So only LEGACY sentinels (value <= 0) and
            # already-ELAPSED runtime entries (0 < value <= now) are clearable by
            # balance recovery; a still-future runtime window persists until its
            # daily-reset expiry, after which a fresh generation re-confirms.
            if account.models_exhausted and quota.models:
                now = time.time()
                recovered = {
                    _normalize_model_name(m.model)
                    for m in quota.models
                    if m.remaining > 0 and m.usage_pct < QUOTA_SWITCH_THRESHOLD
                }
                for wire in list(account.models_exhausted.keys()):
                    until = account.models_exhausted[wire]
                    # Runtime-1005 sticky window still active -> balance can NOT
                    # clear it (it overrides the "looks fine" balance signal).
                    if until > now:
                        continue
                    if _normalize_model_name(wire) in recovered:
                        account.models_exhausted.pop(wire, None)
            if account.quota_exhausted and not was_exhausted:
                reason = (
                    "no spendable model balances (daily allotment exhausted)"
                    if empty_exhausted
                    else f"{pct:.1f}% >= {QUOTA_SWITCH_THRESHOLD}% threshold"
                )
                logger.warning(
                    f"Account {account.id} quota exhausted: {reason}"
                )
            self._dirty = True

    async def refresh_all_quotas(self) -> None:
        """Force-refresh quota for every account (admin endpoint)."""
        async with self._lock:
            for account in self._accounts.values():
                await self._refresh_quota(account)
            await self._save_state()
            self._dirty = False

    async def refresh_one(self, account_id: str) -> Optional[Dict[str, Any]]:
        """
        Force-refresh quota for a single account.

        Args:
            account_id: The account id to refresh.

        Returns:
            The refreshed account snapshot (from list_accounts), or None if the
            account does not exist.
        """
        async with self._lock:
            account = self._accounts.get(account_id)
            if account is None:
                return None
            await self._refresh_quota(account)
            await self._save_state()
            self._dirty = False
        snapshot = self.list_accounts()
        return next((a for a in snapshot if a.get("id") == account_id), None)

    async def poll_quotas_once(self) -> None:
        """
        Refresh EVERY account's quota SEQUENTIALLY (one at a time) for the
        background poller.

        Unlike ``refresh_all_quotas`` (the admin endpoint, which holds the
        manager lock for the whole batch), this snapshots the account list under
        the lock and then refreshes each account OUTSIDE the lock, so a slow
        balance poll never blocks request-time account selection. Accounts are
        processed strictly one at a time with a small ``QUOTA_POLL_ACCOUNT_DELAY``
        between them, because the ZCode balance endpoint is IP rate-limited; the
        underlying ``UsageMonitor`` additionally serializes all balance calls
        through its module-level lock and honours its per-JWT cache.

        ``_refresh_quota`` already clears ``quota_exhausted`` when usage drops
        below the switch threshold (daily-reset recovery) and sets it when at/
        above. A fetch failure for one account is caught and logged (account id
        only; never a secret) and MUST NOT stop the cycle.
        """
        async with self._lock:
            accounts = list(self._accounts.values())

        last = len(accounts) - 1
        for idx, account in enumerate(accounts):
            try:
                await self._refresh_quota(account)
            except Exception as e:  # noqa: BLE001 - one bad account never stops the cycle
                logger.warning(
                    f"Quota poll: refresh failed for {account.id}: "
                    f"{type(e).__name__}: {e}"
                )
            # Space out sequential polls to avoid IP-level rate limiting. Skip
            # the wait after the final account (no point delaying before sleep).
            if QUOTA_POLL_ACCOUNT_DELAY > 0 and idx < last:
                await asyncio.sleep(QUOTA_POLL_ACCOUNT_DELAY)

        # Persist any quota_exhausted / recovery changes from this cycle.
        async with self._lock:
            if self._dirty:
                await self._save_state()
                self._dirty = False

    async def poll_quotas_periodically(self) -> None:
        """
        Background loop: proactively refresh ALL accounts' quotas on a cadence.

        Every ``QUOTA_POLL_INTERVAL`` seconds it runs one sequential
        ``poll_quotas_once`` cycle. Resilient by design: any error inside a cycle
        is caught so the loop never dies and continues on the next interval.
        ``CancelledError`` is allowed to propagate so the task tears down cleanly
        on shutdown (no "task was destroyed" warning).
        """
        while True:
            await asyncio.sleep(max(QUOTA_POLL_INTERVAL, _MIN_POLL_INTERVAL))
            try:
                await self.poll_quotas_once()
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - the poll loop must never crash
                logger.warning(f"Quota poll cycle failed: {type(e).__name__}: {e}")

    # ----------------------------------------------------------------------------
    # Selection (sequential + circuit breaker + quota aware)
    # ----------------------------------------------------------------------------

    async def get_next_account(
        self,
        exclude_accounts: Optional[set] = None,
        model: Optional[str] = None,
        session_key: Optional[str] = None,
    ) -> Optional[Account]:
        """
        Select a usable account.

        ``session_key`` (the per-chat OpenCode id from X-Session-Id /
        x-session-affinity) turns on PER-CHAT sticky assignment: the chat is
        pinned to one account and keeps it across calls while that account stays
        usable, and a NEW chat is spread least-loaded across the fleet. When
        ``session_key`` is None the EXACT legacy global-sticky walk runs
        (backward compatible). In BOTH paths an account is returned only if it
        passes ALL gates (enabled, not excluded, not in circuit cooldown, not
        per-model exhausted): the session layer is a preference, never a bypass.

        Returns:
            An Account ready to use, or None if none are available.
        """
        if session_key is not None:
            return await self._get_session_account(
                session_key, exclude_accounts, model
            )
        return await self._get_next_account_legacy(exclude_accounts, model)

    def _gate_check(
        self,
        account: Optional[Account],
        exclude_accounts: Optional[set],
        model: Optional[str],
        refreshed: set,
    ) -> str:
        """
        Evaluate the selection gates for ONE account. MUST be called under
        ``self._lock``.

        Returns one of:
          * ``"skip"``    -- account is unusable for this request (disabled,
                             excluded, in circuit cooldown without a probabilistic
                             retry win, or per-model exhausted with fresh data).
          * ``"refresh"`` -- a quota refresh is needed first (stale / never-checked
                             / looks-exhausted and not yet refreshed this call);
                             the caller must refresh OUTSIDE the lock and re-check.
          * ``"usable"``  -- passes every gate; safe to return.

        This is the single source of truth for the gates, shared by the legacy
        walk and the session path so the session preference can NEVER hand back
        an account that fails a gate. Mirrors the original inline order and its
        side effects (probabilistic-retry / half-open circuit logging). Pure
        read + logging; performs no selection-state mutation.
        """
        if account is None or not account.enabled:
            return "skip"
        if exclude_accounts and account.id in exclude_accounts:
            return "skip"

        # Circuit breaker: exponential backoff cooldown.
        if account.failures > 0:
            elapsed = time.time() - account.last_failure_time
            multiplier = min(
                2 ** (account.failures - 1), ACCOUNT_MAX_BACKOFF_MULTIPLIER
            )
            effective = ACCOUNT_RECOVERY_TIMEOUT * multiplier
            if elapsed < effective:
                # Probabilistic retry to avoid permanent lockout.
                if random.random() > ACCOUNT_PROBABILISTIC_RETRY_CHANCE:
                    return "skip"
                logger.info(
                    f"Probabilistic retry for cooling account {account.id}"
                )
            else:
                logger.info(
                    f"Circuit half-open for {account.id} "
                    f"(cooldown {_format_duration(effective)} elapsed)"
                )

        # Quota check. Refresh if stale/exhausted/never-checked, but the refresh
        # is an HTTP call -> defer it OUTSIDE the lock. Per-model aware: model=None
        # falls back to the per-account flag inside is_model_exhausted.
        stale = (time.time() - account.quota_checked_at) > QUOTA_CACHE_TTL
        if (
            account.is_model_exhausted(model)
            or stale
            or account.quota_checked_at == 0
        ) and account.id not in refreshed:
            return "refresh"

        if account.is_model_exhausted(model):
            return "skip"

        return "usable"

    async def _get_next_account_legacy(
        self, exclude_accounts: Optional[set] = None, model: Optional[str] = None
    ) -> Optional[Account]:
        """
        Legacy global-sticky selection (session_key absent).

        Walks the priority-ordered ring starting at the sticky current index.
        Skips accounts that are disabled, excluded (already tried this loop),
        quota-exhausted (unless cache is stale and refresh clears it), or in
        circuit-breaker cooldown (with a small probabilistic retry). Behavior is
        unchanged from the original single-method implementation.
        """
        # Account ids already refreshed in THIS call. A quota refresh is an HTTP
        # GET (UsageMonitor.fetch_quota); it MUST NOT run while holding
        # self._lock or it serializes ALL account selection/bookkeeping under
        # load (defect 1). The candidate is chosen under the lock, the lock is
        # released for the refresh await, then re-acquired to re-validate the
        # candidate against current state (another coroutine may have changed
        # it meanwhile). Refreshing each account at most once keeps the
        # re-validation rescan bounded so it cannot spin or deadlock.
        refreshed: set = set()
        start: Optional[int] = None
        i = 0

        while True:
            async with self._lock:
                if not self._order:
                    return None

                n = len(self._order)
                if start is None:
                    # Capture the sticky start once (mirrors the original single
                    # fixed-start forward walk).
                    start = self._current_index % n

                pending_refresh: Optional[Account] = None

                while i < n:
                    idx = (start + i) % n
                    account_id = self._order[idx]
                    account = self._accounts.get(account_id)

                    verdict = self._gate_check(
                        account, exclude_accounts, model, refreshed
                    )
                    if verdict == "skip":
                        i += 1
                        continue
                    if verdict == "refresh":
                        # The cursor i is intentionally NOT advanced for a
                        # deferred refresh so the SAME account is re-validated.
                        pending_refresh = account
                        break

                    # usable: make this account sticky.
                    self._current_index = idx
                    self._dirty = True
                    return account

                if pending_refresh is None:
                    return None

            # Lock released here: perform the HTTP quota refresh WITHOUT holding
            # it, then loop to re-acquire and re-validate the same account.
            refreshed.add(pending_refresh.id)
            try:
                await self._refresh_quota(pending_refresh)
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    f"Quota refresh failed for {pending_refresh.id}: {e}"
                )

    # ----------------------------------------------------------------------------
    # Per-chat sticky session assignment
    # ----------------------------------------------------------------------------

    def _evict_sessions_locked(self) -> None:
        """
        Drop expired (age > TTL) then over-cap (LRU, oldest first) session pins.
        MUST be called under ``self._lock``. Reads SESSION_STICKY_TTL/MAX live
        from config so test monkeypatching is honored. TTL/MAX <= 0 disables the
        respective bound.
        """
        now = time.time()
        ttl = _config.SESSION_STICKY_TTL
        if ttl and ttl > 0:
            expired = [
                k
                for k, (_acc, ts) in self._session_assignments.items()
                if (now - ts) > ttl
            ]
            for k in expired:
                del self._session_assignments[k]
        self._enforce_session_cap_locked()

    def _enforce_session_cap_locked(self) -> None:
        """
        Evict least-recently-used pins until the map is at/below SESSION_STICKY_MAX.
        MUST be called under ``self._lock``. Entries are LRU-ordered (move_to_end
        on every touch/insert), so popitem(last=False) removes the oldest.
        """
        cap = _config.SESSION_STICKY_MAX
        if cap and cap > 0:
            while len(self._session_assignments) > cap:
                self._session_assignments.popitem(last=False)

    def _live_session_counts_locked(self) -> Dict[str, int]:
        """
        Count live (non-expired) session pins per account_id. MUST be called
        under ``self._lock`` (and after eviction, so all remaining are live;
        the TTL filter is a defensive double-check).
        """
        now = time.time()
        ttl = _config.SESSION_STICKY_TTL
        counts: Dict[str, int] = {}
        for acc_id, ts in self._session_assignments.values():
            if ttl and ttl > 0 and (now - ts) > ttl:
                continue
            counts[acc_id] = counts.get(acc_id, 0) + 1
        return counts

    def _select_least_loaded_locked(
        self,
        exclude_accounts: Optional[set],
        model: Optional[str],
        refreshed: set,
    ) -> Tuple[Optional[Account], Optional[Account]]:
        """
        Pick the gate-passing account carrying the FEWEST live sessions. MUST be
        called under ``self._lock``.

        Returns ``(account, pending_refresh)``:
          * ``(account, None)``  -- a usable least-loaded account was found.
          * ``(None, account)``  -- a candidate needs an out-of-lock quota
            refresh before a fair decision can be made; caller refreshes it and
            re-loops. (All candidates are resolved before a usable one is
            returned, so the least-loaded choice is over fully-validated state.)
          * ``(None, None)``     -- no usable account exists.

        Tie-break: fewest live sessions, then (priority, id). Iterating
        ``self._order`` (pre-sorted by (priority, id)) with a strict-min compare
        and first-wins ties yields exactly that ordering.
        """
        counts = self._live_session_counts_locked()
        best: Optional[Account] = None
        best_count: int = -1
        pending_refresh: Optional[Account] = None
        for account_id in self._order:
            account = self._accounts.get(account_id)
            verdict = self._gate_check(account, exclude_accounts, model, refreshed)
            if verdict == "skip":
                continue
            if verdict == "refresh":
                if pending_refresh is None:
                    pending_refresh = account
                continue
            # usable
            c = counts.get(account_id, 0)
            if best is None or c < best_count:
                best = account
                best_count = c
        # Resolve every deferred refresh before committing to a least-loaded
        # pick, so the count comparison is over fully-validated candidates.
        if pending_refresh is not None:
            return None, pending_refresh
        return best, None

    async def _get_session_account(
        self,
        session_key: str,
        exclude_accounts: Optional[set],
        model: Optional[str],
    ) -> Optional[Account]:
        """
        Per-chat sticky selection.

        Reuses the session's pinned account when it still passes ALL gates
        (sticky reuse, refreshing its LRU timestamp); otherwise picks a NEW
        least-loaded account, records the pin, and returns it. Reassignment is
        LAZY: it happens here on the next call after the pinned account becomes
        unusable (per-model exhausted / circuit-open / excluded). Same
        refresh-outside-lock discipline as the legacy walk.
        """
        refreshed: set = set()

        while True:
            async with self._lock:
                if not self._order:
                    return None

                self._evict_sessions_locked()
                pending_refresh: Optional[Account] = None

                # 1. Try the existing pin (sticky reuse).
                assignment = self._session_assignments.get(session_key)
                if assignment is not None:
                    acc_id, _ts = assignment
                    account = self._accounts.get(acc_id)
                    verdict = self._gate_check(
                        account, exclude_accounts, model, refreshed
                    )
                    if verdict == "refresh":
                        pending_refresh = account
                    elif verdict == "usable":
                        # Refresh LRU timestamp and reuse.
                        self._session_assignments[session_key] = (
                            acc_id,
                            time.time(),
                        )
                        self._session_assignments.move_to_end(session_key)
                        return account
                    # verdict == "skip": fall through to reassignment below.

                # 2. No usable pin -> assign a NEW least-loaded account (unless a
                #    pin refresh is pending: resolve that first, then re-loop).
                if pending_refresh is None:
                    account, pending_refresh = self._select_least_loaded_locked(
                        exclude_accounts, model, refreshed
                    )
                    if account is not None:
                        now = time.time()
                        self._session_assignments[session_key] = (account.id, now)
                        self._session_assignments.move_to_end(session_key)
                        self._enforce_session_cap_locked()
                        logger.debug(
                            f"Session {session_key} -> account {account.id} "
                            f"(least-loaded, model={model})"
                        )
                        return account
                    if pending_refresh is None:
                        return None

            # Lock released: refresh the deferred account OUTSIDE the lock, then
            # re-loop to re-validate. ``refreshed`` is monotonically growing so
            # each account is refreshed at most once -> the loop terminates.
            refreshed.add(pending_refresh.id)
            try:
                await self._refresh_quota(pending_refresh)
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    f"Quota refresh failed for {pending_refresh.id}: {e}"
                )

    # ----------------------------------------------------------------------------
    # Reporting
    # ----------------------------------------------------------------------------

    async def report_success(self, account_id: str) -> None:
        """Record a successful request (resets failures, keeps stickiness)."""
        async with self._lock:
            account = self._accounts.get(account_id)
            if not account:
                return
            if account.failures > 0:
                account.failures = 0
            account.stats.total_requests += 1
            account.stats.successful_requests += 1
            self._dirty = True

    async def report_failure(
        self,
        account_id: str,
        error_type: ErrorType,
        status_code: int,
        reason: Optional[str],
        *,
        quota_exhausted: bool = False,
        model: Optional[str] = None,
        transient: bool = False,
    ) -> None:
        """
        Record a failed request.

        RECOVERABLE errors increment the failure count (driving circuit-breaker
        backoff). A quota_exhausted signal sets the per-model exhausted flag
        (known model) or the sticky whole-account flag (unknown/no model), then
        EARLY-RETURNS: quota exhaustion is NOT an account-level fault, so it must
        NOT engage the circuit breaker (no failures++, no escalating cooldown).
        The account stays selectable for its other model and recovers for the
        exhausted model when the quota poller sees balance back under threshold
        (_refresh_quota daily-reset recovery). Genuine RECOVERABLE faults
        (network/5xx/auth/captcha) still bench via the circuit breaker below.

        ``transient=True`` marks a brief upstream OVERLOAD (e.g. Z.AI code 1305
        "model traffic too high") that is NOT an account-level fault: it records
        the failed request for visibility but does NOT bench the account -- no
        failure increment, no escalating circuit-breaker cooldown, no quota
        exhaustion, and no sticky-index advance. The account stays immediately
        reselectable so the very next request succeeds on the sticky account
        once the global overload clears. The default (False) preserves the
        existing behavior for every current caller.
        """
        async with self._lock:
            account = self._accounts.get(account_id)
            if not account:
                return

            if transient:
                # Brief global overload: count the failed request for visibility
                # only. Do NOT bench the account in any way (no failures++, no
                # cooldown, no exhaustion, no sticky advance).
                account.stats.total_requests += 1
                account.stats.failed_requests += 1
                self._dirty = True
                logger.info(
                    f"Account {account_id} transient overload "
                    f"(status={status_code}, reason={reason}); not benched"
                )
                return

            if quota_exhausted:
                wire = map_model_id(model) if model else None
                if wire is not None and wire in _KNOWN_WIRE_MODELS:
                    # PER-MODEL exhaustion (live 1005/1308/1113 path with a known
                    # model): bench ONLY this model on this account; the account
                    # stays selectable for its other model. STICKY UNTIL THE DAILY
                    # RESET: the runtime 1005 is the authoritative "really spent"
                    # signal and OVERRIDES the (unreliable) balance number, which
                    # can still report headroom for a model that 1005s on
                    # generation. Recording a FUTURE expiry (next daily-reset
                    # boundary) means the balance poller will NOT clear it (see
                    # _refresh_quota), killing the 1005 -> re-select -> captcha ->
                    # 1005 oscillation/captcha-storm. After the expiry passes the
                    # model becomes eligible again and a fresh generation
                    # confirms. Do NOT advance the global sticky index -- selection
                    # skips this account only for the exhausted model.
                    expiry = _runtime_exhaustion_expiry(account, wire)
                    account.models_exhausted[wire] = expiry
                    logger.warning(
                        f"Account {account_id} model {wire} marked quota-exhausted "
                        f"(runtime 1005, sticky until "
                        f"{datetime.fromtimestamp(expiry, timezone.utc).isoformat()})"
                    )
                else:
                    # Whole-account exhaustion (no/unknown model): legacy behavior.
                    account.quota_exhausted = True
                    # Advance sticky index past this account.
                    if self._order:
                        cur = self._order.index(account_id) if account_id in self._order else self._current_index
                        self._current_index = (cur + 1) % len(self._order)
                    logger.warning(f"Account {account_id} marked quota-exhausted")

                # Quota exhaustion is NOT an account-level fault: it must NOT
                # engage the circuit breaker. Record the failed request for
                # stats/visibility, but do NOT increment account.failures, do
                # NOT set last_failure_time, and do NOT open the escalating
                # cooldown. The account stays selectable for its OTHER model and
                # recovers for the exhausted model once the quota poller sees
                # balance back under threshold (_refresh_quota daily-reset
                # recovery clears models_exhausted / quota_exhausted). Without
                # this early return the quota path fell through into the
                # RECOVERABLE arm below, double-penalizing a model-level quota
                # error by benching the WHOLE account for hours -- the bug this
                # fixes. (Mirrors the 1305 transient fix; quota differs only in
                # that it ALSO marks the model exhausted above.)
                account.stats.total_requests += 1
                account.stats.failed_requests += 1
                self._dirty = True
                return

            if error_type == ErrorType.RECOVERABLE:
                account.failures += 1
                account.last_failure_time = time.time()
                multiplier = min(
                    2 ** (account.failures - 1), ACCOUNT_MAX_BACKOFF_MULTIPLIER
                )
                effective = ACCOUNT_RECOVERY_TIMEOUT * multiplier
                logger.warning(
                    f"Account {account_id} failure #{account.failures}: "
                    f"status={status_code}, reason={reason}, "
                    f"cooldown={_format_duration(effective)}"
                )

            account.stats.total_requests += 1
            account.stats.failed_requests += 1
            self._dirty = True

    # ----------------------------------------------------------------------------
    # Anti-WAF pacing (global cooldown)
    # ----------------------------------------------------------------------------

    def mark_waf_block(self) -> None:
        """
        Open a short global GENERATION cooldown after an Aliyun WAF block.

        Sets ``_waf_blocked_until`` to ``now + WAF_COOLDOWN_SECONDS``. While the
        cooldown is active (see ``is_waf_cooldown_active``) the generation
        handlers fail fast with the clean ``upstream_blocked`` 429 WITHOUT
        solving a captcha or POSTing upstream, so the gateway stops hammering a
        WAF-blocked IP and gives the WAF time to clear. Time-based: it
        auto-expires, no manual reset is needed.

        Synchronous and lock-free on purpose: it is a single float write with no
        await, safe under the single-threaded asyncio loop. Quota polling, admin
        endpoints and health are NOT affected -- only the generation hot path
        consults the cooldown.
        """
        self._waf_blocked_until = time.time() + WAF_COOLDOWN_SECONDS
        # Self-heal: rotate the WARP egress IP in the background (debounced).
        # Never blocks the caller (the HTTP response path) and never raises.
        self._schedule_warp_reconnect()

    def _schedule_warp_reconnect(self) -> None:
        """
        Schedule ONE background WARP reconnect to rotate the egress IP.

        Called from mark_waf_block() when an Aliyun WAF block is detected. The
        existing WAF_COOLDOWN_SECONDS window already fast-fails generation, so we
        spend it rotating to a fresh Cloudflare egress IP: after the reconnect +
        cooldown, the next request uses the new IP and the blocked IP self-heals.

        Guarantees (so the request hot path is never harmed):
          * NON-BLOCKING: fires a background asyncio task and returns at once;
            warp_reconnect() (which may poll up to ~20s) never runs inline.
          * DEBOUNCED: a burst of N blocks schedules only ONE reconnect per
            cooldown window. ``_warp_reconnect_until`` gates re-entry; a second
            block while a reconnect is pending/running is a no-op.
          * INERT unless WARP-managed: if WARP_AUTO_MANAGE is off or the proxy is
            not the local WARP socks5, this does nothing (pure cooldown behavior).
          * BEST-EFFORT: a missing event loop or any error is swallowed/logged;
            never raises into the caller.
          * GC-SAFE: a reference to the task is held in ``_warp_reconnect_task``
            so the loop cannot garbage-collect it before it completes.
        """
        if not _config.is_warp_managed():
            return

        now = time.time()
        # Debounce: only one reconnect per cooldown window. If a reconnect is
        # already scheduled/running for this window, do nothing.
        if now < self._warp_reconnect_until:
            return
        # Also skip if a previous task is still running (extra safety on top of
        # the time gate, e.g. a reconnect that outlives its window).
        if self._warp_reconnect_task is not None and not self._warp_reconnect_task.done():
            return

        self._warp_reconnect_until = now + WAF_COOLDOWN_SECONDS

        async def _runner() -> None:
            try:
                from zai.warp_control import warp_reconnect
                ok = await warp_reconnect()
                logger.info(
                    "WARP self-heal reconnect "
                    + ("succeeded (fresh egress IP)" if ok else "did not confirm Connected")
                )
            except Exception as e:  # noqa: BLE001 - background task must never crash
                logger.warning(f"WARP self-heal reconnect errored: {type(e).__name__}")

        coro = _runner()
        try:
            self._warp_reconnect_task = asyncio.create_task(coro)
        except RuntimeError:
            # No running event loop (e.g. called from a sync context/test without
            # a loop). Close the un-scheduled coroutine so it is not left
            # 'never awaited', and reset the debounce gate so a later (in-loop)
            # call can retry.
            coro.close()
            self._warp_reconnect_until = 0.0
            logger.debug("WARP self-heal: no running event loop; reconnect skipped")

    def is_waf_cooldown_active(self) -> bool:
        """
        Return True while the post-WAF-block generation cooldown is in effect.

        ``time.time() < _waf_blocked_until``. Auto-expires once the window
        elapses (returns False), so generation resumes with no manual reset.
        """
        return time.time() < self._waf_blocked_until

    # ----------------------------------------------------------------------------
    # Admin helpers
    # ----------------------------------------------------------------------------

    async def force_switch(self, account_id: Optional[str] = None) -> Optional[str]:
        """
        Force the sticky index to a specific account (or advance to the next).

        Args:
            account_id: Target account id. If None, advance to the next account
                        in priority order.

        Returns:
            The id of the now-current account, or None if no accounts.
        """
        async with self._lock:
            if not self._order:
                return None
            if account_id and account_id in self._order:
                self._current_index = self._order.index(account_id)
            else:
                self._current_index = (self._current_index + 1) % len(self._order)
            self._dirty = True
            await self._save_state()
            self._dirty = False
            return self._order[self._current_index]

    async def reset_circuit_breakers(self) -> Dict[str, Any]:
        """
        Clear the circuit-breaker state for EVERY account (admin action).

        Resets ``failures`` -> 0 and ``last_failure_time`` -> 0.0 on every
        account, closing any open/half-open circuit and removing the escalating
        cooldown. The per-model / per-account QUOTA state (``models_exhausted``,
        ``quota_exhausted``, and the quota snapshot) is left UNTOUCHED: the true
        quota picture lives there and is driven by the balance poller, not the
        circuit breaker. So a genuinely quota-spent model stays skipped, while an
        account benched only by the (now-fixed) quota-trips-circuit bug becomes
        immediately selectable again.

        This is the operator un-stick for the accumulated bad cooldown state that
        persisted in accounts_state.json from before the quota/circuit fix. It is
        a LOCAL state edit -- no upstream calls, no quota spent.

        Returns:
            A small summary: how many accounts were cleared and which ids had a
            non-zero failure count (i.e. were actually benched).
        """
        async with self._lock:
            cleared: List[str] = []
            for account in self._accounts.values():
                if account.failures != 0 or account.last_failure_time != 0.0:
                    cleared.append(account.id)
                account.failures = 0
                account.last_failure_time = 0.0
            self._dirty = True
            await self._save_state()
            self._dirty = False
        logger.info(
            f"Admin: reset circuit breakers for {len(self._accounts)} accounts "
            f"({len(cleared)} were benched: {cleared})"
        )
        return {
            "accounts_total": len(self._accounts),
            "accounts_cleared": len(cleared),
            "cleared_ids": cleared,
        }

    def get_current_account_id(self) -> Optional[str]:
        """Return the currently sticky account id."""
        if not self._order:
            return None
        return self._order[self._current_index % len(self._order)]

    def list_accounts(self) -> List[Dict[str, Any]]:
        """
        Build an admin-facing snapshot of all accounts (no secrets).

        Returns:
            List of dicts with status, circuit state, quota and stats.
        """
        now = time.time()
        current_id = self.get_current_account_id()
        result: List[Dict[str, Any]] = []
        for account_id in self._order:
            acc = self._accounts[account_id]
            # Circuit state.
            if acc.failures == 0:
                circuit = "closed"
                cooldown_remaining = 0.0
            else:
                multiplier = min(
                    2 ** (acc.failures - 1), ACCOUNT_MAX_BACKOFF_MULTIPLIER
                )
                effective = ACCOUNT_RECOVERY_TIMEOUT * multiplier
                elapsed = now - acc.last_failure_time
                cooldown_remaining = max(0.0, effective - elapsed)
                circuit = "open" if cooldown_remaining > 0 else "half-open"

            result.append({
                "id": acc.id,
                "api_key": acc.masked_key(),
                "priority": acc.priority,
                "enabled": acc.enabled,
                "email": acc.email,
                "name": acc.name,
                "user_id": acc.user_id,
                "source": acc.source,
                "is_current": acc.id == current_id,
                "circuit_state": circuit,
                "failures": acc.failures,
                "cooldown_remaining_seconds": round(cooldown_remaining, 1),
                "quota_exhausted": acc.quota_exhausted,
                "quota": acc.quota.to_dict() if acc.quota else None,
                "quota_checked_at": acc.quota_checked_at,
                "stats": {
                    "total_requests": acc.stats.total_requests,
                    "successful_requests": acc.stats.successful_requests,
                    "failed_requests": acc.stats.failed_requests,
                },
            })
        return result

    async def add_account(
        self,
        api_key: str,
        account_id: Optional[str] = None,
        priority: int = 0,
        text_model: Optional[str] = None,
        vision_model: Optional[str] = None,
    ) -> str:
        """
        Add a new account at runtime and persist it to the credentials file.

        Args:
            api_key: Z.AI API key (required).
            account_id: Optional explicit id; derived from key hash if omitted.
            priority: Rotation priority (lower = preferred).
            text_model: Optional per-account text model (stored, not yet routed).
            vision_model: Optional per-account vision model (stored, not routed).

        Returns:
            The id of the newly created account.

        Raises:
            ValueError: If the api_key is empty or the account already exists.
        """
        api_key = (api_key or "").strip()
        if not api_key:
            raise ValueError("api_key is required")

        if not account_id:
            digest = hashlib.sha256(api_key.encode()).hexdigest()[:16]
            account_id = f"acc_{digest}"

        async with self._lock:
            if account_id in self._accounts:
                raise ValueError(f"Account already exists: {account_id}")
            # Reject duplicate keys (same key under a different id).
            for acc in self._accounts.values():
                if acc.api_key == api_key:
                    raise ValueError("An account with this api_key already exists")

            self._accounts[account_id] = Account(
                id=account_id,
                api_key=api_key,
                priority=int(priority),
                enabled=True,
            )
            self._rebuild_order()
            self._persist_credentials(text_models={account_id: text_model},
                                      vision_models={account_id: vision_model})
            self._dirty = True
            await self._save_state()
            self._dirty = False

        logger.info(f"Added account {account_id} (priority={priority})")
        return account_id

    def _persist_credentials(
        self,
        text_models: Optional[Dict[str, Optional[str]]] = None,
        vision_models: Optional[Dict[str, Optional[str]]] = None,
    ) -> None:
        """
        Write the full account list back to the credentials file (atomic).

        Preserves any previously stored text_model/vision_model values by
        reading the existing file first, then overlaying current accounts.
        """
        text_models = text_models or {}
        vision_models = vision_models or {}

        # Load existing entries to preserve extra per-account fields.
        existing: Dict[str, Dict[str, Any]] = {}
        path = Path(self._credentials_file).expanduser()
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    prev = json.load(f)
                if isinstance(prev, list):
                    for e in prev:
                        if isinstance(e, dict):
                            key = e.get("api_key") or e.get("apiKey") or ""
                            digest = (
                                hashlib.sha256(key.encode()).hexdigest()[:16]
                                if key else ""
                            )
                            eid = e.get("id") or (f"acc_{digest}" if digest else None)
                            if eid:
                                existing[eid] = e
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Could not read existing credentials: {e}")

        entries = []
        for aid in self._order:
            acc = self._accounts[aid]
            prev_entry = existing.get(aid, {})
            entry: Dict[str, Any] = {
                "id": acc.id,
                "api_key": acc.api_key,
                "priority": acc.priority,
                "enabled": acc.enabled,
            }
            # Persist ZCode account metadata when present (safe identity fields
            # + the Z.AI access token needed to keep the import self-contained).
            if acc.email:
                entry["email"] = acc.email
            if acc.name:
                entry["name"] = acc.name
            if acc.user_id:
                entry["user_id"] = acc.user_id
            if acc.source and acc.source != "manual":
                entry["source"] = acc.source
            if acc.zai_access_token:
                entry["zai_access_token"] = acc.zai_access_token
            tm = text_models.get(aid, prev_entry.get("text_model"))
            vm = vision_models.get(aid, prev_entry.get("vision_model"))
            if tm:
                entry["text_model"] = tm
            if vm:
                entry["vision_model"] = vm
            entries.append(entry)

        # Atomic write with a .bak backup of the previous credentials file.
        if path.exists():
            try:
                bak = path.with_suffix(path.suffix + ".bak")
                bak.write_bytes(path.read_bytes())
                _restrict_perms(bak)
            except Exception as e:  # noqa: BLE001 - backup is best-effort
                logger.warning(f"Could not write credentials backup: {e}")

        tmp = path.with_suffix(".json.tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(entries, f, indent=2, ensure_ascii=False)
            # Restrict the temp file BEFORE the rename so the final credentials
            # file is never momentarily world-readable.
            _restrict_perms(tmp)
            tmp.replace(path)
            _restrict_perms(path)
            logger.debug(f"Persisted {len(entries)} account(s) to credentials file")
        except Exception as e:  # noqa: BLE001
            logger.error(f"Failed to persist credentials: {e}")
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    async def register_zcode_account(
        self,
        *,
        zcode_jwt: str,
        account_id: Optional[str] = None,
        priority: Optional[int] = None,
        email: str = "",
        name: str = "",
        user_id: str = "",
        zai_access_token: str = "",
        source: str = "import",
    ) -> str:
        """
        Register (or refresh) a ZCode Coding Plan account from a decrypted JWT.

        The ZCode JWT becomes the account ``api_key`` (used as
        ``Authorization: Bearer {jwt}`` upstream). Identity metadata
        (email/name/user_id) is stored for display. If an account with the same
        JWT or the same derived/explicit id already exists, its metadata + token
        are updated in place rather than raising (re-import is idempotent).

        Args:
            zcode_jwt: The ZCode JWT (required; never logged).
            account_id: Optional explicit id. Defaults to a stable id derived
                        from the user_id (preferred) or a hash of the JWT.
            priority: Optional rotation priority. Defaults to next-highest.
            email/name/user_id: Account identity metadata (safe to display).
            zai_access_token: Z.AI OAuth access token (stored; never logged).
            source: Origin tag ("import" | "oauth").

        Returns:
            The id of the registered/updated account.

        Raises:
            ValueError: if zcode_jwt is empty.
        """
        zcode_jwt = (zcode_jwt or "").strip()
        if not zcode_jwt:
            raise ValueError("zcode_jwt is required")

        if not account_id:
            if user_id:
                account_id = f"zcode_{str(user_id)[:24]}"
            else:
                digest = hashlib.sha256(zcode_jwt.encode()).hexdigest()[:16]
                account_id = f"acc_{digest}"

        async with self._lock:
            # If the same JWT already exists under another id, update that one.
            existing_id = None
            for acc in self._accounts.values():
                if acc.api_key == zcode_jwt:
                    existing_id = acc.id
                    break
            target_id = existing_id or account_id

            if priority is None:
                if target_id in self._accounts:
                    priority = self._accounts[target_id].priority
                else:
                    priority = (
                        max((a.priority for a in self._accounts.values()), default=-1)
                        + 1
                    )

            existing_acc = self._accounts.get(target_id)
            if existing_acc is not None:
                existing_acc.api_key = zcode_jwt
                existing_acc.priority = int(priority)
                existing_acc.enabled = True
                existing_acc.email = email or existing_acc.email
                existing_acc.name = name or existing_acc.name
                existing_acc.user_id = str(user_id or existing_acc.user_id)
                existing_acc.zai_access_token = (
                    zai_access_token or existing_acc.zai_access_token
                )
                existing_acc.source = source or existing_acc.source
                # Reset quota cache so the next selection re-checks balance.
                existing_acc.quota = None
                existing_acc.quota_checked_at = 0.0
                existing_acc.quota_exhausted = False
                action = "updated"
            else:
                self._accounts[target_id] = Account(
                    id=target_id,
                    api_key=zcode_jwt,
                    priority=int(priority),
                    enabled=True,
                    email=email,
                    name=name,
                    user_id=str(user_id),
                    source=source,
                    zai_access_token=zai_access_token,
                )
                action = "added"

            self._rebuild_order()
            self._persist_credentials()
            self._dirty = True
            await self._save_state()
            self._dirty = False

        masked = email or (f"user {user_id}" if user_id else target_id)
        logger.info(
            f"ZCode account {action}: {target_id} ({masked}, source={source}, "
            f"priority={priority})"
        )
        return target_id

    @property
    def accounts(self) -> Dict[str, Account]:
        """Direct access to the account map (read-only use)."""
        return self._accounts
