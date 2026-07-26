# -*- coding: utf-8 -*-

"""
Usage / quota monitor for ZCode "Coding Plan" accounts.

PRIMARY SOURCE (Coding Plan): the per-model balance endpoint
    GET https://zcode.z.ai/api/v1/zcode-plan/billing/balance?app_version=...
    Authorization: Bearer {zcode_jwt}

Response shape (observed):
{
  "code": 0,
  "data": {
    "balances": [
      {"show_name": "GLM-5.2", "total_units": 1000, "used_units": 120,
       "remaining_units": 880, "expires_at": 1771080000000},
      ...
    ],
    "server_time": 1770648402389
  }
}

IMPORTANT (fact #5): Z.AI rate-limits this endpoint BY IP, not by account.
Parallel polling of several accounts triggers HTTP 429. Therefore ALL balance
calls are serialized through a single module-level lock (concurrency=1), with
exponential backoff (honoring Retry-After) on 429/5xx and a short per-JWT cache.
401/403 are NOT retried (the token is invalid).

This module also retains the legacy ``parse_quota_response`` parser (for the old
monitor endpoint shape: TOKENS_LIMIT session/weekly + TIME_LIMIT) so existing
tests, fixtures, and the dashboard session/weekly/time windows keep working.
"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import httpx
from loguru import logger

from config import (
    ZCODE_BALANCE_URL,
    QUOTA_REQUEST_TIMEOUT,
    QUOTA_MAX_ATTEMPTS,
    QUOTA_BASE_BACKOFF,
    QUOTA_MAX_BACKOFF,
    QUOTA_BALANCE_CACHE_TTL,
)


def _normalize_model_name(name: str) -> str:
    """
    Canonicalize a model name for per-model comparison.

    Lowercases and strips the separators that differ between the wire id
    (``glm-5.2``/``GLM-5-Turbo``) and the balance display form
    (``GLM-5.2``/``GLM-5-Turbo``) so ``glm-5.2`` and ``GLM-5.2`` compare equal.
    Defined locally (not imported from gui/) to keep this module self-contained.
    """
    return "".join(ch for ch in (name or "").lower() if ch not in "-_ ")


@dataclass
class QuotaWindow:
    """A single legacy quota window (session, weekly, or time/web-tool)."""
    kind: str
    limit: int = 0
    used: int = 0
    remaining: int = 0
    percentage: float = 0.0
    next_reset_ms: Optional[int] = None
    raw_type: str = ""
    details: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def next_reset_epoch(self) -> Optional[float]:
        if self.next_reset_ms is None:
            return None
        return self.next_reset_ms / 1000.0

    @property
    def seconds_until_reset(self) -> Optional[float]:
        epoch = self.next_reset_epoch
        if epoch is None:
            return None
        return max(0.0, epoch - time.time())


@dataclass
class ModelBalance:
    """Per-model unit balance from the ZCode billing/balance endpoint."""
    model: str
    total: int = 0
    used: int = 0
    remaining: int = 0
    expires_at_ms: Optional[int] = None

    @property
    def usage_pct(self) -> float:
        if self.total <= 0:
            return 0.0
        return min(100.0, max(0.0, self.used / self.total * 100.0))

    @property
    def expires_at_epoch(self) -> Optional[float]:
        if self.expires_at_ms is None:
            return None
        return self.expires_at_ms / 1000.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "total": self.total,
            "used": self.used,
            "remaining": self.remaining,
            "usage_pct": round(self.usage_pct, 2),
            "expires_at_ms": self.expires_at_ms,
        }


@dataclass
class AccountQuota:
    """
    Structured quota snapshot for an account.

    Carries BOTH representations: Coding Plan per-model unit balances (``models``)
    and legacy token windows (``session``/``weekly``/``time_limit``) for the old
    monitor shape and the dashboard's existing rendering.
    """
    plan: str = "unknown"
    models: List[ModelBalance] = field(default_factory=list)
    session: Optional[QuotaWindow] = None
    weekly: Optional[QuotaWindow] = None
    time_limit: Optional[QuotaWindow] = None
    windows: List[QuotaWindow] = field(default_factory=list)
    server_time_ms: Optional[int] = None
    fetched_at: float = field(default_factory=time.time)
    ok: bool = False
    error: Optional[str] = None

    @property
    def max_token_percentage(self) -> float:
        """Highest token-usage pct across session+weekly (legacy; excludes time)."""
        pcts = []
        if self.session:
            pcts.append(self.session.percentage)
        if self.weekly:
            pcts.append(self.weekly.percentage)
        return max(pcts) if pcts else 0.0

    @property
    def usage_pct(self) -> float:
        """
        Canonical usage percentage used for quota-aware switching.

        Prefers the highest per-model usage from the Coding Plan balance source;
        falls back to the legacy token windows when no model balances exist.
        """
        if self.models:
            return max((m.usage_pct for m in self.models), default=0.0)
        return self.max_token_percentage

    def is_model_exhausted(
        self, model_name: str, threshold: float
    ) -> Optional[bool]:
        """
        Per-model exhaustion verdict from this balance snapshot.

        Normalizes ``model_name`` and the stored ``models[].model`` display
        names (lower, strip ``-_ ``) before comparing, so a wire id (``glm-5.2``)
        matches the display form (``GLM-5.2``).

        Returns:
            True  if the matched model is spent (remaining <= 0 OR
                  usage_pct >= ``threshold``).
            False if the matched model still has headroom.
            None  if there are NO model rows (``models`` empty) or the requested
                  model name is not present -> the caller falls back to the
                  per-account exhausted flag.
        """
        if not self.models:
            return None
        target = _normalize_model_name(model_name)
        if not target:
            return None
        for m in self.models:
            if _normalize_model_name(m.model) == target:
                return m.remaining <= 0 or m.usage_pct >= threshold
        return None

    @property
    def exhausted(self) -> bool:
        """
        True when a VALID Coding Plan balance envelope carried ZERO spendable
        per-model rows.

        For a coding-plan account this means the daily allotment is exhausted/
        expired until the daily reset (NOT a broken response: ``ok`` stays True,
        broken responses set ``ok=False``). Such an account must be treated as
        quota-exhausted, because ``usage_pct`` would otherwise fall back to 0.0
        (no model rows, no legacy windows) and make an exhausted account look
        healthy. Guarded to the coding plan with no legacy token windows so a
        legacy windows-only snapshot is never misread as exhausted.
        """
        return (
            self.ok
            and self.plan == "coding"
            and not self.models
            and self.session is None
            and self.weekly is None
            and self.time_limit is None
        )

    def to_dict(self) -> Dict[str, Any]:
        def win(w: Optional[QuotaWindow]) -> Optional[Dict[str, Any]]:
            if w is None:
                return None
            return {
                "kind": w.kind,
                "limit": w.limit,
                "used": w.used,
                "remaining": w.remaining,
                "percentage": w.percentage,
                "next_reset_ms": w.next_reset_ms,
                "seconds_until_reset": w.seconds_until_reset,
                "details": w.details,
            }

        return {
            "plan": self.plan,
            "ok": self.ok,
            "error": self.error,
            "exhausted": self.exhausted,
            "fetched_at": self.fetched_at,
            "server_time_ms": self.server_time_ms,
            "max_token_percentage": self.max_token_percentage,
            "usage_pct": round(self.usage_pct, 2),
            "models": [m.to_dict() for m in self.models],
            "session": win(self.session),
            "weekly": win(self.weekly),
            "time_limit": win(self.time_limit),
        }


# ==========================================================================
# Parsing: ZCode billing/balance (PRIMARY)
# ==========================================================================

def _coerce_int(value: Any) -> int:
    try:
        if value is None or value == "":
            return 0
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def parse_balance_response(payload: Dict[str, Any]) -> AccountQuota:
    """Parse the ZCode billing/balance JSON into an AccountQuota."""
    data = payload.get("data", payload) if isinstance(payload, dict) else {}
    if not isinstance(data, dict):
        data = {}
    raw_balances = data.get("balances", [])
    if not isinstance(raw_balances, list):
        raw_balances = []

    quota = AccountQuota(plan=str(data.get("level", "coding") or "coding"), ok=True)
    quota.server_time_ms = data.get("server_time")

    for item in raw_balances:
        if not isinstance(item, dict):
            continue
        total = _coerce_int(item.get("total_units"))
        used = _coerce_int(item.get("used_units"))
        remaining_raw = item.get("remaining_units")
        remaining = (
            _coerce_int(remaining_raw)
            if remaining_raw is not None
            else max(0, total - used)
        )
        quota.models.append(
            ModelBalance(
                model=str(
                    item.get("show_name")
                    or item.get("model")
                    or item.get("model_code")
                    or "model"
                ),
                total=total,
                used=used,
                remaining=remaining,
                expires_at_ms=item.get("expires_at"),
            )
        )

    return quota


# ==========================================================================
# Parsing: legacy monitor endpoint (kept for backward compatibility)
# ==========================================================================

def _classify_window(item: Dict[str, Any]) -> str:
    raw_type = (item.get("type") or "").upper()
    unit = item.get("unit")
    if raw_type == "TOKENS_LIMIT":
        if unit == 3:
            return "session"
        if unit == 6:
            return "weekly"
        number = item.get("number")
        if number == 5:
            return "session"
        if number == 7:
            return "weekly"
        return "tokens"
    if raw_type == "TIME_LIMIT":
        return "time"
    return "unknown"


def _parse_window(item: Dict[str, Any]) -> QuotaWindow:
    kind = _classify_window(item)
    try:
        percentage = float(item.get("percentage", 0) or 0)
    except (TypeError, ValueError):
        percentage = 0.0
    return QuotaWindow(
        kind=kind,
        limit=int(item.get("usage", 0) or 0),
        used=int(item.get("currentValue", 0) or 0),
        remaining=int(item.get("remaining", 0) or 0),
        percentage=percentage,
        next_reset_ms=item.get("nextResetTime"),
        raw_type=(item.get("type") or ""),
        details=item.get("usageDetails", []) or [],
    )


def parse_quota_response(payload: Dict[str, Any]) -> AccountQuota:
    """Parse the legacy monitoring JSON into an AccountQuota."""
    data = payload.get("data", payload) if isinstance(payload, dict) else {}
    limits = data.get("limits", []) if isinstance(data, dict) else []
    plan = data.get("level", "unknown") if isinstance(data, dict) else "unknown"

    quota = AccountQuota(plan=plan, ok=True)
    for item in limits:
        if not isinstance(item, dict):
            continue
        window = _parse_window(item)
        quota.windows.append(window)
        if window.kind == "session" and quota.session is None:
            quota.session = window
        elif window.kind == "weekly" and quota.weekly is None:
            quota.weekly = window
        elif window.kind == "time" and quota.time_limit is None:
            quota.time_limit = window
    return quota


# ==========================================================================
# Monitor (sequential, IP-rate-limit-aware)
# ==========================================================================

# Module-level serialization: every balance call goes through this lock so the
# gateway never fires two balance requests concurrently (fact #5).
_balance_lock = asyncio.Lock()

# Per-JWT short cache: jwt -> (fetched_at_epoch, AccountQuota).
_balance_cache: Dict[str, Tuple[float, AccountQuota]] = {}

# Hard cap on cached JWTs as a backstop against unbounded growth (defect 6):
# the cache is keyed by JWT, so a long-lived process that rotates through many
# accounts could otherwise accumulate entries that never expire by use.
_BALANCE_CACHE_MAX = 256


def _evict_stale_balance_entries(now: float) -> None:
    """Bound the module-level balance cache (defect 6).

    Drop entries whose age exceeds the TTL (they can never be returned as a
    cache hit anyway), then, as a backstop, trim oldest-first if the cache is
    still over the hard size cap. Called at the insert site so growth is bounded
    without changing the TTL read semantics.
    """
    stale = [
        key for key, (fetched_at, _quota) in _balance_cache.items()
        if (now - fetched_at) >= QUOTA_BALANCE_CACHE_TTL
    ]
    for key in stale:
        _balance_cache.pop(key, None)
    if len(_balance_cache) > _BALANCE_CACHE_MAX:
        # Oldest-first trim down to the cap.
        for key, _ in sorted(
            _balance_cache.items(), key=lambda kv: kv[1][0]
        )[: len(_balance_cache) - _BALANCE_CACHE_MAX]:
            _balance_cache.pop(key, None)


def _parse_retry_after(headers: httpx.Headers) -> Optional[float]:
    """Parse the Retry-After header (seconds form, as Z.AI sends it)."""
    value = headers.get("retry-after")
    if not value:
        return None
    try:
        seconds = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return float(seconds) if seconds > 0 else None


class UsageMonitor:
    """
    Fetches and parses ZCode quota data for an account JWT.

    All balance requests are serialized through a module-level lock and cached
    briefly per JWT.
    """

    def __init__(self, shared_client: Optional[httpx.AsyncClient] = None):
        self._shared_client = shared_client

    async def fetch_quota(self, api_key: str) -> AccountQuota:
        """
        Fetch the per-model quota balance for the given ZCode JWT.

        Sequential (concurrency=1) with exponential backoff on 429/5xx, honoring
        Retry-After, and a short per-JWT cache. 401/403 are not retried.
        """
        cached = _balance_cache.get(api_key)
        now = time.time()
        if cached and (now - cached[0]) < QUOTA_BALANCE_CACHE_TTL:
            return cached[1]

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "Accept-Language": "en-US,en",
        }

        async with _balance_lock:
            cached = _balance_cache.get(api_key)
            now = time.time()
            if cached and (now - cached[0]) < QUOTA_BALANCE_CACHE_TTL:
                return cached[1]

            quota = await self._fetch_balance_with_retry(headers)
            if quota.ok:
                insert_now = time.time()
                _evict_stale_balance_entries(insert_now)
                _balance_cache[api_key] = (insert_now, quota)
            return quota

    async def _fetch_balance_with_retry(self, headers: Dict[str, str]) -> AccountQuota:
        """Perform the balance GET with exponential backoff (caller holds lock)."""
        last_error: Optional[str] = None

        for attempt in range(1, QUOTA_MAX_ATTEMPTS + 1):
            try:
                status, resp_headers, payload = await self._get(
                    ZCODE_BALANCE_URL, headers
                )
            except (httpx.TimeoutException, httpx.RequestError) as e:
                last_error = f"{type(e).__name__}: {e}"
                logger.warning(
                    f"Balance fetch network error "
                    f"(attempt {attempt}/{QUOTA_MAX_ATTEMPTS}): {last_error}"
                )
                if attempt < QUOTA_MAX_ATTEMPTS:
                    await asyncio.sleep(self._backoff(attempt, None))
                    continue
                break

            if 200 <= status < 300:
                quota = parse_balance_response(payload or {})
                logger.debug(
                    f"Balance fetched: plan={quota.plan}, "
                    f"models={len(quota.models)}, usage_pct={quota.usage_pct:.1f}%"
                )
                return quota

            if status in (401, 403):
                return AccountQuota(ok=False, error=f"HTTP {status}")

            if status == 429 or 500 <= status < 600:
                last_error = f"HTTP {status}"
                if attempt < QUOTA_MAX_ATTEMPTS:
                    retry_after = _parse_retry_after(resp_headers)
                    await asyncio.sleep(self._backoff(attempt, retry_after))
                    continue
                break

            return AccountQuota(ok=False, error=f"HTTP {status}")

        return AccountQuota(ok=False, error=last_error or "Unknown quota error")

    @staticmethod
    def _backoff(attempt: int, retry_after: Optional[float]) -> float:
        """Backoff: Retry-After (capped) else exponential (1.5->3->6, cap 15)."""
        exp = min(QUOTA_MAX_BACKOFF, QUOTA_BASE_BACKOFF * (2 ** (attempt - 1)))
        if retry_after is not None:
            return min(retry_after, QUOTA_MAX_BACKOFF)
        return exp

    async def _get(
        self, url: str, headers: Dict[str, str]
    ) -> Tuple[int, httpx.Headers, Optional[Dict[str, Any]]]:
        """GET and return (status, headers, json-or-None) without raising on status."""
        if self._shared_client is not None:
            resp = await self._shared_client.get(
                url, headers=headers, timeout=QUOTA_REQUEST_TIMEOUT
            )
        else:
            async with httpx.AsyncClient(timeout=QUOTA_REQUEST_TIMEOUT) as client:
                resp = await client.get(url, headers=headers)
        try:
            payload = resp.json()
        except Exception:  # noqa: BLE001
            payload = None
        return resp.status_code, resp.headers, payload
