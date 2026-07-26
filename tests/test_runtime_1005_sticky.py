# -*- coding: utf-8 -*-

"""
Unit tests for RUNTIME-1005 STICKY per-model exhaustion (the oscillation fix).

THE BUG (proven from logs): a model's generation returns business code 1005
"exceed quota limit" (the model is REALLY spent), yet the ZCode balance endpoint
still reports that model with headroom (e.g. GLM-5.2 40% used / 1.7M remaining).
The balance number is UNRELIABLE -- it disagrees with the live generation result.
That mismatch drove an oscillation:

  1005 -> report_failure marks the model exhausted (sticky 0.0) -> the balance
  poller (_refresh_quota) sees "balance looks fine" and CLEARS the flag -> the
  next request re-selects the SAME account for that model -> solves a fresh
  captcha -> POSTs -> 1005 again -> ... a captcha storm that also trips the WAF.

THE FIX: a runtime 1005 records a FUTURE expiry at the next daily-reset boundary
instead of the clearable 0.0 sentinel. is_model_exhausted already treats a future
timestamp as exhausted; _refresh_quota now refuses to clear a still-future
(runtime-sticky) entry no matter what the balance says. After the daily reset the
entry expires and the model becomes eligible again (a fresh generation confirms).

These tests mock the balance monitor (NO network / NO generation).
"""

import json
import os
import time

os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

from zai.account_errors import ErrorType  # noqa: E402
from zai.account_manager import (  # noqa: E402
    Account,
    AccountManager,
    _next_zcode_reset_epoch,
    _normalize_balance_expiry,
    _runtime_exhaustion_expiry,
    _MIN_RUNTIME_STICKY_SECONDS,
)
from zai.usage_monitor import AccountQuota, ModelBalance  # noqa: E402


def _quota(models):
    return AccountQuota(plan="coding", models=models, ok=True)


def _mk_manager(tmp_path, accounts):
    creds = tmp_path / "accounts.json"
    creds.write_text(json.dumps(accounts), encoding="utf-8")
    state = tmp_path / "state.json"
    return AccountManager(str(creds), str(state))


async def _load(tmp_path, n=2):
    accounts = [
        {"id": chr(ord("a") + i), "api_key": f"k{i}", "priority": i}
        for i in range(n)
    ]
    mgr = _mk_manager(tmp_path, accounts)
    await mgr.load_credentials()
    return mgr


def _mon(fetch):
    class _Mon:
        fetch_quota = staticmethod(fetch)
    return _Mon()


# Daily-reset boundary helpers ------------------------------------------------

def test_next_zcode_reset_is_future_beijing_midnight():
    """The boundary is strictly in the future and lands on a Beijing-midnight
    instant (UTC seconds % 86400 == 16:00 UTC == 00:00 UTC+8)."""
    now = time.time()
    nxt = _next_zcode_reset_epoch(now)
    assert nxt > now
    assert int(nxt) % 86400 == 57600
    assert nxt - now <= 86400 + 1


def test_normalize_balance_expiry_seconds_and_ms():
    """Live ZCode sends epoch SECONDS (10 digits); field is named _ms. A true-ms
    value (>= 1e12) is divided by 1000; seconds pass through; junk -> None."""
    assert _normalize_balance_expiry(1782489599) == 1782489599.0
    assert _normalize_balance_expiry(1782489599000) == 1782489599.0
    assert _normalize_balance_expiry(None) is None
    assert _normalize_balance_expiry("garbage") is None
    assert _normalize_balance_expiry(0) is None
    assert _normalize_balance_expiry(-5) is None


def test_runtime_exhaustion_expiry_prefers_balance_then_floor():
    """Prefers the model's own balance expires_at; falls back to the computed
    boundary; never returns a value within the min-sticky floor of now."""
    now = time.time()
    acc = Account(id="a", api_key="k")
    exp_fallback = _runtime_exhaustion_expiry(acc, "GLM-5.2")
    assert exp_fallback > now

    future = int(now) + 5000
    acc.quota = _quota([
        ModelBalance(model="GLM-5.2", total=10, used=4, remaining=6,
                     expires_at_ms=future),
    ])
    exp_balance = _runtime_exhaustion_expiry(acc, "GLM-5.2")
    assert abs(exp_balance - future) < 1.0

    acc.quota = _quota([
        ModelBalance(model="GLM-5.2", total=10, used=4, remaining=6,
                     expires_at_ms=int(now) - 100),
    ])
    exp_floored = _runtime_exhaustion_expiry(acc, "GLM-5.2")
    assert exp_floored >= now + _MIN_RUNTIME_STICKY_SECONDS - 1.0


# report_failure: runtime 1005 -> FUTURE expiry (not 0.0) ---------------------

async def test_report_failure_1005_sets_future_expiry(tmp_path):
    """report_failure(quota_exhausted=True, model='glm-5.2') from a runtime 1005
    records a FUTURE expiry (next daily reset), NOT the clearable 0.0 sentinel,
    and does not bench the whole account or its other model."""
    mgr = await _load(tmp_path)
    acc = mgr._accounts["a"]
    acc.quota = _quota([
        ModelBalance(model="GLM-5.2", total=3000000, used=1208796,
                     remaining=1791204, expires_at_ms=1782489599),
        ModelBalance(model="GLM-5-Turbo", total=2000000, used=10,
                     remaining=1999990, expires_at_ms=1782489599),
    ])

    before = time.time()
    await mgr.report_failure(
        "a", ErrorType.RECOVERABLE, 502, "1005",
        quota_exhausted=True, model="glm-5.2",
    )

    until = acc.models_exhausted.get("GLM-5.2")
    assert until is not None
    assert until > before
    assert until != 0.0
    assert acc.quota_exhausted is False
    assert acc.failures == 0
    assert acc.is_model_exhausted("glm-5.2") is True
    assert acc.is_model_exhausted("glm-5-turbo") is False


# poller does NOT clear a still-future runtime-sticky entry -------------------

async def test_poller_does_not_clear_runtime_sticky_with_healthy_balance(tmp_path):
    """THE FIX: a runtime-1005 sticky entry (future expiry) is NOT cleared by a
    refresh whose balance reports that exact model UNDER threshold with
    remaining>0. The runtime 1005 overrides the unreliable balance signal."""
    mgr = await _load(tmp_path)
    acc = mgr._accounts["a"]
    acc.models_exhausted["GLM-5.2"] = time.time() + 3600.0

    async def _fake_fetch(api_key):
        return _quota([
            ModelBalance(model="GLM-5.2", total=3000000, used=1208796,
                         remaining=1791204, expires_at_ms=1782489599),
            ModelBalance(model="GLM-5-Turbo", total=2000000, used=50,
                         remaining=1999950, expires_at_ms=1782489599),
        ])

    mgr._monitor = _mon(_fake_fetch)
    await mgr._refresh_quota(acc)

    assert "GLM-5.2" in acc.models_exhausted
    assert acc.is_model_exhausted("glm-5.2") is True
    assert acc.is_model_exhausted("glm-5-turbo") is False


async def test_poller_clears_runtime_sticky_after_expiry(tmp_path):
    """After the daily-reset boundary passes, the runtime entry is eligible: a
    refresh with recovered balance clears it and the model is selectable again."""
    mgr = await _load(tmp_path)
    acc = mgr._accounts["a"]
    acc.models_exhausted["GLM-5.2"] = time.time() - 10.0
    assert acc.is_model_exhausted("glm-5.2") is False

    async def _fake_fetch(api_key):
        return _quota([
            ModelBalance(model="GLM-5.2", total=3000000, used=100,
                         remaining=2999900, expires_at_ms=1782489599),
        ])

    mgr._monitor = _mon(_fake_fetch)
    await mgr._refresh_quota(acc)

    assert "GLM-5.2" not in acc.models_exhausted
    assert acc.is_model_exhausted("glm-5.2") is False


# regression: balance-derived exhaustion stays clearable ----------------------

async def test_legacy_sentinel_still_clearable_by_balance(tmp_path):
    """REGRESSION GUARD: a LEGACY sticky sentinel (0.0) is STILL cleared by the
    poller when balance drops. Only runtime-1005 FUTURE entries are protected."""
    mgr = await _load(tmp_path)
    acc = mgr._accounts["a"]
    acc.models_exhausted["GLM-5.2"] = 0.0

    async def _fake_fetch(api_key):
        return _quota([
            ModelBalance(model="GLM-5.2", total=3000000, used=100,
                         remaining=2999900, expires_at_ms=1782489599),
        ])

    mgr._monitor = _mon(_fake_fetch)
    await mgr._refresh_quota(acc)

    assert "GLM-5.2" not in acc.models_exhausted
    assert acc.is_model_exhausted("glm-5.2") is False


async def test_balance_exhaustion_recovers_when_balance_drops(tmp_path):
    """A purely balance-derived per-account exhaustion (usage >= threshold, no
    runtime 1005) recovers when balance drops below threshold -- unchanged."""
    mgr = await _load(tmp_path)
    acc = mgr._accounts["a"]
    acc.quota_exhausted = True

    async def _fake_fetch(api_key):
        return _quota([
            ModelBalance(model="GLM-5.2", total=1000, used=100, remaining=900),
        ])

    mgr._monitor = _mon(_fake_fetch)
    await mgr._refresh_quota(acc)

    assert acc.quota_exhausted is False


# get_next_account fast-fail (no captcha) once exhausted fleet-wide -----------

async def test_selection_fast_fails_when_all_sticky_exhausted(tmp_path):
    """With every account's GLM-5.2 runtime-sticky exhausted, a glm-5.2 request
    fast-fails (get_next_account returns None) -- the route raises 503 BEFORE any
    captcha solve. The other model stays selectable on the same accounts."""
    mgr = await _load(tmp_path, n=3)
    now = time.time()
    future = now + 3600.0
    for acc in mgr._accounts.values():
        acc.quota_checked_at = now
        acc.quota_exhausted = False
        acc.models_exhausted["GLM-5.2"] = future

    picked_52 = await mgr.get_next_account(model="glm-5.2")
    assert picked_52 is None

    picked_turbo = await mgr.get_next_account(model="glm-5-turbo")
    assert picked_turbo is not None
    assert picked_turbo.id == "a"


async def test_selection_skips_sticky_account_to_next(tmp_path):
    """Only 'a' is sticky-exhausted for glm-5.2 -> selection skips to 'b' for
    glm-5.2 but still returns 'a' for glm-5-turbo."""
    mgr = await _load(tmp_path, n=2)
    now = time.time()
    for acc in mgr._accounts.values():
        acc.quota_checked_at = now
        acc.quota_exhausted = False
    mgr._accounts["a"].models_exhausted["GLM-5.2"] = now + 3600.0

    # Check turbo FIRST: 'a' is NOT exhausted for turbo, so it is returned.
    # (Selecting for glm-5.2 first would advance the sticky index to 'b', which
    # is correct sequential-sticky behavior but would mask the per-model point.)
    picked_turbo = await mgr.get_next_account(model="glm-5-turbo")
    assert picked_turbo is not None and picked_turbo.id == "a"

    # glm-5.2 on 'a' is sticky-exhausted -> selection skips it to 'b'.
    picked_52 = await mgr.get_next_account(model="glm-5.2")
    assert picked_52 is not None and picked_52.id == "b"


async def test_runtime_sticky_round_trips_through_state(tmp_path):
    """A future runtime-sticky expiry persists across a save/load cycle and is
    still honored as exhausted after reload (survives a gateway restart)."""
    mgr = await _load(tmp_path, n=2)
    future = time.time() + 3600.0
    mgr._accounts["a"].models_exhausted["GLM-5.2"] = future
    await mgr._save_state()

    mgr2 = _mk_manager(tmp_path, [
        {"id": "a", "api_key": "k0", "priority": 0},
        {"id": "b", "api_key": "k1", "priority": 1},
    ])
    await mgr2.load_credentials()
    await mgr2.load_state()
    restored = mgr2._accounts["a"].models_exhausted.get("GLM-5.2")
    assert restored is not None and abs(restored - future) < 1.0
    assert mgr2._accounts["a"].is_model_exhausted("glm-5.2") is True
