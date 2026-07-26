# -*- coding: utf-8 -*-

"""
Unit tests for PER-CHAT sticky session assignment + the runtime-1005 sticky
UPPER cap (hardening).

Per-chat sticky (get_next_account(session_key=...)):
  * Same session_key -> same account across calls while usable (sticky reuse).
  * N distinct session_keys -> N DIFFERENT accounts (least-loaded spreading).
  * Pinned account becomes per-model exhausted -> next call reassigns + remembers.
  * Pinned account circuit-open / excluded -> not returned; reassigned.
  * session_key=None -> exact legacy global behavior (regression).
  * Composition: a session pin NEVER returns a gated-out account.
  * TTL/LRU eviction: expired pins dropped; map capped at SESSION_STICKY_MAX.

Part 2 (runtime-1005 sticky upper cap):
  * A garbage far-future upstream expires_at is capped at now + 26h.
  * A normal next-reset value passes through unchanged.
  * The existing floor (now + 60s) still applies.
"""

import json
import os
import time

os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

import config as _config  # noqa: E402
from zai import account_manager as _am  # noqa: E402
from zai.account_manager import (  # noqa: E402
    AccountManager,
    Account,
    _runtime_exhaustion_expiry,
    _MIN_RUNTIME_STICKY_SECONDS,
    _MAX_RUNTIME_STICKY_SECONDS,
)
from zai.usage_monitor import AccountQuota, ModelBalance  # noqa: E402


def _mk_manager(tmp_path, accounts):
    creds = tmp_path / "accounts.json"
    creds.write_text(json.dumps(accounts), encoding="utf-8")
    state = tmp_path / "state.json"
    return AccountManager(str(creds), str(state))


async def _load(tmp_path, n=5):
    accs = [
        {"id": chr(ord("a") + i), "api_key": f"k{i}", "priority": i}
        for i in range(n)
    ]
    mgr = _mk_manager(tmp_path, accs)
    await mgr.load_credentials()
    now = time.time()
    # Make every account fresh + usable so selection never triggers an HTTP
    # quota refresh (no network in unit tests).
    for acc in mgr._accounts.values():
        acc.quota_checked_at = now
        acc.quota_exhausted = False
    return mgr


# ---------------------------------------------------------------------------
# Sticky reuse
# ---------------------------------------------------------------------------

async def test_same_session_same_account(tmp_path):
    """Same session_key returns the same account across repeated calls."""
    mgr = await _load(tmp_path)
    first = await mgr.get_next_account(model="glm-5.2", session_key="ses_1")
    assert first is not None
    for _ in range(5):
        again = await mgr.get_next_account(model="glm-5.2", session_key="ses_1")
        assert again is not None and again.id == first.id


# ---------------------------------------------------------------------------
# Least-loaded spreading
# ---------------------------------------------------------------------------

async def test_five_sessions_five_distinct_accounts(tmp_path):
    """5 distinct session_keys land on 5 DIFFERENT accounts (least-loaded)."""
    mgr = await _load(tmp_path, n=5)
    picked = []
    for i in range(5):
        acc = await mgr.get_next_account(
            model="glm-5.2", session_key=f"ses_{i}"
        )
        assert acc is not None
        picked.append(acc.id)
    assert len(set(picked)) == 5, f"expected 5 distinct, got {picked}"


async def test_sixth_session_reuses_least_loaded(tmp_path):
    """With 5 accounts and 5 pins, a 6th session lands on a 1-session account
    (every account now carries exactly one), keeping spread even."""
    mgr = await _load(tmp_path, n=5)
    for i in range(5):
        await mgr.get_next_account(model="glm-5.2", session_key=f"ses_{i}")
    acc6 = await mgr.get_next_account(model="glm-5.2", session_key="ses_5")
    assert acc6 is not None
    counts = mgr._live_session_counts_locked()
    # 6 sessions over 5 accounts: max load is 2, and only one account has 2.
    assert max(counts.values()) == 2
    assert sum(counts.values()) == 6


# ---------------------------------------------------------------------------
# Lazy reassignment on exhaustion
# ---------------------------------------------------------------------------

async def test_exhausted_pin_reassigns_and_remembers(tmp_path):
    """When the pinned account becomes per-model exhausted, the next call
    reassigns to a DIFFERENT usable account and remembers the new pin."""
    mgr = await _load(tmp_path, n=5)
    first = await mgr.get_next_account(model="glm-5.2", session_key="ses_x")
    assert first is not None

    # Bench the pinned account for GLM-5.2 only (runtime sticky).
    mgr._accounts[first.id].models_exhausted["GLM-5.2"] = 0.0

    second = await mgr.get_next_account(model="glm-5.2", session_key="ses_x")
    assert second is not None and second.id != first.id
    # New pin remembered: stays on `second` on the next call.
    third = await mgr.get_next_account(model="glm-5.2", session_key="ses_x")
    assert third is not None and third.id == second.id
    # The pinned account is still usable for the OTHER model.
    other = await mgr.get_next_account(model="glm-5-turbo", session_key="ses_y")
    assert other is not None


# ---------------------------------------------------------------------------
# Circuit-open / excluded pins are not returned
# ---------------------------------------------------------------------------

async def test_circuit_open_pin_reassigned(tmp_path, monkeypatch):
    """A pinned account whose circuit is open is not returned; reassigned."""
    # Force the probabilistic-retry roll to always SKIP a cooling account.
    monkeypatch.setattr(_am.random, "random", lambda: 0.99)
    mgr = await _load(tmp_path, n=5)
    first = await mgr.get_next_account(model="glm-5.2", session_key="ses_c")
    assert first is not None

    # Open the circuit on the pinned account (fresh failure -> active cooldown).
    pin = mgr._accounts[first.id]
    pin.failures = 5
    pin.last_failure_time = time.time()

    second = await mgr.get_next_account(model="glm-5.2", session_key="ses_c")
    assert second is not None and second.id != first.id


async def test_excluded_pin_not_returned(tmp_path):
    """exclude_accounts is respected within a request's failover sweep: the
    pinned account, if excluded, is not re-handed."""
    mgr = await _load(tmp_path, n=5)
    first = await mgr.get_next_account(model="glm-5.2", session_key="ses_e")
    assert first is not None
    second = await mgr.get_next_account(
        model="glm-5.2", session_key="ses_e", exclude_accounts={first.id}
    )
    assert second is not None and second.id != first.id


# ---------------------------------------------------------------------------
# Backward compatibility: session_key=None
# ---------------------------------------------------------------------------

async def test_session_none_is_legacy_global(tmp_path):
    """session_key=None hits the exact legacy global-sticky path: the first
    usable account by priority, and it is sticky via _current_index."""
    mgr = await _load(tmp_path, n=5)
    a = await mgr.get_next_account(model="glm-5.2")
    b = await mgr.get_next_account(model="glm-5.2")
    assert a is not None and b is not None
    # Legacy path is globally sticky on the same index -> same account.
    assert a.id == b.id == "a"
    # No session pins were created on the None path.
    assert len(mgr._session_assignments) == 0


# ---------------------------------------------------------------------------
# Composition: pin never bypasses a gate
# ---------------------------------------------------------------------------

async def test_pin_never_returns_exhausted_account(tmp_path):
    """A live pin that is per-model exhausted is never returned for that model."""
    mgr = await _load(tmp_path, n=2)
    first = await mgr.get_next_account(model="glm-5.2", session_key="ses_p")
    assert first is not None
    mgr._accounts[first.id].models_exhausted["GLM-5.2"] = 0.0
    again = await mgr.get_next_account(model="glm-5.2", session_key="ses_p")
    assert again is not None
    assert not again.is_model_exhausted("glm-5.2")


async def test_pin_none_when_all_exhausted(tmp_path):
    """When every account is exhausted for the model, the session path returns
    None (it never hands back a gated-out account)."""
    mgr = await _load(tmp_path, n=2)
    for acc in mgr._accounts.values():
        acc.models_exhausted["GLM-5.2"] = 0.0
    result = await mgr.get_next_account(model="glm-5.2", session_key="ses_q")
    assert result is None


# ---------------------------------------------------------------------------
# TTL / LRU eviction
# ---------------------------------------------------------------------------

async def test_expired_session_evicted(tmp_path, monkeypatch):
    """A pin older than SESSION_STICKY_TTL is evicted; the next call re-pins."""
    monkeypatch.setattr(_config, "SESSION_STICKY_TTL", 100.0)
    mgr = await _load(tmp_path, n=5)
    first = await mgr.get_next_account(model="glm-5.2", session_key="ses_ttl")
    assert first is not None
    # Backdate the pin beyond the TTL.
    acc_id, _ts = mgr._session_assignments["ses_ttl"]
    mgr._session_assignments["ses_ttl"] = (acc_id, time.time() - 200.0)
    # Next access evicts the expired pin (re-pins fresh).
    again = await mgr.get_next_account(model="glm-5.2", session_key="ses_ttl")
    assert again is not None
    _new_id, new_ts = mgr._session_assignments["ses_ttl"]
    assert (time.time() - new_ts) < 5.0  # freshly re-stamped


async def test_session_map_capped_lru(tmp_path, monkeypatch):
    """The session map never grows beyond SESSION_STICKY_MAX; the oldest
    (LRU) pins are evicted first."""
    monkeypatch.setattr(_config, "SESSION_STICKY_MAX", 3)
    mgr = await _load(tmp_path, n=5)
    for i in range(10):
        await mgr.get_next_account(model="glm-5.2", session_key=f"ses_{i}")
    assert len(mgr._session_assignments) <= 3
    # The most-recent keys survived; the oldest were evicted.
    assert "ses_9" in mgr._session_assignments
    assert "ses_0" not in mgr._session_assignments


# ---------------------------------------------------------------------------
# Part 2: runtime-1005 sticky UPPER cap
# ---------------------------------------------------------------------------

def _acc_with_expiry(expires_at):
    acc = Account(id="a", api_key="k")
    acc.quota = AccountQuota(
        plan="coding",
        models=[ModelBalance(model="GLM-5.2", total=1000, used=1000,
                             remaining=0, expires_at_ms=expires_at)],
        ok=True,
    )
    return acc


def test_runtime_expiry_huge_value_capped():
    """A garbage far-future upstream expires_at is capped at now + 26h."""
    now = time.time()
    huge = now + 100 * 86400  # 100 days out (seconds, < 1e12 so not ms)
    acc = _acc_with_expiry(huge)
    expiry = _runtime_exhaustion_expiry(acc, "GLM-5.2")
    assert expiry <= now + _MAX_RUNTIME_STICKY_SECONDS + 5.0
    assert expiry >= now + _MAX_RUNTIME_STICKY_SECONDS - 5.0


def test_runtime_expiry_normal_value_unchanged():
    """A normal next-reset value (well under 26h) passes through unchanged."""
    now = time.time()
    normal = now + 10 * 3600  # 10h out
    acc = _acc_with_expiry(normal)
    expiry = _runtime_exhaustion_expiry(acc, "GLM-5.2")
    assert abs(expiry - normal) < 5.0


def test_runtime_expiry_floor_still_applies():
    """An already-elapsed / near-now expires_at is floored to now + 60s."""
    now = time.time()
    past = now - 100.0
    acc = _acc_with_expiry(past)
    expiry = _runtime_exhaustion_expiry(acc, "GLM-5.2")
    assert expiry >= now + _MIN_RUNTIME_STICKY_SECONDS - 1.0
    assert expiry <= now + _MIN_RUNTIME_STICKY_SECONDS + 5.0
