# -*- coding: utf-8 -*-

"""
Unit tests for AccountManager.get_next_account concurrency behaviour (Defect 1).

The quota refresh inside selection is an HTTP GET (UsageMonitor.fetch_quota).
Previously it ran while holding ``self._lock``, serializing ALL account
selection/bookkeeping under load. The fix selects the candidate under the lock,
releases it for the refresh await, then re-acquires to re-validate.

These tests pin:
  (a) the cache-fresh path is unchanged (no refresh, same sticky pick);
  (b) the lock is NOT held during the refresh await;
  (c) a refresh that marks the candidate quota-exhausted falls through to the
      next usable account without deadlock.
"""

import asyncio
import json
import os
import time

os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

from zai.account_manager import AccountManager  # noqa: E402


def _mk_manager(tmp_path, accounts):
    creds = tmp_path / "accounts.json"
    creds.write_text(json.dumps(accounts), encoding="utf-8")
    state = tmp_path / "state.json"
    return AccountManager(str(creds), str(state))


async def _load(tmp_path):
    mgr = _mk_manager(tmp_path, [
        {"id": "a", "api_key": "k1", "priority": 0},
        {"id": "b", "api_key": "k2", "priority": 1},
    ])
    await mgr.load_credentials()
    return mgr


async def test_cache_fresh_selection_no_refresh(tmp_path):
    """(a) When quota is cache-fresh the refresh is a no-op and the sticky pick
    is identical to the original behaviour: _refresh_quota is never called."""
    mgr = await _load(tmp_path)
    now = time.time()
    for acc in mgr._accounts.values():
        acc.quota_checked_at = now      # fresh -> not stale
        acc.quota_exhausted = False

    calls = {"n": 0}

    async def _counting_refresh(account):
        calls["n"] += 1

    mgr._refresh_quota = _counting_refresh  # type: ignore

    picked = await mgr.get_next_account()
    assert picked is not None
    assert picked.id == "a"             # priority 0, sticky start
    assert calls["n"] == 0              # cache-fresh: NO refresh await at all


async def test_lock_not_held_during_refresh(tmp_path):
    """(b) The selection lock MUST be free while the (HTTP) quota refresh runs,
    so concurrent callers are not serialized behind a network call."""
    mgr = await _load(tmp_path)
    # Force a refresh for 'a' (never checked) and keep it usable afterwards.
    for acc in mgr._accounts.values():
        acc.quota_checked_at = 0.0
        acc.quota_exhausted = False

    observed = {"locked_during_refresh": None}

    async def _refresh(account):
        # The lock must NOT be held by anyone during the await.
        observed["locked_during_refresh"] = mgr._lock.locked()
        await asyncio.sleep(0)
        account.quota_checked_at = time.time()
        account.quota_exhausted = False

    mgr._refresh_quota = _refresh  # type: ignore

    picked = await mgr.get_next_account()
    assert picked is not None and picked.id == "a"
    assert observed["locked_during_refresh"] is False


async def test_concurrent_caller_proceeds_during_refresh(tmp_path):
    """(b) end-to-end: while one selection is parked in its refresh await, a
    second concurrent selection can acquire the lock and complete -- proving the
    lock is not held across the refresh (would deadlock/serialize otherwise)."""
    mgr = await _load(tmp_path)
    now = time.time()
    # 'a' needs a (slow) refresh; 'b' is cache-fresh and immediately usable.
    mgr._accounts["a"].quota_checked_at = 0.0
    mgr._accounts["a"].quota_exhausted = False
    mgr._accounts["b"].quota_checked_at = now
    mgr._accounts["b"].quota_exhausted = False

    gate = asyncio.Event()
    second_done = asyncio.Event()
    observed = {"wait_ok": None}

    async def _refresh(account):
        if account.id == "a":
            # Park here until the concurrent caller has finished its selection.
            # If the lock were held across this await (the defect), the second
            # caller could never run -> this wait would TIME OUT. The fix frees
            # the lock, so the second caller completes and sets second_done.
            try:
                await asyncio.wait_for(second_done.wait(), timeout=1.0)
                observed["wait_ok"] = True
            except asyncio.TimeoutError:
                observed["wait_ok"] = False
        account.quota_checked_at = time.time()
        account.quota_exhausted = False

    mgr._refresh_quota = _refresh  # type: ignore

    async def first():
        gate.set()
        return await mgr.get_next_account()

    async def second():
        await gate.wait()
        await asyncio.sleep(0)          # let first() reach the refresh await
        # 'b' is fresh so this needs no refresh; it must complete promptly even
        # though first() is parked mid-refresh (lock not held across the await).
        picked = await mgr.get_next_account(exclude_accounts={"a"})
        second_done.set()
        return picked

    first_res, second_res = await asyncio.gather(first(), second())
    assert second_res is not None and second_res.id == "b"
    assert first_res is not None and first_res.id == "a"
    # Strict pin: the second caller ran WHILE the first was parked mid-refresh
    # (only possible if the lock was released across the refresh await).
    assert observed["wait_ok"] is True


async def test_refresh_marks_exhausted_falls_through(tmp_path):
    """(c) If the refresh marks the chosen account quota-exhausted, selection
    falls through to the next usable account -- no deadlock, no spin."""
    mgr = await _load(tmp_path)
    # Both need a refresh; 'a' becomes exhausted, 'b' stays usable.
    for acc in mgr._accounts.values():
        acc.quota_checked_at = 0.0
        acc.quota_exhausted = False

    async def _refresh(account):
        account.quota_checked_at = time.time()
        account.quota_exhausted = (account.id == "a")

    mgr._refresh_quota = _refresh  # type: ignore

    picked = await asyncio.wait_for(mgr.get_next_account(), timeout=2.0)
    assert picked is not None
    assert picked.id == "b"             # 'a' exhausted post-refresh -> skip to 'b'


async def test_each_account_refreshed_at_most_once(tmp_path):
    """Guard against a re-validation spin: every account is refreshed at most
    once per selection call even when all are stale and become exhausted."""
    mgr = await _load(tmp_path)
    for acc in mgr._accounts.values():
        acc.quota_checked_at = 0.0
        acc.quota_exhausted = False

    refresh_counts = {}

    async def _refresh(account):
        refresh_counts[account.id] = refresh_counts.get(account.id, 0) + 1
        account.quota_checked_at = time.time()
        account.quota_exhausted = True      # everyone exhausted -> returns None

    mgr._refresh_quota = _refresh  # type: ignore

    picked = await asyncio.wait_for(mgr.get_next_account(), timeout=2.0)
    assert picked is None                   # no usable account
    assert all(v == 1 for v in refresh_counts.values()), refresh_counts
    assert set(refresh_counts) == {"a", "b"}
