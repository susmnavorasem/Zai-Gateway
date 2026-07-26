# -*- coding: utf-8 -*-

"""
Unit tests for the background quota poller (AccountManager.poll_quotas_once /
poll_quotas_periodically).

The poller proactively refreshes EVERY account's quota on a cadence so the admin
panel stays fresh and an exhausted account whose daily quota has reset is
auto-recovered (quota_exhausted cleared) without waiting for the lazy selection
walk to reach it.

These tests mock _refresh_quota / monitor.fetch_quota so NO network happens and
pin:
  (a) the poller refreshes every account SEQUENTIALLY (one at a time, never
      concurrently) and in order;
  (b) an account marked quota_exhausted=True whose mocked refresh returns low
      usage gets quota_exhausted cleared by a poll cycle (daily-reset recovery);
  (c) a fetch that raises for one account does not prevent the others from being
      refreshed and does not crash the loop;
  (d) the periodic task cancels cleanly (no exception leaked on cancel).
"""

import asyncio
import json
import os

os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

import zai.account_manager as _am  # noqa: E402
from zai.account_manager import AccountManager  # noqa: E402
from zai.usage_monitor import AccountQuota, ModelBalance  # noqa: E402


def _mk_manager(tmp_path, accounts):
    creds = tmp_path / "accounts.json"
    creds.write_text(json.dumps(accounts), encoding="utf-8")
    state = tmp_path / "state.json"
    return AccountManager(str(creds), str(state))


async def _load(tmp_path, n=3):
    accounts = [
        {"id": chr(ord("a") + i), "api_key": f"k{i}", "priority": i}
        for i in range(n)
    ]
    mgr = _mk_manager(tmp_path, accounts)
    await mgr.load_credentials()
    mgr.set_shared_client(None)
    return mgr


async def test_poll_refreshes_every_account_sequentially(tmp_path, monkeypatch):
    """(a) One poll cycle refreshes EVERY account exactly once, in order, and
    never runs two refreshes concurrently (max observed concurrency == 1)."""
    # No inter-account delay so the test is fast; sequencing is what we assert.
    monkeypatch.setattr(_am, "QUOTA_POLL_ACCOUNT_DELAY", 0.0)
    mgr = await _load(tmp_path, n=3)

    order = []
    concurrency = {"cur": 0, "max": 0}

    async def _refresh(account):
        concurrency["cur"] += 1
        concurrency["max"] = max(concurrency["max"], concurrency["cur"])
        order.append(account.id)
        await asyncio.sleep(0)  # yield: a concurrent refresh would interleave here
        concurrency["cur"] -= 1

    mgr._refresh_quota = _refresh  # type: ignore

    await mgr.poll_quotas_once()

    assert order == ["a", "b", "c"]      # every account, in priority order
    assert concurrency["max"] == 1       # strictly sequential, never concurrent


async def test_poll_clears_exhausted_on_daily_reset(tmp_path, monkeypatch):
    """(b) An account marked quota_exhausted=True whose refresh observes low
    usage (daily reset) has the flag cleared by one poll cycle -- using the real
    _refresh_quota with only monitor.fetch_quota mocked (no network)."""
    monkeypatch.setattr(_am, "QUOTA_POLL_ACCOUNT_DELAY", 0.0)
    mgr = await _load(tmp_path, n=2)

    # 'a' was previously exhausted; its quota has since reset.
    mgr._accounts["a"].quota_exhausted = True
    mgr._accounts["b"].quota_exhausted = False

    async def _fake_fetch(api_key):
        # Low usage (10%) -> below QUOTA_SWITCH_THRESHOLD -> not exhausted.
        return AccountQuota(
            ok=True,
            models=[ModelBalance(model="glm", total=1000, used=100, remaining=900)],
        )

    mgr._monitor.fetch_quota = _fake_fetch  # type: ignore

    await mgr.poll_quotas_once()

    assert mgr._accounts["a"].quota_exhausted is False   # recovered
    assert mgr._accounts["b"].quota_exhausted is False
    # Quota snapshot was populated for the panel.
    assert mgr._accounts["a"].quota is not None
    assert mgr._accounts["a"].quota.usage_pct == 10.0


async def test_poll_continues_when_one_account_fails(tmp_path, monkeypatch):
    """(c) A refresh that raises for one account does not stop the cycle: the
    other accounts are still refreshed and the call does not propagate."""
    monkeypatch.setattr(_am, "QUOTA_POLL_ACCOUNT_DELAY", 0.0)
    mgr = await _load(tmp_path, n=3)

    refreshed = []

    async def _refresh(account):
        if account.id == "b":
            raise RuntimeError("simulated network/rate-limit error")
        refreshed.append(account.id)

    mgr._refresh_quota = _refresh  # type: ignore

    # Must NOT raise despite 'b' failing.
    await mgr.poll_quotas_once()

    assert refreshed == ["a", "c"]   # 'a' and 'c' still refreshed; 'b' skipped


async def test_periodic_task_cancels_cleanly(tmp_path, monkeypatch):
    """(d) The periodic loop tears down cleanly on cancel: awaiting the
    cancelled task raises only CancelledError (no other exception leaks)."""
    # Tiny interval so the loop reaches its first sleep/iteration quickly.
    monkeypatch.setattr(_am, "QUOTA_POLL_INTERVAL", 0.01)
    # Lower the clamp floor to match so the cadence sleep stays tiny (this test
    # exercises cancel semantics, not the busy-loop guard).
    monkeypatch.setattr(_am, "_MIN_POLL_INTERVAL", 0.01)
    monkeypatch.setattr(_am, "QUOTA_POLL_ACCOUNT_DELAY", 0.0)
    mgr = await _load(tmp_path, n=2)

    cycles = {"n": 0}

    async def _refresh(account):
        cycles["n"] += 1

    mgr._refresh_quota = _refresh  # type: ignore

    task = asyncio.create_task(mgr.poll_quotas_periodically())
    # Let at least one cycle run.
    await asyncio.sleep(0.05)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    else:
        raise AssertionError("cancelled task did not raise CancelledError")

    assert task.cancelled() or task.done()
    assert cycles["n"] >= 1   # the loop actually ran before cancellation


async def test_poll_interval_clamped_to_floor_when_zero(tmp_path, monkeypatch):
    """A misconfigured QUOTA_POLL_INTERVAL=0 must NOT busy-loop: the effective
    asyncio.sleep duration is clamped to _MIN_POLL_INTERVAL. We intercept
    asyncio.sleep to capture the requested durations and assert none falls below
    the floor, then cancel the loop."""
    monkeypatch.setattr(_am, "QUOTA_POLL_INTERVAL", 0)
    monkeypatch.setattr(_am, "QUOTA_POLL_ACCOUNT_DELAY", 0.0)
    mgr = await _load(tmp_path, n=1)

    async def _refresh(account):
        pass

    mgr._refresh_quota = _refresh  # type: ignore

    real_sleep = asyncio.sleep
    requested = []

    async def _capture_sleep(delay, *args, **kwargs):
        requested.append(delay)
        # Collapse the (clamped) cadence wait so the test stays fast; the value
        # we assert on is the one the loop ASKED for, not how long we wait.
        return await real_sleep(0, *args, **kwargs)

    monkeypatch.setattr(_am.asyncio, "sleep", _capture_sleep)

    task = asyncio.create_task(mgr.poll_quotas_periodically())
    await real_sleep(0.02)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass

    # The cadence sleep is the first arg of each loop iteration. Every requested
    # cadence value must be >= the floor despite the configured interval of 0.
    assert requested, "the loop never reached its cadence sleep"
    assert all(d >= _am._MIN_POLL_INTERVAL for d in requested), requested
    assert _am._MIN_POLL_INTERVAL == 5.0


async def test_poll_persists_state_after_recovery(tmp_path, monkeypatch):
    """A poll cycle that changes quota_exhausted persists state to disk so the
    recovery survives a restart (and the dirty flag is cleared)."""
    monkeypatch.setattr(_am, "QUOTA_POLL_ACCOUNT_DELAY", 0.0)
    mgr = await _load(tmp_path, n=1)
    mgr._accounts["a"].quota_exhausted = True

    async def _fake_fetch(api_key):
        return AccountQuota(
            ok=True,
            models=[ModelBalance(model="glm", total=1000, used=50, remaining=950)],
        )

    mgr._monitor.fetch_quota = _fake_fetch  # type: ignore

    await mgr.poll_quotas_once()

    assert mgr._dirty is False   # state was flushed
    state_path = tmp_path / "state.json"
    assert state_path.exists()
    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["accounts"]["a"]["quota_exhausted"] is False
