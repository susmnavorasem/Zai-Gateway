# -*- coding: utf-8 -*-

"""
Unit tests for the WARP self-heal wiring on AccountManager.

When an Aliyun WAF block is detected, mark_waf_block() opens the existing
generation cooldown AND schedules ONE background WARP reconnect to rotate the
egress IP. These tests pin:

  * A burst of N rapid WAF blocks schedules only ONE reconnect (debounced) per
    cooldown window -- warp_reconnect is called once, not N times.
  * The scheduled task is kept alive (a reference is stored) so the loop does
    not GC it before it runs.
  * When WARP_AUTO_MANAGE is False, OR VPN_PROXY_URL is not a local WARP proxy,
    NO reconnect is scheduled (pure passthrough -- only the cooldown behavior).
  * mark_waf_block never blocks: it returns synchronously; the reconnect runs in
    the background.
  * The existing cooldown behavior is unchanged (still opens on a block).

Everything is mocked: warp_reconnect is replaced with a fast async stub; no real
warp-cli, no network, no generation.
"""

import asyncio
import os

import pytest

os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

import config  # noqa: E402
from zai.account_manager import AccountManager  # noqa: E402


def _mgr():
    return AccountManager("nonexistent-accounts.json", "nonexistent-state.json")


@pytest.fixture
def warp_managed(monkeypatch):
    """Make is_warp_managed() return True and stub warp_reconnect with a counter."""
    monkeypatch.setattr(config, "WARP_AUTO_MANAGE", True)
    monkeypatch.setattr(config, "VPN_PROXY_URL", "socks5://127.0.0.1:40000")
    monkeypatch.setattr(config, "WARP_PROXY_PORT", 40000)

    calls = {"n": 0}

    async def fake_reconnect():
        calls["n"] += 1
        return True

    # warp_control is imported lazily inside the runner; patch the module attr.
    import zai.warp_control as wc
    monkeypatch.setattr(wc, "warp_reconnect", fake_reconnect)
    return calls


async def test_single_block_schedules_one_reconnect(warp_managed):
    mgr = _mgr()
    mgr.mark_waf_block()
    # Cooldown opened (existing behavior preserved).
    assert mgr.is_waf_cooldown_active() is True
    # A task was scheduled and kept alive.
    assert mgr._warp_reconnect_task is not None
    await mgr._warp_reconnect_task
    assert warp_managed["n"] == 1


async def test_burst_of_blocks_debounced_to_one_reconnect(warp_managed):
    mgr = _mgr()
    # 10 rapid blocks within the same cooldown window.
    for _ in range(10):
        mgr.mark_waf_block()
    task = mgr._warp_reconnect_task
    assert task is not None
    await task
    # Only ONE reconnect ran despite 10 blocks.
    assert warp_managed["n"] == 1


async def test_reconnect_again_after_window_elapses(warp_managed):
    mgr = _mgr()
    mgr.mark_waf_block()
    await mgr._warp_reconnect_task
    assert warp_managed["n"] == 1
    # Simulate the debounce window having elapsed.
    mgr._warp_reconnect_until = 0.0
    mgr.mark_waf_block()
    await mgr._warp_reconnect_task
    assert warp_managed["n"] == 2


async def test_no_reconnect_when_auto_manage_disabled(monkeypatch):
    monkeypatch.setattr(config, "WARP_AUTO_MANAGE", False)
    monkeypatch.setattr(config, "VPN_PROXY_URL", "socks5://127.0.0.1:40000")
    monkeypatch.setattr(config, "WARP_PROXY_PORT", 40000)

    calls = {"n": 0}

    async def fake_reconnect():
        calls["n"] += 1
        return True

    import zai.warp_control as wc
    monkeypatch.setattr(wc, "warp_reconnect", fake_reconnect)

    mgr = _mgr()
    mgr.mark_waf_block()
    # Cooldown STILL opens (passthrough preserves existing behavior)...
    assert mgr.is_waf_cooldown_active() is True
    # ...but no reconnect task and no reconnect call.
    assert mgr._warp_reconnect_task is None
    await asyncio.sleep(0)
    assert calls["n"] == 0


async def test_no_reconnect_when_proxy_not_warp(monkeypatch):
    monkeypatch.setattr(config, "WARP_AUTO_MANAGE", True)
    # A non-WARP proxy (different host/port) must not trigger WARP logic.
    monkeypatch.setattr(config, "VPN_PROXY_URL", "http://10.0.0.1:8888")
    monkeypatch.setattr(config, "WARP_PROXY_PORT", 40000)

    calls = {"n": 0}

    async def fake_reconnect():
        calls["n"] += 1
        return True

    import zai.warp_control as wc
    monkeypatch.setattr(wc, "warp_reconnect", fake_reconnect)

    mgr = _mgr()
    mgr.mark_waf_block()
    assert mgr.is_waf_cooldown_active() is True
    assert mgr._warp_reconnect_task is None
    await asyncio.sleep(0)
    assert calls["n"] == 0


async def test_mark_waf_block_does_not_block_on_reconnect(warp_managed, monkeypatch):
    """mark_waf_block returns immediately even if warp_reconnect is slow."""
    import zai.warp_control as wc

    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_reconnect():
        started.set()
        await release.wait()
        return True

    monkeypatch.setattr(wc, "warp_reconnect", slow_reconnect)

    mgr = _mgr()
    mgr.mark_waf_block()  # must NOT await the slow reconnect
    # The background task exists and is running; the call already returned.
    assert mgr._warp_reconnect_task is not None
    assert not mgr._warp_reconnect_task.done()
    # Let the background task progress, then release it.
    await asyncio.wait_for(started.wait(), timeout=1.0)
    release.set()
    await mgr._warp_reconnect_task


def test_no_running_loop_is_safe(warp_managed):
    """Called without a running event loop: no crash, gate reset for retry."""
    mgr = _mgr()
    # No asyncio.run / event loop here -> asyncio.create_task raises RuntimeError,
    # which the scheduler swallows. mark_waf_block must not raise.
    mgr.mark_waf_block()
    assert mgr.is_waf_cooldown_active() is True
    # Gate was reset so a later (in-loop) call can retry.
    assert mgr._warp_reconnect_until == 0.0
    assert mgr._warp_reconnect_task is None