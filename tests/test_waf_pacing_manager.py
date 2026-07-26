# -*- coding: utf-8 -*-

"""
Unit tests for the anti-WAF global cooldown state on AccountManager.

Pins:
  * mark_waf_block() opens a cooldown -> is_waf_cooldown_active() is True.
  * The cooldown AUTO-EXPIRES (time-based): once time advances past
    WAF_COOLDOWN_SECONDS the cooldown reports inactive WITHOUT any manual reset.
  * A fresh manager has no cooldown.
  * mark_waf_block uses the configured WAF_COOLDOWN_SECONDS window.
"""

import os

os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

import time  # noqa: E402

import zai.account_manager as am  # noqa: E402
from zai.account_manager import AccountManager  # noqa: E402


def _mgr():
    # Constructor does not touch disk; we never load credentials/state here.
    return AccountManager("nonexistent-accounts.json", "nonexistent-state.json")


def test_fresh_manager_has_no_cooldown():
    mgr = _mgr()
    assert mgr.is_waf_cooldown_active() is False


def test_mark_waf_block_activates_cooldown():
    mgr = _mgr()
    mgr.mark_waf_block()
    assert mgr.is_waf_cooldown_active() is True


def test_cooldown_auto_expires_when_window_elapsed():
    mgr = _mgr()
    mgr.mark_waf_block()
    assert mgr.is_waf_cooldown_active() is True
    # Simulate the window having elapsed by pushing the deadline into the past.
    mgr._waf_blocked_until = time.time() - 1.0
    assert mgr.is_waf_cooldown_active() is False


def test_cooldown_expiry_via_monkeypatched_clock(monkeypatch):
    fake_now = {"t": 1000.0}
    monkeypatch.setattr(am, "WAF_COOLDOWN_SECONDS", 60.0)
    monkeypatch.setattr(am.time, "time", lambda: fake_now["t"])
    mgr = _mgr()
    mgr.mark_waf_block()  # deadline = 1000 + 60 = 1060
    assert mgr._waf_blocked_until == 1060.0
    # Still inside the window.
    fake_now["t"] = 1059.9
    assert mgr.is_waf_cooldown_active() is True
    # Exactly at/after the deadline -> expired (strict less-than comparison).
    fake_now["t"] = 1060.0
    assert mgr.is_waf_cooldown_active() is False
    fake_now["t"] = 1200.0
    assert mgr.is_waf_cooldown_active() is False
