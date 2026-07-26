# -*- coding: utf-8 -*-

"""
Unit tests for the transient-overload (Z.AI code 1305) isolation fix.

Root cause being guarded against: a brief GLOBAL upstream overload (business
code 1305 "model traffic too high" / "rate/concurrency limit") used to funnel
through the SAME ``report_failure`` RECOVERABLE arm as genuine account faults.
That incremented ``account.failures`` and opened an escalating circuit-breaker
cooldown (60s -> 2m -> 4m -> 8m...), benching the account and forcing aggressive
account-hopping while the sticky pointer chased the rotation. Because 1305 is a
transient service condition (NOT an account fault and NOT quota exhaustion), the
account must stay immediately reselectable so the next request succeeds on the
SAME sticky account once the overload clears.

These tests pin:
  (1) ``is_transient_overload`` classifies 1305 (and rate-limit wording) as
      transient, while genuine quota codes 1005/1308/1113 and generic
      5xx/network reasons are NOT transient.
  (2) ``report_failure(..., transient=True)`` does NOT bench the account: no
      failures++, no cooldown, no quota exhaustion, no sticky-index advance, and
      the account stays immediately reselectable.
  (3) ``report_failure(..., transient=False)`` for a real RECOVERABLE error is
      UNCHANGED (failures++ + escalating cooldown) -- regression guard.
  (4) The genuine-exhaustion path (1005/1308/1113 -> per-model bench) is
      UNCHANGED -- regression guard.
  (5) A simulated burst of 1305 on the current account does NOT bench it and
      does NOT escalate any cooldown, so the gateway recovers immediately.
"""

import json
import os
import time

os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

from zai.account_errors import (  # noqa: E402
    ErrorType,
    is_business_quota_error,
    is_transient_overload,
)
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
    # Make quota cache fresh so get_next_account never triggers an HTTP refresh.
    now = time.time()
    for acc in mgr._accounts.values():
        acc.quota_checked_at = now
        acc.quota_exhausted = False
    return mgr


# --------------------------------------------------------------------------
# (1) is_transient_overload predicate
# --------------------------------------------------------------------------

def test_transient_overload_1305_true():
    """1305 ("model traffic too high") is a transient overload."""
    assert is_transient_overload(1305, "1305") is True
    assert is_transient_overload(1305, "model traffic too high") is True


def test_transient_overload_quota_codes_false():
    """Genuine quota-exhaustion codes are NOT transient overloads (must keep
    their existing exhaustion behavior)."""
    for code in (1005, 1308, 1113):
        assert is_transient_overload(code, "exceed quota limit") is False


def test_transient_overload_quota_code_wins_over_rate_wording():
    """A genuine quota code stays non-transient even if the reason text happens
    to mention a rate limit (code takes precedence for the known quota codes)."""
    assert is_transient_overload(1005, "rate limit") is False


def test_transient_overload_generic_5xx_network_false():
    """A generic 5xx / network reason with no rate-limit marker is NOT a
    transient overload (it routes through the normal circuit breaker)."""
    assert is_transient_overload(0, "Internal Server Error") is False
    assert is_transient_overload(0, "ConnectError: connection refused") is False
    assert is_transient_overload(500, "bad gateway") is False
    assert is_transient_overload(0, None) is False
    assert is_transient_overload(0, "") is False


def test_transient_overload_rate_limit_wording_true():
    """Rate-limit reason wording (no business code, no quota marker) is
    detected as transient."""
    assert is_transient_overload(0, "rate limit") is True
    assert is_transient_overload(0, "Too Many Requests") is True
    assert is_transient_overload(0, "concurrency") is True


def test_transient_overload_quota_wording_wins_over_rate_wording():
    """When a reason text mixes rate-limit AND quota wording (e.g. "rate
    limit exceeded"), the quota marker WINS -> NOT transient. This keeps the
    genuine-exhaustion path conservative: an ambiguous "exceeded" never
    bypasses the circuit breaker."""
    assert is_transient_overload(0, "rate limit exceeded") is False
    assert is_transient_overload(0, "quota limit reached") is False


def test_transient_overload_disjoint_from_quota():
    """A code is never BOTH a transient overload and a quota error."""
    for code in (1005, 1308, 1113, 1305):
        t = is_transient_overload(code, str(code))
        q = is_business_quota_error(str(code), code)
        assert not (t and q), code


# --------------------------------------------------------------------------
# (2) report_failure(..., transient=True): no bench
# --------------------------------------------------------------------------

async def test_report_failure_transient_does_not_bench(tmp_path):
    """transient=True records the failed request but leaves failures at 0, sets
    no cooldown, no quota exhaustion, and does NOT advance the sticky index."""
    mgr = await _load(tmp_path)
    idx_before = mgr._current_index

    await mgr.report_failure(
        "a", ErrorType.RECOVERABLE, 502, "1305",
        model="glm-5.2", transient=True,
    )

    acc = mgr._accounts["a"]
    assert acc.failures == 0                       # NOT benched
    assert acc.last_failure_time == 0.0            # no cooldown set
    assert acc.quota_exhausted is False            # not exhaustion
    assert acc.models_exhausted == {}              # no per-model bench
    assert mgr._current_index == idx_before        # sticky NOT advanced
    # Stats still updated for visibility.
    assert acc.stats.total_requests == 1
    assert acc.stats.failed_requests == 1


async def test_report_failure_transient_account_immediately_reselectable(tmp_path):
    """After a transient failure on the sticky account, get_next_account returns
    that SAME account immediately (no circuit-breaker skip)."""
    mgr = await _load(tmp_path)
    # 'a' is the sticky start (priority 0).
    first = await mgr.get_next_account(model="glm-5.2")
    assert first is not None and first.id == "a"

    await mgr.report_failure(
        "a", ErrorType.RECOVERABLE, 502, "1305",
        model="glm-5.2", transient=True,
    )

    # The very next selection still lands on 'a' -- no hopping to 'b'.
    again = await mgr.get_next_account(model="glm-5.2")
    assert again is not None and again.id == "a"


# --------------------------------------------------------------------------
# (3) report_failure(..., transient=False): UNCHANGED circuit breaker
# --------------------------------------------------------------------------

async def test_report_failure_recoverable_still_benches(tmp_path):
    """A real RECOVERABLE error (transient=False, the default) still increments
    failures and sets the escalating cooldown -- behavior must be UNCHANGED."""
    mgr = await _load(tmp_path)
    t0 = time.time()

    await mgr.report_failure("a", ErrorType.RECOVERABLE, 500, "server error")

    acc = mgr._accounts["a"]
    assert acc.failures == 1
    assert acc.last_failure_time >= t0             # cooldown timestamp set
    assert acc.stats.failed_requests == 1


async def test_report_failure_recoverable_escalates(tmp_path):
    """Repeated genuine RECOVERABLE failures escalate the failure count (drives
    the exponential cooldown) -- UNCHANGED behavior."""
    mgr = await _load(tmp_path)
    for _ in range(3):
        await mgr.report_failure("a", ErrorType.RECOVERABLE, 500, "server error")
    assert mgr._accounts["a"].failures == 3


async def test_recoverable_network_error_benches_account(tmp_path):
    """A genuine network 502 (transient=False) benches the account so selection
    skips it during cooldown -- proves the breaker still works for real faults."""
    import zai.account_manager as am
    mgr = await _load(tmp_path)
    # Disable probabilistic retry so a cooling account is reliably skipped.
    orig = am.ACCOUNT_PROBABILISTIC_RETRY_CHANCE
    am.ACCOUNT_PROBABILISTIC_RETRY_CHANCE = 0.0
    try:
        await mgr.report_failure("a", ErrorType.RECOVERABLE, 502, "ConnectError")
        assert mgr._accounts["a"].failures == 1
        # 'a' is cooling -> selection falls through to 'b'.
        picked = await mgr.get_next_account(model="glm-5.2")
        assert picked is not None and picked.id == "b"
    finally:
        am.ACCOUNT_PROBABILISTIC_RETRY_CHANCE = orig


# --------------------------------------------------------------------------
# (4) Genuine exhaustion path UNCHANGED (regression guard)
# --------------------------------------------------------------------------

async def test_quota_exhaustion_per_model_unchanged(tmp_path):
    """report_failure(quota_exhausted=True, model='glm-5.2') for a 1005 still
    benches only that model on the account -- UNCHANGED."""
    mgr = await _load(tmp_path)
    await mgr.report_failure(
        "a", ErrorType.RECOVERABLE, 502, "1005",
        quota_exhausted=True, model="glm-5.2",
    )
    acc = mgr._accounts["a"]
    assert acc.is_model_exhausted("glm-5.2") is True
    assert acc.is_model_exhausted("glm-5-turbo") is False
    assert acc.quota_exhausted is False


# --------------------------------------------------------------------------
# (5) End-to-end: a burst of 1305 never benches the sticky account
# --------------------------------------------------------------------------

async def test_burst_of_1305_never_benches_sticky(tmp_path):
    """A simulated sequence of transient 1305 failures on the current account
    leaves it un-benched the whole time: failures stays 0, no cooldown, and the
    account is selected on every round -- the old 4-8m lockout is gone."""
    mgr = await _load(tmp_path)
    for _ in range(6):
        picked = await mgr.get_next_account(model="glm-5.2")
        # Always the SAME sticky account -- no hopping.
        assert picked is not None and picked.id == "a"
        await mgr.report_failure(
            "a", ErrorType.RECOVERABLE, 502, "1305",
            model="glm-5.2", transient=True,
        )
        assert mgr._accounts["a"].failures == 0
        assert mgr._accounts["a"].last_failure_time == 0.0

    # Overload clears -> the next request succeeds on the same account, which is
    # still fully closed (no residual cooldown).
    await mgr.report_success("a")
    final = await mgr.get_next_account(model="glm-5.2")
    assert final is not None and final.id == "a"
    assert mgr._accounts["a"].failures == 0