# -*- coding: utf-8 -*-

"""
Unit tests for the quota-exhaustion / circuit-breaker ISOLATION fix.

Root cause being guarded against: a genuine quota-exhaustion business error
(Z.AI codes 1005 "exceed quota limit", 1308, 1113) used to set the per-model
exhausted flag (correct) AND then FALL THROUGH into the RECOVERABLE
circuit-breaker arm (wrong): it incremented ``account.failures`` and opened an
escalating cooldown (ACCOUNT_RECOVERY_TIMEOUT * 2^(failures-1)), benching the
WHOLE account for hours. Result: an account whose GLM-5.2 was spent got its
GLM-5-Turbo (with quota) benched too, and the fleet returned 502/503 "No
available accounts" despite abundant quota.

Quota exhaustion is NOT an account-level fault: it must NOT engage the circuit
breaker. The model is marked exhausted (and recovers via the quota poller), but
``failures`` / ``last_failure_time`` stay untouched so the account remains
selectable for its other model.

These tests pin:
  (1) report_failure(quota_exhausted=True, model='glm-5.2', code 1005) marks the
      model exhausted but does NOT trip the circuit breaker (failures stays 0,
      last_failure_time stays 0, circuit stays closed). Same for 1308 / 1113.
  (2) Whole-account quota exhaustion (no/unknown model) also does NOT trip the
      circuit breaker.
  (3) A genuine RECOVERABLE fault (network/5xx, quota_exhausted=False) STILL
      increments failures + sets cooldown -- regression guard.
  (4) An account with GLM-5.2 quota-exhausted is STILL selectable for
      glm-5-turbo and is NOT circuit-benched.
  (5) reset_circuit_breakers() clears failures + last_failure_time for ALL
      accounts (leaving quota state intact); a previously-benched account is
      then selectable again.
"""

import json
import os
import time

os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

from zai.account_errors import ErrorType  # noqa: E402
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
# (1) Per-model quota error does NOT trip the circuit breaker
# --------------------------------------------------------------------------

async def test_quota_1005_does_not_trip_circuit(tmp_path):
    """A 1005 per-model quota error marks the model exhausted but leaves the
    circuit breaker fully closed: failures==0, last_failure_time==0."""
    mgr = await _load(tmp_path)
    await mgr.report_failure(
        "a", ErrorType.RECOVERABLE, 502, "1005",
        quota_exhausted=True, model="glm-5.2",
    )
    acc = mgr._accounts["a"]
    # Per-model exhaustion set (correct behavior, preserved).
    assert acc.is_model_exhausted("glm-5.2") is True
    assert acc.quota_exhausted is False
    # Circuit breaker NOT engaged (the fix).
    assert acc.failures == 0
    assert acc.last_failure_time == 0.0
    # Failed request still counted for visibility.
    assert acc.stats.failed_requests == 1
    assert acc.stats.total_requests == 1


async def test_quota_1308_and_1113_do_not_trip_circuit(tmp_path):
    """1308 and 1113 (also genuine quota codes) must not bench the account."""
    mgr = await _load(tmp_path)
    for reason in ("1308", "1113"):
        await mgr.report_failure(
            "a", ErrorType.RECOVERABLE, 502, reason,
            quota_exhausted=True, model="glm-5.2",
        )
    acc = mgr._accounts["a"]
    assert acc.failures == 0
    assert acc.last_failure_time == 0.0
    assert acc.is_model_exhausted("glm-5.2") is True


async def test_repeated_quota_errors_never_escalate_cooldown(tmp_path):
    """A burst of quota errors never accumulates failures -> never opens an
    escalating cooldown. This is the exact bug: failures #4..#11 with hours-long
    cooldowns from repeated 1005s."""
    mgr = await _load(tmp_path)
    for _ in range(11):
        await mgr.report_failure(
            "a", ErrorType.RECOVERABLE, 502, "1005",
            quota_exhausted=True, model="glm-5.2",
        )
    acc = mgr._accounts["a"]
    assert acc.failures == 0
    assert acc.last_failure_time == 0.0


# --------------------------------------------------------------------------
# (2) Whole-account quota exhaustion also does NOT trip the circuit breaker
# --------------------------------------------------------------------------

async def test_whole_account_quota_does_not_trip_circuit(tmp_path):
    """A quota error with no/unknown model sets the whole-account flag (legacy)
    but still must NOT engage the circuit breaker."""
    mgr = await _load(tmp_path)
    await mgr.report_failure(
        "a", ErrorType.RECOVERABLE, 429, "1308", quota_exhausted=True,
    )
    acc = mgr._accounts["a"]
    assert acc.quota_exhausted is True
    assert acc.failures == 0
    assert acc.last_failure_time == 0.0


# --------------------------------------------------------------------------
# (3) Genuine RECOVERABLE fault STILL benches -- regression guard
# --------------------------------------------------------------------------

async def test_genuine_recoverable_still_benches(tmp_path):
    """A real RECOVERABLE error (quota_exhausted=False) still increments
    failures + sets the escalating cooldown -- behavior must be UNCHANGED."""
    mgr = await _load(tmp_path)
    t0 = time.time()
    await mgr.report_failure("a", ErrorType.RECOVERABLE, 500, "server error")
    acc = mgr._accounts["a"]
    assert acc.failures == 1
    assert acc.last_failure_time >= t0
    assert acc.stats.failed_requests == 1


async def test_genuine_recoverable_escalates(tmp_path):
    """Repeated genuine faults still escalate the failure count (drives the
    exponential cooldown) -- regression guard."""
    mgr = await _load(tmp_path)
    for _ in range(3):
        await mgr.report_failure("a", ErrorType.RECOVERABLE, 502, "ConnectError")
    assert mgr._accounts["a"].failures == 3


# --------------------------------------------------------------------------
# (4) Quota-exhausted account stays selectable for the OTHER model
# --------------------------------------------------------------------------

async def test_quota_exhausted_account_still_selectable_for_other_model(tmp_path):
    """After GLM-5.2 is quota-exhausted on 'a', 'a' must still be selectable for
    glm-5-turbo -- it is NOT circuit-benched, so the whole account is not lost.
    'b' is excluded to remove the stickiness confound and prove 'a' itself is
    selectable for turbo."""
    import zai.account_manager as am
    mgr = await _load(tmp_path)
    # Disable probabilistic retry so any (bogus) cooldown would reliably skip.
    orig = am.ACCOUNT_PROBABILISTIC_RETRY_CHANCE
    am.ACCOUNT_PROBABILISTIC_RETRY_CHANCE = 0.0
    try:
        await mgr.report_failure(
            "a", ErrorType.RECOVERABLE, 502, "1005",
            quota_exhausted=True, model="glm-5.2",
        )
        # glm-5.2 is exhausted on 'a' -> with 'b' excluded, NO account remains.
        picked_52 = await mgr.get_next_account(
            model="glm-5.2", exclude_accounts={"b"}
        )
        assert picked_52 is None
        # glm-5-turbo still has quota on 'a' and 'a' is NOT benched -> 'a' wins
        # even with 'b' excluded. Proves the account survives the quota error.
        picked_turbo = await mgr.get_next_account(
            model="glm-5-turbo", exclude_accounts={"b"}
        )
        assert picked_turbo is not None and picked_turbo.id == "a"
    finally:
        am.ACCOUNT_PROBABILISTIC_RETRY_CHANCE = orig


# --------------------------------------------------------------------------
# (5) reset_circuit_breakers() un-sticks benched accounts
# --------------------------------------------------------------------------

async def test_reset_circuit_breakers_clears_failures(tmp_path):
    """reset_circuit_breakers() clears failures + last_failure_time for all
    accounts and reports which were benched."""
    mgr = await _load(tmp_path)
    # Bench 'a' with a genuine fault (simulating accumulated bad state).
    await mgr.report_failure("a", ErrorType.RECOVERABLE, 500, "server error")
    assert mgr._accounts["a"].failures == 1

    summary = await mgr.reset_circuit_breakers()

    assert mgr._accounts["a"].failures == 0
    assert mgr._accounts["a"].last_failure_time == 0.0
    assert summary["accounts_cleared"] == 1
    assert "a" in summary["cleared_ids"]
    assert summary["accounts_total"] == 2


async def test_reset_circuit_breakers_makes_account_selectable(tmp_path):
    """A previously circuit-benched account becomes selectable after a reset.
    'b' is excluded so the assertion targets 'a' directly (no stickiness
    confound)."""
    import zai.account_manager as am
    mgr = await _load(tmp_path)
    orig = am.ACCOUNT_PROBABILISTIC_RETRY_CHANCE
    am.ACCOUNT_PROBABILISTIC_RETRY_CHANCE = 0.0
    try:
        # Bench 'a' hard. With 'b' excluded, selection finds nothing (proves 'a'
        # is benched / unusable).
        for _ in range(3):
            await mgr.report_failure("a", ErrorType.RECOVERABLE, 500, "server error")
        picked = await mgr.get_next_account(model="glm-5.2", exclude_accounts={"b"})
        assert picked is None

        await mgr.reset_circuit_breakers()
        # 'a' is now closed -> selectable again even with 'b' excluded.
        again = await mgr.get_next_account(model="glm-5.2", exclude_accounts={"b"})
        assert again is not None and again.id == "a"
    finally:
        am.ACCOUNT_PROBABILISTIC_RETRY_CHANCE = orig


async def test_reset_circuit_breakers_leaves_quota_state_intact(tmp_path):
    """reset_circuit_breakers() must NOT clear quota exhaustion: a genuinely
    spent model stays skipped after the reset."""
    mgr = await _load(tmp_path)
    await mgr.report_failure(
        "a", ErrorType.RECOVERABLE, 502, "1005",
        quota_exhausted=True, model="glm-5.2",
    )
    await mgr.reset_circuit_breakers()
    acc = mgr._accounts["a"]
    # Quota state preserved (only the circuit breaker was reset).
    assert acc.is_model_exhausted("glm-5.2") is True
    assert acc.failures == 0
