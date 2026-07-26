# -*- coding: utf-8 -*-

"""
Unit tests for PER-MODEL quota exhaustion.

An account exhausted on one model (e.g. GLM-5.2) must STILL be usable for the
other model (GLM-5-Turbo) instead of being benched entirely. These tests pin:

  * AccountQuota.is_model_exhausted: per-model verdict + None fallbacks.
  * Account.is_model_exhausted: runtime flag, snapshot, per-account fallback.
  * get_next_account(model=...): skips an account only for the exhausted model.
  * report_failure(..., quota_exhausted=True, model=...): per-model benching.
  * daily-reset recovery clears the per-model runtime flag.
  * backward compat: model=None behaves exactly as before.
  * persistence: per-model state round-trips; old state files load fine.
"""

import json
import os
import time

os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

from config import QUOTA_SWITCH_THRESHOLD  # noqa: E402
from zai.account_manager import AccountManager, Account  # noqa: E402
from zai.usage_monitor import AccountQuota, ModelBalance  # noqa: E402


def _quota(models):
    return AccountQuota(plan="coding", models=models, ok=True)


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


# ---------------------------------------------------------------------------
# AccountQuota.is_model_exhausted
# ---------------------------------------------------------------------------

def test_quota_is_model_exhausted_mixed():
    """GLM-5.2 spent (remaining 0) + GLM-5-Turbo healthy: True for 5.2, False
    for turbo. Name normalization matches the wire id to the display name."""
    q = _quota([
        ModelBalance(model="GLM-5.2", total=1000, used=1000, remaining=0),
        ModelBalance(model="GLM-5-Turbo", total=1000, used=10, remaining=990),
    ])
    assert q.is_model_exhausted("glm-5.2", QUOTA_SWITCH_THRESHOLD) is True
    assert q.is_model_exhausted("GLM-5.2", QUOTA_SWITCH_THRESHOLD) is True
    assert q.is_model_exhausted("glm-5-turbo", QUOTA_SWITCH_THRESHOLD) is False


def test_quota_is_model_exhausted_threshold():
    """usage_pct >= threshold counts as exhausted even with remaining > 0."""
    q = _quota([ModelBalance(model="GLM-5.2", total=1000, used=960, remaining=40)])
    # 96% >= 95% threshold.
    assert q.is_model_exhausted("glm-5.2", QUOTA_SWITCH_THRESHOLD) is True


def test_quota_is_model_exhausted_empty_is_none():
    """Empty models[] -> None (caller falls back to the per-account flag)."""
    assert _quota([]).is_model_exhausted("glm-5.2", QUOTA_SWITCH_THRESHOLD) is None


def test_quota_is_model_exhausted_unknown_is_none():
    """A model not present in the balance -> None (fallback)."""
    q = _quota([ModelBalance(model="GLM-5.2", total=1000, used=0, remaining=1000)])
    assert q.is_model_exhausted("glm-5-turbo", QUOTA_SWITCH_THRESHOLD) is None


# ---------------------------------------------------------------------------
# Account.is_model_exhausted
# ---------------------------------------------------------------------------

def test_account_runtime_flag_is_per_model():
    """Runtime flag for GLM-5.2 -> True for glm-5.2, False for glm-5-turbo."""
    acc = Account(id="a", api_key="k")
    acc.models_exhausted["GLM-5.2"] = 0.0  # sticky
    assert acc.is_model_exhausted("glm-5.2") is True
    assert acc.is_model_exhausted("glm-5-turbo") is False


def test_account_model_none_uses_per_account_flag():
    """model=None -> the per-account quota_exhausted flag (legacy semantics)."""
    acc = Account(id="a", api_key="k")
    acc.quota_exhausted = True
    assert acc.is_model_exhausted(None) is True
    acc.quota_exhausted = False
    assert acc.is_model_exhausted(None) is False


def test_account_unknown_model_falls_back():
    """An unknown model with no per-model data -> per-account flag."""
    acc = Account(id="a", api_key="k")
    acc.quota_exhausted = True
    assert acc.is_model_exhausted("glm-4.6") is True


def test_account_snapshot_per_model():
    """No runtime flag: defer to the quota snapshot per model."""
    acc = Account(id="a", api_key="k")
    acc.quota = _quota([
        ModelBalance(model="GLM-5.2", total=1000, used=1000, remaining=0),
        ModelBalance(model="GLM-5-Turbo", total=1000, used=10, remaining=990),
    ])
    assert acc.is_model_exhausted("glm-5.2") is True
    assert acc.is_model_exhausted("glm-5-turbo") is False


def test_account_runtime_expiry_elapsed_is_cleared():
    """A runtime entry whose expiry has elapsed is treated as not exhausted."""
    acc = Account(id="a", api_key="k")
    acc.models_exhausted["GLM-5.2"] = time.time() - 1.0  # already expired
    assert acc.is_model_exhausted("glm-5.2") is False


def test_account_empty_models_falls_back_to_account_flag():
    """Empty models[] (whole plan spent) -> snapshot None -> per-account flag.
    An empty-models account must look exhausted for ALL models."""
    acc = Account(id="a", api_key="k")
    acc.quota = _quota([])           # ok=True, no spendable rows
    acc.quota_exhausted = True       # _refresh_quota sets this via empty branch
    assert acc.is_model_exhausted("glm-5.2") is True
    assert acc.is_model_exhausted("glm-5-turbo") is True


# ---------------------------------------------------------------------------
# get_next_account(model=...)
# ---------------------------------------------------------------------------

async def test_selection_skips_only_exhausted_model(tmp_path):
    """'a' is exhausted ONLY for GLM-5.2. get_next_account(model='glm-5-turbo')
    still returns 'a'; get_next_account(model='glm-5.2') skips it to 'b'."""
    mgr = await _load(tmp_path)
    now = time.time()
    for acc in mgr._accounts.values():
        acc.quota_checked_at = now
        acc.quota_exhausted = False
    mgr._accounts["a"].models_exhausted["GLM-5.2"] = 0.0

    picked_turbo = await mgr.get_next_account(model="glm-5-turbo")
    assert picked_turbo is not None and picked_turbo.id == "a"

    picked_52 = await mgr.get_next_account(model="glm-5.2")
    assert picked_52 is not None and picked_52.id == "b"


async def test_selection_model_none_backward_compatible(tmp_path):
    """model=None uses the per-account flag: 'a' exhausted -> skip to 'b'."""
    mgr = await _load(tmp_path)
    now = time.time()
    for acc in mgr._accounts.values():
        acc.quota_checked_at = now
        acc.quota_exhausted = False
    mgr._accounts["a"].quota_exhausted = True

    picked = await mgr.get_next_account()
    assert picked is not None and picked.id == "b"


# ---------------------------------------------------------------------------
# report_failure(..., model=...)
# ---------------------------------------------------------------------------

async def test_report_failure_per_model_benches_only_that_model(tmp_path):
    """report_failure(quota_exhausted=True, model='glm-5.2') benches 5.2 only;
    the account stays selectable for glm-5-turbo and quota_exhausted stays
    False (the whole account is NOT benched)."""
    from zai.account_errors import ErrorType
    mgr = await _load(tmp_path)
    now = time.time()
    for acc in mgr._accounts.values():
        acc.quota_checked_at = now
        acc.quota_exhausted = False

    await mgr.report_failure(
        "a", ErrorType.RECOVERABLE, 502, "1005",
        quota_exhausted=True, model="glm-5.2",
    )
    acc_a = mgr._accounts["a"]
    assert acc_a.quota_exhausted is False
    assert "GLM-5.2" in acc_a.models_exhausted
    assert acc_a.is_model_exhausted("glm-5.2") is True
    assert acc_a.is_model_exhausted("glm-5-turbo") is False


async def test_report_failure_no_model_benches_whole_account(tmp_path):
    """report_failure(quota_exhausted=True) with no model keeps legacy
    whole-account behavior (quota_exhausted=True + sticky advance)."""
    from zai.account_errors import ErrorType
    mgr = await _load(tmp_path)
    await mgr.report_failure(
        "a", ErrorType.RECOVERABLE, 429, "1308", quota_exhausted=True,
    )
    assert mgr._accounts["a"].quota_exhausted is True
    assert mgr._accounts["a"].models_exhausted == {}


async def test_report_failure_unknown_model_benches_whole_account(tmp_path):
    """An untracked model (glm-4.6) keeps whole-account behavior."""
    from zai.account_errors import ErrorType
    mgr = await _load(tmp_path)
    await mgr.report_failure(
        "a", ErrorType.RECOVERABLE, 429, "1308",
        quota_exhausted=True, model="glm-4.6",
    )
    assert mgr._accounts["a"].quota_exhausted is True
    assert mgr._accounts["a"].models_exhausted == {}


# ---------------------------------------------------------------------------
# Daily-reset recovery
# ---------------------------------------------------------------------------

async def test_daily_reset_clears_per_model_flag(tmp_path):
    """A poll showing GLM-5.2 back under threshold clears its runtime flag."""
    mgr = await _load(tmp_path)
    acc = mgr._accounts["a"]
    acc.models_exhausted["GLM-5.2"] = 0.0

    async def _fake_fetch(api_key):
        return _quota([
            ModelBalance(model="GLM-5.2", total=1000, used=100, remaining=900),
            ModelBalance(model="GLM-5-Turbo", total=1000, used=50, remaining=950),
        ])

    class _Mon:
        fetch_quota = staticmethod(_fake_fetch)

    mgr._monitor = _Mon()
    await mgr._refresh_quota(acc)
    assert "GLM-5.2" not in acc.models_exhausted
    assert acc.is_model_exhausted("glm-5.2") is False


async def test_daily_reset_keeps_still_exhausted_model(tmp_path):
    """If GLM-5.2 is still at/over threshold the runtime flag is NOT cleared."""
    mgr = await _load(tmp_path)
    acc = mgr._accounts["a"]
    acc.models_exhausted["GLM-5.2"] = 0.0

    async def _fake_fetch(api_key):
        return _quota([
            ModelBalance(model="GLM-5.2", total=1000, used=1000, remaining=0),
            ModelBalance(model="GLM-5-Turbo", total=1000, used=50, remaining=950),
        ])

    class _Mon:
        fetch_quota = staticmethod(_fake_fetch)

    mgr._monitor = _Mon()
    await mgr._refresh_quota(acc)
    assert "GLM-5.2" in acc.models_exhausted


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

async def test_per_model_state_round_trips(tmp_path):
    """models_exhausted is saved and loaded across manager instances."""
    mgr = await _load(tmp_path)
    mgr._accounts["a"].models_exhausted["GLM-5.2"] = 0.0
    await mgr._save_state()

    mgr2 = _mk_manager(tmp_path, [
        {"id": "a", "api_key": "k1", "priority": 0},
        {"id": "b", "api_key": "k2", "priority": 1},
    ])
    await mgr2.load_credentials()
    await mgr2.load_state()
    assert mgr2._accounts["a"].models_exhausted.get("GLM-5.2") == 0.0
    assert mgr2._accounts["a"].is_model_exhausted("glm-5.2") is True


async def test_old_state_without_key_loads_fine(tmp_path):
    """A pre-existing state file without models_exhausted loads with empty {}."""
    state = tmp_path / "state.json"
    state.write_text(json.dumps({
        "current_index": 0,
        "accounts": {
            "a": {"failures": 0, "last_failure_time": 0.0,
                  "quota_exhausted": False,
                  "stats": {"total_requests": 0, "successful_requests": 0,
                            "failed_requests": 0}},
        },
    }), encoding="utf-8")
    creds = tmp_path / "accounts.json"
    creds.write_text(json.dumps([{"id": "a", "api_key": "k1", "priority": 0}]),
                     encoding="utf-8")
    mgr = AccountManager(str(creds), str(state))
    await mgr.load_credentials()
    await mgr.load_state()
    assert mgr._accounts["a"].models_exhausted == {}


async def test_malformed_inner_value_does_not_crash_load(tmp_path):
    """A non-numeric inner value must NOT crash load_state: the bad entry is
    dropped while valid float entries survive (tampered/corrupted state file)."""
    state = tmp_path / "state.json"
    state.write_text(json.dumps({
        "current_index": 0,
        "accounts": {
            "a": {"failures": 0, "last_failure_time": 0.0,
                  "quota_exhausted": False,
                  "models_exhausted": {"GLM-5.2": "notanumber",
                                       "GLM-5-Turbo": 0.0},
                  "stats": {"total_requests": 0, "successful_requests": 0,
                            "failed_requests": 0}},
        },
    }), encoding="utf-8")
    creds = tmp_path / "accounts.json"
    creds.write_text(json.dumps([{"id": "a", "api_key": "k1", "priority": 0}]),
                     encoding="utf-8")
    mgr = AccountManager(str(creds), str(state))
    await mgr.load_credentials()
    await mgr.load_state()  # must not raise ValueError
    me = mgr._accounts["a"].models_exhausted
    # Bad entry dropped, valid entry preserved.
    assert "GLM-5.2" not in me
    assert me.get("GLM-5-Turbo") == 0.0


async def test_models_exhausted_wrong_type_field_loads_empty(tmp_path):
    """A wrong-typed models_exhausted field (a string) coerces to {}."""
    state = tmp_path / "state.json"
    state.write_text(json.dumps({
        "current_index": 0,
        "accounts": {
            "a": {"failures": 0, "last_failure_time": 0.0,
                  "quota_exhausted": False,
                  "models_exhausted": "garbage",
                  "stats": {"total_requests": 0, "successful_requests": 0,
                            "failed_requests": 0}},
        },
    }), encoding="utf-8")
    creds = tmp_path / "accounts.json"
    creds.write_text(json.dumps([{"id": "a", "api_key": "k1", "priority": 0}]),
                     encoding="utf-8")
    mgr = AccountManager(str(creds), str(state))
    await mgr.load_credentials()
    await mgr.load_state()
    assert mgr._accounts["a"].models_exhausted == {}
