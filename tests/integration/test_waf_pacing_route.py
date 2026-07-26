# -*- coding: utf-8 -*-

"""
Integration tests for anti-WAF pacing at the HTTP route layer
(/v1/chat/completions, zcode-plan path).

Covers:
  PART 1 (failover budget): a request sweeps all accounts (full quota
    rotation) while the *2 retry inflation stays bounded -> the per-request
    captcha-solve storm is bounded by the fleet size, never len*2.
  PART 2 (global cooldown):
    * a WAF block opens the cooldown (mark_waf_block called) and returns the
      clean upstream_blocked 429;
    * while the cooldown is active a generation request FAILS FAST with the
      clean 429 WITHOUT solving a captcha and WITHOUT entering the failover
      loop (solver untouched, get_next_account never called, no upstream POST);
    * after the cooldown expires a request proceeds normally (enters the loop);
    * admin endpoints are NOT gated by the cooldown.

Upstream is mocked at the ``generate_via_zcode_plan`` boundary (no network, no
captcha subprocess, no generation quota spent).
"""

import httpx
import pytest

import routes.openai as openai_routes
from zai.zcode_generation import ZCodeGenResult
from zai.zcode_plan import CaptchaToken


pytestmark = [pytest.mark.integration]


class _FakeSolver:
    """Records captcha solves so a test can assert the solver was NOT used."""

    def __init__(self):
        self.solves = 0
        self.invalidations = 0

    async def solve_captcha(self, *, force=False):
        self.solves += 1
        return CaptchaToken(verify_param=f"VP{self.solves}", region="rg")

    def invalidate(self):
        self.invalidations += 1


def _anthropic_ok(text="OK"):
    return {
        "id": "msg_zp_1", "type": "message", "role": "assistant",
        "model": "glm-5.2",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 5, "output_tokens": 1},
    }


# Aliyun WAF interstitial body (same shape as tests/test_waf_block.py).
_WAF_HTML_405 = (
    '<!doctype html><html lang="zh-cn"><title>405</title><body>your request '
    "has been blocked as it may cause potential threats to the server's "
    "security. errors.aliyun.com traceid: abc123</body></html>"
)


@pytest.fixture
def zcode_plan_on(monkeypatch):
    """Enable the zcode-plan generation path on the route module."""
    monkeypatch.setattr(openai_routes, "ROUTE_GENERATION_VIA_ZCODE_PLAN", True)
    yield


def _post(client, auth_headers):
    return client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={"model": "glm-5.2",
              "messages": [{"role": "user", "content": "hi"}]},
    )


def test_cooldown_fast_fails_without_captcha_or_loop(
    client, auth_headers, zcode_plan_on, monkeypatch
):
    """During an active WAF cooldown the request returns the clean 429 WITHOUT
    solving a captcha and WITHOUT entering the failover loop."""
    solver = _FakeSolver()
    client.app.state.captcha_solver = solver
    manager = client.app.state.account_manager

    # Spy: generation + account selection must NEVER be reached.
    gen_calls = {"n": 0}
    sel_calls = {"n": 0}

    async def _gen_spy(**kwargs):
        gen_calls["n"] += 1
        return ZCodeGenResult(network_error="should not be called")

    real_get_next = manager.get_next_account

    async def _sel_spy(*a, **k):
        sel_calls["n"] += 1
        return await real_get_next(*a, **k)

    monkeypatch.setattr(openai_routes, "generate_via_zcode_plan", _gen_spy)
    monkeypatch.setattr(manager, "get_next_account", _sel_spy)

    # Open the cooldown.
    manager.mark_waf_block()
    assert manager.is_waf_cooldown_active() is True

    r = _post(client, auth_headers)
    assert r.status_code == 429, r.text
    body = r.json()
    assert body["error"]["type"] == "upstream_blocked"
    assert "cooling down" in body["error"]["message"].lower()
    # Key assertions: no captcha solve, no account selection, no upstream POST.
    assert solver.solves == 0
    assert sel_calls["n"] == 0
    assert gen_calls["n"] == 0


def test_request_proceeds_after_cooldown_expires(
    client, auth_headers, zcode_plan_on, monkeypatch
):
    """Once the cooldown window has elapsed, a request enters the loop and
    succeeds normally."""
    client.app.state.captcha_solver = _FakeSolver()
    manager = client.app.state.account_manager

    gen_calls = {"n": 0}

    async def _gen_ok(**kwargs):
        gen_calls["n"] += 1
        req = httpx.Request("POST", "https://zcode.z.ai/x")
        resp = httpx.Response(200, json=_anthropic_ok("OK"), request=req)
        return ZCodeGenResult(response=resp, owner_client=None)

    monkeypatch.setattr(openai_routes, "generate_via_zcode_plan", _gen_ok)

    # Cooldown was set but has already elapsed (deadline in the past).
    manager.mark_waf_block()
    manager._waf_blocked_until = 0.0
    assert manager.is_waf_cooldown_active() is False

    r = _post(client, auth_headers)
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"] == "OK"
    assert gen_calls["n"] == 1  # entered the loop


def test_full_sweep_reaches_all_accounts_on_recoverable_errors(
    client, auth_headers, zcode_plan_on, monkeypatch
):
    """A request must be able to try EVERY account once when each fails
    recoverably (quota/1305 rotation), not be shrunk by a small
    MAX_FAILOVER_ATTEMPTS.

    With 3 accounts and MAX_FAILOVER_ATTEMPTS=2 the effective budget is
    ``min(3*2, max(3, 2)) = min(6, 3) = 3`` -> one full sweep over all 3
    accounts (this is the regression fixed here: the old
    ``min(len*2, MAX)`` formula capped this at 2 and left account 3 untried).
    """
    client.app.state.captcha_solver = _FakeSolver()

    # Floor below the fleet size: must NOT shrink the sweep below len(all_ids).
    monkeypatch.setattr(openai_routes, "MAX_FAILOVER_ATTEMPTS", 2)

    gen_calls = {"n": 0}

    async def _gen_fail(**kwargs):
        gen_calls["n"] += 1
        # Pure network failure -> recoverable -> the loop continues to next acct.
        return ZCodeGenResult(network_error="boom")

    monkeypatch.setattr(openai_routes, "generate_via_zcode_plan", _gen_fail)

    r = _post(client, auth_headers)
    # All accounts failed recoverably -> 503 after the full sweep.
    assert r.status_code == 503, r.text
    # Full sweep over all 3 accounts (the conftest fleet), NOT capped at 2.
    assert gen_calls["n"] == 3


def test_failover_inflation_bounded_by_ceiling(
    client, auth_headers, zcode_plan_on, monkeypatch
):
    """The *2 captcha-storm inflation is still bounded: the loop never does the
    full ``len(all_ids) * 2`` sweep when accounts can be retried.

    The conftest fleet has 3 accounts, but the loop excludes already-tried
    accounts via ``get_next_account(exclude_accounts=tried)``, so once all 3
    are exhausted selection returns None and the loop stops. This proves the
    attempt budget never exceeds the bounded ceiling (here 3, not 6).
    """
    client.app.state.captcha_solver = _FakeSolver()

    # A high ceiling would still not push attempts past the fleet size, because
    # tried-exclusion ends the loop once every account has been tried once.
    monkeypatch.setattr(openai_routes, "MAX_FAILOVER_ATTEMPTS", 100)

    gen_calls = {"n": 0}

    async def _gen_fail(**kwargs):
        gen_calls["n"] += 1
        return ZCodeGenResult(network_error="boom")

    monkeypatch.setattr(openai_routes, "generate_via_zcode_plan", _gen_fail)

    r = _post(client, auth_headers)
    assert r.status_code in (502, 503), r.text
    # Bounded: at most one try per distinct account (3), never len*2 (6).
    assert gen_calls["n"] == 3


def test_waf_block_marks_cooldown_and_returns_clean_429(
    client, auth_headers, zcode_plan_on, monkeypatch
):
    """A WAF block response opens the global cooldown and returns the clean
    upstream_blocked 429 (no raw HTML)."""
    client.app.state.captcha_solver = _FakeSolver()
    manager = client.app.state.account_manager
    assert manager.is_waf_cooldown_active() is False

    async def _gen_waf(**kwargs):
        req = httpx.Request("POST", "https://zcode.z.ai/x")
        resp = httpx.Response(
            405, content=_WAF_HTML_405.encode("utf-8"), request=req
        )
        return ZCodeGenResult(response=resp, owner_client=None)

    monkeypatch.setattr(openai_routes, "generate_via_zcode_plan", _gen_waf)

    r = _post(client, auth_headers)
    assert r.status_code == 429, r.text
    body = r.json()
    assert body["error"]["type"] == "upstream_blocked"
    # No raw WAF HTML page leaked to the client (the clean message itself
    # legitimately names "Aliyun WAF", so assert on HTML/traceid markers).
    low = r.text.lower()
    assert "doctype" not in low
    assert "<html" not in low
    assert "traceid" not in low
    assert "errors.aliyun.com" not in low
    # The cooldown is now active so subsequent requests back off.
    assert manager.is_waf_cooldown_active() is True


def test_admin_endpoint_not_gated_by_cooldown(
    client, auth_headers, zcode_plan_on
):
    """The cooldown gates GENERATION only -- admin/quota endpoints keep working
    (balance fetches were not WAF-blocked)."""
    manager = client.app.state.account_manager
    manager.mark_waf_block()
    assert manager.is_waf_cooldown_active() is True

    r = client.get("/admin/accounts", headers=auth_headers)
    assert r.status_code == 200, r.text
    # Health is never gated either.
    h = client.get("/health")
    assert h.status_code == 200


