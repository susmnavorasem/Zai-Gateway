# -*- coding: utf-8 -*-
"""
Unit tests for the ZCode auth + quota backend:

  A. enc:v1 (AES-256-GCM) credential decrypt + account extraction.
  B. billing/balance parsing + usage_pct.
  C. balance fetch: sequential retry/backoff (429 -> 200), no-retry on 401/403.
  D. CLI OAuth flow: init parsing + poll-to-ready persist callback.
  E. >95% auto-switch driven by per-model balance usage_pct.

No real network or real sleeps: HTTP is mocked, backoff is zeroed, and the
import-path test runs against the REAL local credentials.json WITHOUT printing
any decrypted token value.
"""
import asyncio
import base64
import hashlib
import json
import os
import time

import httpx
import pytest

os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

import config
import zai.usage_monitor as um
from zai.usage_monitor import (
    UsageMonitor,
    parse_balance_response,
)
from zai.zcode_credentials import (
    decrypt_credentials,
    extract_account_from_credentials,
    parse_user_info,
    read_zcode_credentials,
    FIELD_JWT,
    FIELD_ACCESS_TOKEN,
    FIELD_USER_INFO,
)
from zai.zcode_connect import ZCodeOAuthManager, STATUS_COMPLETED, STATUS_FAILED
from zai.account_manager import AccountManager


# ==========================================================================
# A. enc:v1 decrypt
# ==========================================================================

def _aesgcm_encrypt(plaintext, secret):
    """Encrypt like the ZCode store: enc:v1:b64url(iv).b64url(tag).b64url(ct)."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    key = hashlib.sha256(secret.encode()).digest()
    iv = b"\x00" * 12
    out = AESGCM(key).encrypt(iv, plaintext.encode(), None)
    ct, tag = out[:-16], out[-16:]

    def b64u(b):
        return base64.urlsafe_b64encode(b).decode().rstrip("=")

    return "enc:v1:" + b64u(iv) + "." + b64u(tag) + "." + b64u(ct)


def test_decrypt_roundtrip_with_explicit_secret():
    secret = "unit-test-secret"
    env = {"ZCODE_CREDENTIAL_SECRET": secret}
    raw = {
        FIELD_JWT: _aesgcm_encrypt("zcode.jwt.value", secret),
        FIELD_ACCESS_TOKEN: _aesgcm_encrypt("zai.access.value", secret),
        FIELD_USER_INFO: _aesgcm_encrypt(
            json.dumps({"user_id": "u1", "email": "a@b.co", "name": "Tester"}),
            secret,
        ),
        "oauth:active_provider": _aesgcm_encrypt("zai", secret),
    }
    dec = decrypt_credentials(raw, env=env)
    assert dec[FIELD_JWT] == "zcode.jwt.value"
    assert dec[FIELD_ACCESS_TOKEN] == "zai.access.value"

    acct = extract_account_from_credentials(dec)
    assert acct["zcode_jwt"] == "zcode.jwt.value"
    assert acct["zai_access_token"] == "zai.access.value"
    assert acct["user_info"] == {"user_id": "u1", "email": "a@b.co", "name": "Tester"}


def test_decrypt_wrong_secret_raises():
    raw = {FIELD_JWT: _aesgcm_encrypt("x", "right")}
    with pytest.raises(ValueError):
        decrypt_credentials(raw, env={"ZCODE_CREDENTIAL_SECRET": "wrong"})


def test_extract_requires_jwt():
    with pytest.raises(ValueError):
        extract_account_from_credentials({"oauth:active_provider": "zai"})


def test_parse_user_info_tolerates_garbage():
    assert parse_user_info(None) == {"user_id": "", "email": "", "name": ""}
    assert parse_user_info("not-json") == {"user_id": "", "email": "", "name": ""}


def test_import_real_local_credentials_no_token_leak():
    """
    Import-path smoke test against the REAL ZCode store, if present.

    Asserts structure only; NEVER prints or asserts on raw token values.
    """
    path = config.ZCODE_CREDENTIALS_PATH
    if not os.path.exists(path):
        pytest.skip("local ZCode credentials.json not present")
    dec = read_zcode_credentials(path)
    try:
        acct = extract_account_from_credentials(dec)
    except ValueError:
        pytest.skip("No ZCode account logged in locally (empty credential store)")
    # Structural assertions only.
    assert isinstance(acct["zcode_jwt"], str) and len(acct["zcode_jwt"]) > 20
    assert set(acct["user_info"]) == {"user_id", "email", "name"}


# ==========================================================================
# B. billing/balance parsing
# ==========================================================================

SAMPLE_BALANCE = {
    "code": 0,
    "data": {
        "balances": [
            {"show_name": "GLM-5.2", "total_units": 1000, "used_units": 120,
             "remaining_units": 880, "expires_at": 1771080000000},
            {"show_name": "GLM-5-Turbo", "total_units": 500, "used_units": 50,
             "remaining_units": 450, "expires_at": 1771080000000},
        ],
        "server_time": 1770648402389,
    },
}


def test_parse_balance_basic():
    q = parse_balance_response(SAMPLE_BALANCE)
    assert q.ok is True
    assert len(q.models) == 2
    m = q.models[0]
    assert m.model == "GLM-5.2"
    assert m.total == 1000 and m.used == 120 and m.remaining == 880
    assert m.usage_pct == pytest.approx(12.0)
    # usage_pct is the max across models.
    assert q.usage_pct == pytest.approx(12.0)
    assert q.server_time_ms == 1770648402389
    d = q.to_dict()
    assert d["usage_pct"] == pytest.approx(12.0)
    assert d["models"][0]["model"] == "GLM-5.2"


def test_parse_balance_remaining_fallback():
    q = parse_balance_response(
        {"data": {"balances": [{"show_name": "M", "total_units": 200,
                                "used_units": 199}]}}
    )
    assert q.models[0].remaining == 1
    assert q.usage_pct == pytest.approx(99.5)


def test_parse_balance_empty():
    # A valid coding-plan envelope with zero per-model rows means the daily
    # allotment is exhausted/expired (NOT broken): ok stays True and usage_pct
    # still falls back to 0.0, but the new `exhausted` flag must be True so the
    # account-manager keeps the account marked exhausted instead of "healthy".
    q = parse_balance_response({"data": {"balances": []}})
    assert q.ok is True
    assert q.usage_pct == 0.0
    assert q.exhausted is True
    assert q.to_dict()["exhausted"] is True


def test_parse_balance_nonempty_not_exhausted():
    # A normal multi-model response is NOT exhausted.
    q = parse_balance_response(SAMPLE_BALANCE)
    assert q.exhausted is False
    assert q.to_dict()["exhausted"] is False


# ==========================================================================
# C. balance fetch retry/backoff (sequential, IP-rate-limit-aware)
# ==========================================================================

class _FakeMonitor(UsageMonitor):
    """UsageMonitor whose _get returns queued (status, headers, payload)."""
    def __init__(self, responses):
        super().__init__(shared_client=None)
        self._responses = list(responses)
        self.calls = 0

    async def _get(self, url, headers):
        self.calls += 1
        status, hdrs, payload = self._responses.pop(0)
        return status, httpx.Headers(hdrs or {}), payload


@pytest.fixture(autouse=True)
def _fast_backoff_and_clean_cache(monkeypatch):
    # Zero backoff so retries do not actually sleep. Patch asyncio.sleep with a
    # NON-recursive async no-op (the module's asyncio is the global module, so a
    # lambda that called asyncio.sleep(0) would recurse infinitely).
    async def _noop_sleep(*_a, **_k):
        return None

    monkeypatch.setattr(um, "QUOTA_BASE_BACKOFF", 0.0)
    monkeypatch.setattr(um, "QUOTA_MAX_BACKOFF", 0.0)
    monkeypatch.setattr(asyncio, "sleep", _noop_sleep)
    um._balance_cache.clear()
    yield
    um._balance_cache.clear()


async def test_balance_retries_429_then_succeeds():
    mon = _FakeMonitor([
        (429, {"retry-after": "0"}, None),
        (200, {}, SAMPLE_BALANCE),
    ])
    q = await mon.fetch_quota("jwt-aaaa")
    assert q.ok is True
    assert mon.calls == 2
    assert q.usage_pct == pytest.approx(12.0)


async def test_balance_no_retry_on_401():
    mon = _FakeMonitor([(401, {}, {"error": "bad token"})])
    q = await mon.fetch_quota("jwt-bbbb")
    assert q.ok is False
    assert q.error == "HTTP 401"
    assert mon.calls == 1  # NOT retried


async def test_balance_exhausts_attempts_on_persistent_429():
    monkey = [(429, {}, None)] * config.QUOTA_MAX_ATTEMPTS
    mon = _FakeMonitor(monkey)
    q = await mon.fetch_quota("jwt-cccc")
    assert q.ok is False
    assert mon.calls == config.QUOTA_MAX_ATTEMPTS


async def test_balance_cache_avoids_second_call():
    mon = _FakeMonitor([(200, {}, SAMPLE_BALANCE)])
    q1 = await mon.fetch_quota("jwt-dddd")
    q2 = await mon.fetch_quota("jwt-dddd")
    assert q1 is q2          # served from cache
    assert mon.calls == 1

async def test_balance_cache_evicts_stale_entry_on_insert():
    """Defect 6: the module-level _balance_cache is keyed by JWT and entries
    expire only by TTL on READ; nothing ever removes them. Over a long-lived
    process this grows unbounded. A fresh insert must purge entries older than
    the TTL so the cache stays bounded."""
    # Seed a stale entry directly (fetched far in the past -> past the TTL).
    stale_quota = parse_balance_response(SAMPLE_BALANCE)
    stale_age = config.QUOTA_BALANCE_CACHE_TTL + 1000.0
    um._balance_cache["jwt-stale"] = (time.time() - stale_age, stale_quota)
    assert "jwt-stale" in um._balance_cache

    # A new successful fetch for a DIFFERENT jwt triggers an insert, which must
    # evict the stale entry as a side effect.
    mon = _FakeMonitor([(200, {}, SAMPLE_BALANCE)])
    q = await mon.fetch_quota("jwt-fresh")
    assert q.ok is True
    assert "jwt-fresh" in um._balance_cache       # fresh entry inserted
    assert "jwt-stale" not in um._balance_cache   # stale entry purged (defect 6)



# ==========================================================================
# D. CLI OAuth flow
# ==========================================================================


class _StubOAuth(ZCodeOAuthManager):
    def __init__(self, persist, init_payload, poll_payloads):
        super().__init__(persist, shared_client=None, result_ttl=5.0)
        self._init_payload = init_payload
        self._poll_payloads = list(poll_payloads)

    async def _post_json(self, url, body, headers):
        return {"data": self._init_payload}

    async def _get_json(self, url, headers):
        if self._poll_payloads:
            return {"data": self._poll_payloads.pop(0)}
        return {"data": {"status": "pending"}}


async def test_oauth_flow_completes_and_persists():
    captured = {}

    async def persist(**kw):
        captured.update(kw)
        return "zcode_u9"

    mgr = _StubOAuth(
        persist,
        init_payload={"flow_id": "f1", "authorize_url": "https://zcode.z.ai/auth/x",
                      "poll_interval_sec": 0.01, "expires_at": time.time() + 30},
        poll_payloads=[
            {"status": "pending"},
            {"status": "ready", "token": "zcode.jwt",
             "zai": {"access_token": "zai.tok"},
             "user": {"user_id": "u9", "email": "x@y.z", "name": "Nine"}},
        ],
    )
    flow = await mgr.start_flow()
    assert flow.authorize_url == "https://zcode.z.ai/auth/x"
    assert flow.flow_id == "f1"

    # Drive the background task to completion.
    task = mgr._tasks[flow.flow_id]
    await asyncio.wait_for(task, timeout=5)

    assert flow.status == STATUS_COMPLETED
    assert flow.account_id == "zcode_u9"
    assert captured["zcode_jwt"] == "zcode.jwt"
    assert captured["zai_access_token"] == "zai.tok"
    assert captured["user_id"] == "u9"
    assert captured["source"] == "oauth"
    # Public status payload never carries raw tokens.
    pub = flow.public_dict()
    assert "token" not in pub and "zai" not in pub
    assert pub["email"] == "x@y.z"


async def test_oauth_flow_failed_status():
    async def persist(**kw):
        return "should-not-be-called"

    mgr = _StubOAuth(
        persist,
        init_payload={"flow_id": "f2", "authorize_url": "https://zcode.z.ai/auth/y",
                      "poll_interval_sec": 0.01, "expires_at": time.time() + 30},
        poll_payloads=[{"status": "failed"}],
    )
    flow = await mgr.start_flow()
    await asyncio.wait_for(mgr._tasks[flow.flow_id], timeout=5)
    assert flow.status == STATUS_FAILED
    assert flow.account_id is None


async def test_oauth_init_incomplete_raises():
    async def persist(**kw):
        return "x"

    mgr = _StubOAuth(persist, init_payload={"flow_id": "f3"}, poll_payloads=[])
    with pytest.raises(RuntimeError):
        await mgr.start_flow()


# --------------------------------------------------------------------------
# Defect L: a non-JSON response from the OAuth init/poll endpoints must raise
# RuntimeError (caught by the route -> clean 502), NOT json.JSONDecodeError
# (which escapes uncaught -> unhandled 500 that can echo the response body).
# --------------------------------------------------------------------------

class _NonJsonClient:
    """A fake shared httpx client whose responses carry a non-JSON body.

    Models the real-world case where an edge/proxy returns an HTML 5xx page or
    an empty body instead of the expected JSON. resp.json() would then raise
    json.JSONDecodeError (a ValueError, NOT httpx.HTTPError).
    """

    def __init__(self, body=b"<html>Bad Gateway</html>", status=200):
        self._body = body
        self._status = status

    def _resp(self):
        req = httpx.Request("POST", "https://zcode.z.ai/api/v1/cli/init")
        return httpx.Response(
            self._status, content=self._body, request=req,
            headers={"content-type": "text/html"},
        )

    async def post(self, url, json=None, headers=None, timeout=None):
        return self._resp()

    async def get(self, url, headers=None, timeout=None):
        return self._resp()


async def test_oauth_post_json_non_json_raises_runtime_error():
    """A non-JSON init response must raise RuntimeError (defect L).

    Without the fix, resp.json() raises json.JSONDecodeError which is a
    ValueError, NOT httpx.HTTPError, so the route's `except RuntimeError` would
    miss it and FastAPI would return an unhandled 500.
    """
    async def persist(**kw):
        return "x"

    mgr = ZCodeOAuthManager(persist, shared_client=_NonJsonClient())
    # start_flow calls _post_json(ZCODE_OAUTH_INIT_URL, ...). A non-JSON body
    # must surface as RuntimeError (caught by the route), never ValueError.
    with pytest.raises(RuntimeError) as ei:
        await mgr._post_json(
            "https://zcode.z.ai/api/v1/cli/init",
            {"provider": "zai"},
            {"Authorization": "Bearer t"},
        )
    assert "non-JSON" in str(ei.value)
    # The raw (potentially sensitive) body must NOT be echoed in the message.
    assert "Bad Gateway" not in str(ei.value)


async def test_oauth_get_json_non_json_raises_runtime_error():
    """The poll path (_get_json) must likewise raise RuntimeError on non-JSON."""
    async def persist(**kw):
        return "x"

    mgr = ZCodeOAuthManager(persist, shared_client=_NonJsonClient(body=b""))
    with pytest.raises(RuntimeError) as ei:
        await mgr._get_json(
            "https://zcode.z.ai/api/v1/cli/poll/f1",
            {"Authorization": "Bearer t"},
        )
    assert "non-JSON" in str(ei.value)


async def test_oauth_post_json_non_object_raises_runtime_error():
    """A JSON-but-not-an-object body (e.g. a bare array/string) must also raise."""
    async def persist(**kw):
        return "x"

    class _ArrayClient:
        async def post(self, url, json=None, headers=None, timeout=None):
            req = httpx.Request("POST", "https://zcode.z.ai/api/v1/cli/init")
            return httpx.Response(200, content=b"[1, 2, 3]", request=req)

        async def get(self, url, headers=None, timeout=None):
            req = httpx.Request("GET", "https://zcode.z.ai/api/v1/cli/poll/f1")
            return httpx.Response(200, content=b"[1, 2, 3]", request=req)

    mgr = ZCodeOAuthManager(persist, shared_client=_ArrayClient())
    with pytest.raises(RuntimeError) as ei:
        await mgr._post_json(
            "https://zcode.z.ai/api/v1/cli/init",
            {"provider": "zai"},
            {"Authorization": "Bearer t"},
        )
    assert "non-object" in str(ei.value)


# ==========================================================================
# E. >95% auto-switch via balance usage_pct
# ==========================================================================


def _mk_manager(tmp_path, accounts):
    creds = tmp_path / "accounts.json"
    creds.write_text(json.dumps(accounts), encoding="utf-8")
    state = tmp_path / "state.json"
    return AccountManager(str(creds), str(state))


def test_balance_usage_drives_auto_switch(tmp_path, monkeypatch):
    async def run():
        mgr = _mk_manager(tmp_path, [
            {"id": "a", "api_key": "jwt-a", "priority": 0},
            {"id": "b", "api_key": "jwt-b", "priority": 1},
        ])
        await mgr.load_credentials()

        exhausted = parse_balance_response({"data": {"balances": [
            {"show_name": "GLM-5.2", "total_units": 1000,
             "used_units": 960, "remaining_units": 40},
        ]}})  # 96% >= 95% threshold
        healthy = parse_balance_response({"data": {"balances": [
            {"show_name": "GLM-5.2", "total_units": 1000,
             "used_units": 100, "remaining_units": 900},
        ]}})  # 10%
        quotas = {"jwt-a": exhausted, "jwt-b": healthy}

        async def fake_fetch(self_monitor, api_key):
            return quotas[api_key]
        monkeypatch.setattr(
            "zai.usage_monitor.UsageMonitor.fetch_quota", fake_fetch
        )

        picked = await mgr.get_next_account()
        assert picked.id == "b"                       # a skipped at 96%
        assert mgr.accounts["a"].quota_exhausted is True
        assert mgr.accounts["b"].quota_exhausted is False

    asyncio.run(run())


def test_empty_balances_account_stays_exhausted(tmp_path, monkeypatch):
    """
    A valid-but-empty Coding Plan balance (daily allotment exhausted) must mark
    the account exhausted, recover when the daily reset returns low-usage
    balances, and re-exhaust on a genuine >=95% snapshot. The serialized
    snapshot must expose the new `exhausted` flag for the GUI.
    """
    async def run():
        mgr = _mk_manager(tmp_path, [
            {"id": "a", "api_key": "jwt-a", "priority": 0},
        ])
        await mgr.load_credentials()

        empty = parse_balance_response({"data": {"balances": []}})
        healthy = parse_balance_response({"data": {"balances": [
            {"show_name": "GLM-5.2", "total_units": 1000,
             "used_units": 100, "remaining_units": 900},
        ]}})  # 10%
        high = parse_balance_response({"data": {"balances": [
            {"show_name": "GLM-5.2", "total_units": 1000,
             "used_units": 970, "remaining_units": 30},
        ]}})  # 97%

        current = {"q": empty}

        async def fake_fetch(self_monitor, api_key):
            return current["q"]
        monkeypatch.setattr(
            "zai.usage_monitor.UsageMonitor.fetch_quota", fake_fetch
        )

        acc = mgr.accounts["a"]

        # 1. Empty balances -> exhausted (was previously falsely "healthy").
        await mgr._refresh_quota(acc)
        assert acc.quota_exhausted is True
        snap = {a["id"]: a for a in mgr.list_accounts()}["a"]
        assert snap["quota"]["exhausted"] is True
        assert snap["quota_exhausted"] is True

        # 2. Daily reset returns low-usage balances -> recovery clears the flag.
        current["q"] = healthy
        await mgr._refresh_quota(acc)
        assert acc.quota_exhausted is False
        snap = {a["id"]: a for a in mgr.list_accounts()}["a"]
        assert snap["quota"]["exhausted"] is False

        # 3. Genuine >=95% usage -> exhausted again.
        current["q"] = high
        await mgr._refresh_quota(acc)
        assert acc.quota_exhausted is True

    asyncio.run(run())
    async def run():
        mgr = _mk_manager(tmp_path, [])
        await mgr.load_credentials()
        new_id = await mgr.register_zcode_account(
            zcode_jwt="jwt-import-1",
            email="imp@z.ai", name="Imported", user_id="u123",
            zai_access_token="zai-acc", source="import",
        )
        assert new_id == "zcode_u123"
        listing = {a["id"]: a for a in mgr.list_accounts()}
        assert listing["zcode_u123"]["email"] == "imp@z.ai"
        assert listing["zcode_u123"]["source"] == "import"
        # Re-import of the same JWT is idempotent (updates, no duplicate).
        again = await mgr.register_zcode_account(
            zcode_jwt="jwt-import-1", email="imp2@z.ai", user_id="u123",
        )
        assert again == "zcode_u123"
        assert len(mgr.accounts) == 1
        # A .bak backup was written on the second persist.
        bak = tmp_path / "accounts.json.bak"
        assert bak.exists()
        # Masked key in listing, never the raw JWT.
        assert "jwt-import-1" not in json.dumps(mgr.list_accounts())

    asyncio.run(run())
