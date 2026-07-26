# -*- coding: utf-8 -*-

"""
Integration tests for the ZCode backend at the HTTP route layer + cross-module
seams. These fill the GAPS left by the existing suites:

  * tests/test_zcode_backend.py exercises the OAuth manager, UsageMonitor and
    AccountManager DIRECTLY (unit level).
  * tests/integration/test_gateway.py exercises rotation/quota/admin but does
    NOT touch /admin/accounts/import, /admin/accounts/connect or
    /admin/accounts/connect/{flow_id}/status at all.

So here we cover, INTEGRATION-level (FastAPI TestClient + real AccountManager /
real ZCodeOAuthManager wiring), with every outbound HTTP / browser call mocked:

  A. POST /admin/accounts/import      success / 404 / 422 / 500  (+ no token leak)
  B. POST /admin/accounts/connect     started / 502 / 503        (+ no token leak)
  C. GET  .../connect/{flow_id}/status  pending->completed/failed/expired/error,
                                        unknown-flow 404           (+ no token leak)
  D. connect -> poll(ready) -> account REGISTERED in the manager  (route handlers
                                        + real OAuth manager + real AccountManager)
  E. Auth gate on the three admin routes (missing / wrong PROXY_API_KEY).
  F. Quota polling: lock serialization (concurrency=1), Retry-After VALUE
                    honored, 403 NOT retried.
  G. Rotation: 3-account sequential exhaustion chain, and all-exhausted -> None.

No real network, no real browser, no wall-clock sleeps.
"""

import asyncio
import base64
import hashlib
import json
import time
from types import SimpleNamespace

import httpx
import pytest

import config
import routes.admin as admin_mod
import zai.usage_monitor as um
from zai.account_manager import AccountManager
from zai.usage_monitor import UsageMonitor, parse_balance_response
from zai.zcode_connect import (
    ZCodeOAuthManager,
    OAuthFlow,
    STATUS_PENDING,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_EXPIRED,
    STATUS_ERROR,
)

pytestmark = [pytest.mark.integration]


# --------------------------------------------------------------------------------------------------
# Local helpers (encrypted credentials fixture + balance quota builders)
# --------------------------------------------------------------------------------------------------

# Token-shaped sentinels. Long enough that any accidental echo in a response is
# unmistakable, and we assert they NEVER appear in a response body.
SENTINEL_JWT = "zcode.SENSITIVE-JWT-DO-NOT-LEAK." + "x" * 40
SENTINEL_ACCESS = "zai.SENSITIVE-ACCESS-TOKEN." + "y" * 40


def _aesgcm_encrypt(plaintext: str, secret: str) -> str:
    """Encrypt like the ZCode store: enc:v1:b64url(iv).b64url(tag).b64url(ct)."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    key = hashlib.sha256(secret.encode()).digest()
    iv = b"\x00" * 12
    out = AESGCM(key).encrypt(iv, plaintext.encode(), None)
    ct, tag = out[:-16], out[-16:]

    def b64u(b: bytes) -> str:
        return base64.urlsafe_b64encode(b).decode().rstrip("=")

    return "enc:v1:" + b64u(iv) + "." + b64u(tag) + "." + b64u(ct)


def _write_encrypted_credentials(path, secret, *, user_id="u-import-1",
                                  email="imported@z.ai", name="Imported User"):
    """Write an enc:v1 credentials.json decryptable with ``secret``."""
    raw = {
        "zcodejwttoken": _aesgcm_encrypt(SENTINEL_JWT, secret),
        "oauth:zai:access_token": _aesgcm_encrypt(SENTINEL_ACCESS, secret),
        "oauth:zai:user_info": _aesgcm_encrypt(
            json.dumps({"user_id": user_id, "email": email, "name": name}), secret
        ),
        "oauth:active_provider": _aesgcm_encrypt("zai", secret),
    }
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def _balance_quota(used: int, total: int = 1000, model: str = "GLM-5.2"):
    """Build an AccountQuota from the per-model balance source at used/total."""
    return parse_balance_response(
        {"data": {"balances": [
            {"show_name": model, "total_units": total,
             "used_units": used, "remaining_units": max(0, total - used)},
        ]}}
    )


def _assert_no_token_leak(text: str) -> None:
    """No raw JWT / access token / Bearer secret may appear in a response body.

    Note: the literal field *name* ``zcodejwttoken`` is NOT a secret and may
    legitimately appear in an error message (e.g. the 422 "No ZCode JWT
    (zcodejwttoken) found"); only token *values* must never leak.
    """
    assert SENTINEL_JWT not in text
    assert SENTINEL_ACCESS not in text
    # the gateway's own proxy key must never echo back either
    assert config.PROXY_API_KEY not in text


# --------------------------------------------------------------------------------------------------
# Stub OAuth managers for the connect / status ROUTE tests (no network, no tasks)
# --------------------------------------------------------------------------------------------------

class _StubFlowOAuth:
    """Minimal stand-in for ZCodeOAuthManager that the connect route accepts."""

    def __init__(self, flow=None, *, start_error=None):
        self._flow = flow
        self._start_error = start_error
        self.start_calls = 0

    async def start_flow(self):
        self.start_calls += 1
        if self._start_error is not None:
            raise self._start_error
        return self._flow

    def get_flow(self, flow_id):
        if self._flow is not None and self._flow.flow_id == flow_id:
            return self._flow
        return None

    async def shutdown(self):
        """No-op; present so the app lifespan teardown does not warn."""
        return None


def _make_flow(flow_id="flow-xyz", status=STATUS_PENDING, **overrides):
    """Construct a REAL OAuthFlow so the route exercises real public_dict()."""
    flow = OAuthFlow(
        flow_id=flow_id,
        poll_token="poll-secret-should-never-be-public",
        authorize_url="https://auth.example/login?flow=" + flow_id,
        expires_at=time.time() + 60,
    )
    flow.status = status
    for k, v in overrides.items():
        setattr(flow, k, v)
    return flow


# ==================================================================================================
# A. POST /admin/accounts/import
# ==================================================================================================

class TestImportRoute:
    def test_import_success_registers_account_no_leak(
        self, client, auth_headers, gateway, tmp_path, monkeypatch
    ):
        secret = "import-route-secret"
        creds = _write_encrypted_credentials(tmp_path / "zcode_creds.json", secret)
        # The route calls read_zcode_credentials(path) with no env override, so
        # it reads the live process env; set the matching secret there.
        monkeypatch.setenv("ZCODE_CREDENTIAL_SECRET", secret)

        r = client.post(
            "/admin/accounts/import",
            headers=auth_headers,
            json={"path": str(creds)},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["status"] == "imported"
        # user_id "u-import-1" -> derived id "zcode_u-import-1".
        assert body["id"] == "zcode_u-import-1"
        assert body["account"]["email"] == "imported@z.ai"
        assert body["account"]["source"] == "import"
        # The masked key must not be the raw JWT.
        assert body["account"]["api_key"] != SENTINEL_JWT
        _assert_no_token_leak(r.text)

        # Cross-module: the account is now in the live AccountManager.
        manager = client.app.state.account_manager
        assert "zcode_u-import-1" in manager.accounts
        assert manager.accounts["zcode_u-import-1"].api_key == SENTINEL_JWT

    def test_import_missing_credentials_returns_404(
        self, client, auth_headers, tmp_path
    ):
        missing = tmp_path / "does_not_exist.json"
        r = client.post(
            "/admin/accounts/import",
            headers=auth_headers,
            json={"path": str(missing)},
        )
        assert r.status_code == 404, r.text
        _assert_no_token_leak(r.text)

    def test_import_no_jwt_returns_422(
        self, client, auth_headers, tmp_path, monkeypatch
    ):
        # A decryptable store that simply lacks the zcodejwttoken field ->
        # extract_account_from_credentials raises ValueError -> 422.
        secret = "import-route-secret-2"
        raw = {"oauth:active_provider": _aesgcm_encrypt("zai", secret)}
        creds = tmp_path / "no_jwt.json"
        creds.write_text(json.dumps(raw), encoding="utf-8")
        monkeypatch.setenv("ZCODE_CREDENTIAL_SECRET", secret)

        r = client.post(
            "/admin/accounts/import",
            headers=auth_headers,
            json={"path": str(creds)},
        )
        assert r.status_code == 422, r.text
        # Hardened: the route now returns a FIXED generic 422 message (no str(e),
        # no echoed path/parse position) to avoid an info-leak oracle.
        assert r.json()["detail"] == "Invalid or unreadable ZCode credentials"
        _assert_no_token_leak(r.text)

    def test_import_unexpected_error_returns_500_no_leak(
        self, client, auth_headers, tmp_path, monkeypatch
    ):
        # The route maps an unexpected (non-FileNotFound/non-ValueError)
        # exception to a 500 with a generic detail (never the token / cause).
        def boom(_path):
            raise RuntimeError(f"crypto exploded near {SENTINEL_JWT}")

        monkeypatch.setattr(admin_mod, "read_zcode_credentials", boom)
        r = client.post(
            "/admin/accounts/import",
            headers=auth_headers,
            json={"path": str(tmp_path / "whatever.json")},
        )
        assert r.status_code == 500, r.text
        # Generic message only; the raised cause (which embeds a token) is hidden.
        assert r.json()["detail"] == "Failed to import ZCode credentials"
        _assert_no_token_leak(r.text)

    def test_import_genuine_decrypt_failure_is_422_not_500(
        self, client, auth_headers, tmp_path, monkeypatch
    ):
        """
        Documents ACTUAL behavior: a real wrong-secret decrypt failure raises
        ValueError in decrypt_credentials, which the route maps to 422 (not 500).

        The task brief expected "500 on decrypt failure"; the implementation
        returns 422 because the decrypt error is a ValueError. This asserts the
        real behavior so the discrepancy is captured rather than hidden.
        """
        creds = _write_encrypted_credentials(tmp_path / "wrong.json", "the-right-secret")
        monkeypatch.setenv("ZCODE_CREDENTIAL_SECRET", "a-totally-different-secret")

        r = client.post(
            "/admin/accounts/import",
            headers=auth_headers,
            json={"path": str(creds)},
        )
        assert r.status_code == 422, r.text
        _assert_no_token_leak(r.text)


# ==================================================================================================
# B. POST /admin/accounts/connect
# ==================================================================================================

class TestConnectRoute:
    def test_connect_returns_authorize_url_and_flow_id_no_leak(
        self, client, auth_headers
    ):
        flow = _make_flow(flow_id="flow-connect-1")
        client.app.state.oauth_manager = _StubFlowOAuth(flow)

        r = client.post("/admin/accounts/connect", headers=auth_headers)
        assert r.status_code == 200, r.text
        body = r.json()
        # FIXED (bug #9): the handler now spreads public_dict() FIRST and sets
        # "started" LAST, so a just-started flow reports "started" (not the
        # flow's own "pending" status). Assert the corrected contract.
        assert body["status"] == "started"
        assert body["flow_id"] == "flow-connect-1"
        assert body["authorize_url"].startswith("https://auth.example/login")
        # The server-side poll token must never be exposed to the caller.
        assert "poll_token" not in body
        assert "poll-secret-should-never-be-public" not in r.text
        _assert_no_token_leak(r.text)

    def test_connect_runtime_error_returns_502(self, client, auth_headers):
        stub = _StubFlowOAuth(start_error=RuntimeError("OAuth init request failed"))
        client.app.state.oauth_manager = stub

        r = client.post("/admin/accounts/connect", headers=auth_headers)
        assert r.status_code == 502, r.text
        assert stub.start_calls == 1
        _assert_no_token_leak(r.text)
        # Regression (Round 11 HIGH): the upstream/runtime error text must NOT
        # be reflected to the client; a fixed, generic message is returned and
        # the detail is logged server-side only.
        assert "OAuth init request failed" not in r.text
        assert r.json()["detail"] == "OAuth flow failed to start"

    def test_connect_unavailable_manager_returns_503(self, client, auth_headers):
        client.app.state.oauth_manager = None
        r = client.post("/admin/accounts/connect", headers=auth_headers)
        assert r.status_code == 503, r.text


# ==================================================================================================
# C. GET /admin/accounts/connect/{flow_id}/status
# ==================================================================================================

class TestConnectStatusRoute:
    @pytest.mark.parametrize("status", [STATUS_PENDING, STATUS_FAILED,
                                        STATUS_EXPIRED, STATUS_ERROR])
    def test_status_reflects_flow_state_no_leak(
        self, client, auth_headers, status
    ):
        flow = _make_flow(flow_id="flow-status-1", status=status,
                          error=None if status == STATUS_PENDING else f"{status} reason")
        client.app.state.oauth_manager = _StubFlowOAuth(flow)

        r = client.get(
            "/admin/accounts/connect/flow-status-1/status", headers=auth_headers
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["status"] == status
        assert body["flow_id"] == "flow-status-1"
        # No account id until completion.
        assert body["account_id"] is None
        assert "poll_token" not in body
        assert "token" not in body
        _assert_no_token_leak(r.text)

    def test_status_completed_includes_account_id_no_leak(
        self, client, auth_headers
    ):
        flow = _make_flow(flow_id="flow-done", status=STATUS_COMPLETED,
                          account_id="zcode_u9", email="done@z.ai", name="Done")
        client.app.state.oauth_manager = _StubFlowOAuth(flow)

        r = client.get(
            "/admin/accounts/connect/flow-done/status", headers=auth_headers
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["status"] == STATUS_COMPLETED
        assert body["account_id"] == "zcode_u9"
        assert body["email"] == "done@z.ai"
        _assert_no_token_leak(r.text)

    def test_status_unknown_flow_returns_404(self, client, auth_headers):
        client.app.state.oauth_manager = _StubFlowOAuth(_make_flow("known"))
        r = client.get(
            "/admin/accounts/connect/no-such-flow/status", headers=auth_headers
        )
        assert r.status_code == 404, r.text
        # Regression (Round 11): the attacker-supplied flow_id must NOT be
        # echoed back in the error detail.
        assert "no-such-flow" not in r.text
        assert r.json()["detail"] == "Unknown flow"

    def test_status_unavailable_manager_returns_503(self, client, auth_headers):
        client.app.state.oauth_manager = None
        r = client.get(
            "/admin/accounts/connect/anything/status", headers=auth_headers
        )
        assert r.status_code == 503, r.text


# ==================================================================================================
# D. connect -> poll(ready) -> account REGISTERED  (route handlers + real wiring)
# ==================================================================================================

class _NetStubOAuth(ZCodeOAuthManager):
    """Real OAuth manager with the network exchange stubbed (init + poll)."""

    def __init__(self, persist, init_payload, poll_payloads):
        super().__init__(persist, shared_client=None, result_ttl=5.0)
        self._init_payload = init_payload
        self._poll_payloads = list(poll_payloads)

    async def _post_json(self, url, body, headers):
        return {"data": self._init_payload}

    async def _get_json(self, url, headers):
        if self._poll_payloads:
            return {"data": self._poll_payloads.pop(0)}
        return {"data": {"status": STATUS_PENDING}}


async def test_connect_flow_end_to_end_registers_account(tmp_path, monkeypatch):
    """
    Drive the real route handlers (connect_zcode_account + connect_status) over a
    real ZCodeOAuthManager whose persist callback is a real AccountManager. The
    only thing mocked is the upstream HTTP exchange. Asserts the cross-module
    seam: OAuth ready payload -> AccountManager.register_zcode_account.
    """
    # No network during any later quota selection.
    async def fake_fetch(_self, _key):
        return _balance_quota(used=100)
    monkeypatch.setattr(
        "zai.usage_monitor.UsageMonitor.fetch_quota", fake_fetch
    )

    creds = tmp_path / "accounts.json"
    creds.write_text("[]", encoding="utf-8")
    state = tmp_path / "state.json"
    manager = AccountManager(str(creds), str(state))
    await manager.load_credentials()

    oauth = _NetStubOAuth(
        manager.register_zcode_account,
        init_payload={"flow_id": "f-e2e", "authorize_url": "https://zcode.z.ai/e2e",
                      "poll_interval_sec": 0.01, "expires_at": time.time() + 30},
        poll_payloads=[
            {"status": STATUS_PENDING},
            {"status": "ready", "token": SENTINEL_JWT,
             "zai": {"access_token": SENTINEL_ACCESS},
             "user": {"user_id": "u-e2e", "email": "e2e@z.ai", "name": "E2E"}},
        ],
    )

    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(oauth_manager=oauth))
    )

    # 1. Begin the flow through the route handler.
    started = await admin_mod.connect_zcode_account(request)
    # FIXED (bug #9): public_dict() is spread first and "started" set last, so a
    # just-started flow now reports "started".
    assert started["status"] == "started"
    assert started["flow_id"] == "f-e2e"
    assert started["authorize_url"] == "https://zcode.z.ai/e2e"
    # No token in the started payload.
    leak_blob = json.dumps(started)
    assert SENTINEL_JWT not in leak_blob and SENTINEL_ACCESS not in leak_blob

    # 2. Let the background poller run to completion (mocked poll -> ready).
    await asyncio.wait_for(oauth._tasks["f-e2e"], timeout=5)

    # 3. Status via the route handler reports completion with the new id.
    status = await admin_mod.connect_status(request, "f-e2e")
    assert status["status"] == STATUS_COMPLETED
    assert status["account_id"] == "zcode_u-e2e"
    status_blob = json.dumps(status)
    assert SENTINEL_JWT not in status_blob and SENTINEL_ACCESS not in status_blob
    assert "poll_token" not in status

    # 4. Cross-module result: the account was registered into the manager.
    assert "zcode_u-e2e" in manager.accounts
    acct = manager.accounts["zcode_u-e2e"]
    assert acct.api_key == SENTINEL_JWT       # JWT becomes the upstream key
    assert acct.zai_access_token == SENTINEL_ACCESS
    assert acct.source == "oauth"
    # Masked listing never exposes the raw JWT.
    assert SENTINEL_JWT not in json.dumps(manager.list_accounts())

    await oauth.shutdown()


# ==================================================================================================
# E. Auth gate on the three admin routes
# ==================================================================================================

class TestAdminAuthGate:
    @pytest.mark.parametrize("method,path", [
        ("post", "/admin/accounts/import"),
        ("post", "/admin/accounts/connect"),
        ("get", "/admin/accounts/connect/some-flow/status"),
    ])
    def test_missing_key_rejected(self, client, method, path):
        r = getattr(client, method)(path)
        assert r.status_code in (401, 403), f"{path} -> {r.status_code}"

    @pytest.mark.parametrize("method,path", [
        ("post", "/admin/accounts/import"),
        ("post", "/admin/accounts/connect"),
        ("get", "/admin/accounts/connect/some-flow/status"),
    ])
    def test_wrong_key_rejected(self, client, method, path):
        bad = {"Authorization": "Bearer not-the-real-key"}
        r = getattr(client, method)(path, headers=bad)
        assert r.status_code in (401, 403), f"{path} -> {r.status_code}"

    def test_wrong_key_does_not_reach_handler(self, client):
        """A wrong key must be rejected BEFORE start_flow is ever invoked."""
        stub = _StubFlowOAuth(_make_flow())
        client.app.state.oauth_manager = stub
        r = client.post(
            "/admin/accounts/connect",
            headers={"Authorization": "Bearer wrong"},
        )
        assert r.status_code in (401, 403)
        assert stub.start_calls == 0


# ==================================================================================================
# F. Quota polling: serialization, Retry-After value, 403 no-retry
# ==================================================================================================

@pytest.fixture(autouse=True)
def _clean_balance_cache():
    um._balance_cache.clear()
    yield
    um._balance_cache.clear()


class _ConcurrencyProbeMonitor(UsageMonitor):
    """Records the maximum number of _get calls active at the same time."""

    def __init__(self):
        super().__init__(shared_client=None)
        self.active = 0
        self.max_active = 0
        self.calls = 0

    async def _get(self, url, headers):
        self.calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            # Yield control several times so a second concurrent caller WOULD
            # interleave here if the module lock were not serializing us.
            for _ in range(5):
                await asyncio.sleep(0)
        finally:
            self.active -= 1
        return 200, httpx.Headers({}), {"data": {"balances": [
            {"show_name": "M", "total_units": 1000, "used_units": 100}]}}


async def test_balance_polling_is_serialized_by_lock():
    """Two concurrent fetch_quota calls (distinct JWTs) never overlap _get."""
    mon = _ConcurrencyProbeMonitor()
    # Distinct keys so the per-JWT cache cannot collapse the second call.
    await asyncio.gather(
        mon.fetch_quota("jwt-serial-1"),
        mon.fetch_quota("jwt-serial-2"),
    )
    assert mon.calls == 2
    assert mon.max_active == 1, (
        f"balance calls overlapped (max_active={mon.max_active}); "
        f"the module lock must serialize them"
    )


class _RecordingMonitor(UsageMonitor):
    """UsageMonitor returning queued responses; records every sleep duration."""

    def __init__(self, responses, sleeps):
        super().__init__(shared_client=None)
        self._responses = list(responses)
        self._sleeps = sleeps
        self.calls = 0

    async def _get(self, url, headers):
        self.calls += 1
        status, hdrs, payload = self._responses.pop(0)
        return status, httpx.Headers(hdrs or {}), payload


async def test_retry_after_value_is_honored(monkeypatch):
    """A 429 with Retry-After: 7 must sleep ~7s (capped at QUOTA_MAX_BACKOFF)."""
    recorded = []

    async def fake_sleep(seconds):
        recorded.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    # Cap high enough that min(retry_after, cap) keeps the 7s value intact.
    monkeypatch.setattr(um, "QUOTA_MAX_BACKOFF", 100.0)
    monkeypatch.setattr(um, "QUOTA_BASE_BACKOFF", 1.5)

    mon = _RecordingMonitor(
        responses=[
            (429, {"retry-after": "7"}, None),
            (200, {}, {"data": {"balances": [
                {"show_name": "M", "total_units": 1000, "used_units": 250}]}}),
        ],
        sleeps=recorded,
    )
    q = await mon.fetch_quota("jwt-retry-after")
    assert q.ok is True
    assert mon.calls == 2
    assert recorded == [7.0], f"expected a single 7s Retry-After sleep, got {recorded}"
    assert q.usage_pct == pytest.approx(25.0)


async def test_retry_after_capped_at_max_backoff(monkeypatch):
    """A Retry-After larger than QUOTA_MAX_BACKOFF is capped to the max."""
    recorded = []

    async def fake_sleep(seconds):
        recorded.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(um, "QUOTA_MAX_BACKOFF", 15.0)
    monkeypatch.setattr(um, "QUOTA_BASE_BACKOFF", 1.5)

    mon = _RecordingMonitor(
        responses=[
            (429, {"retry-after": "600"}, None),
            (200, {}, {"data": {"balances": [
                {"show_name": "M", "total_units": 1000, "used_units": 0}]}}),
        ],
        sleeps=recorded,
    )
    q = await mon.fetch_quota("jwt-retry-cap")
    assert q.ok is True
    assert recorded == [15.0], f"Retry-After should cap at 15s, got {recorded}"


async def test_balance_no_retry_on_403(monkeypatch):
    """403 (invalid/forbidden token) is returned immediately, never retried."""
    async def fake_sleep(_seconds):
        return None

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    mon = _RecordingMonitor(
        responses=[(403, {}, {"error": "forbidden"})], sleeps=[]
    )
    q = await mon.fetch_quota("jwt-forbidden")
    assert q.ok is False
    assert q.error == "HTTP 403"
    assert mon.calls == 1


# ==================================================================================================
# G. Rotation: 3-account sequential exhaustion chain + all-exhausted -> None
# ==================================================================================================

def _mk_manager(tmp_path, accounts):
    creds = tmp_path / "accounts.json"
    creds.write_text(json.dumps(accounts), encoding="utf-8")
    state = tmp_path / "state.json"
    return AccountManager(str(creds), str(state))


async def test_three_account_sequential_exhaustion_chain(tmp_path, monkeypatch):
    """a(96%) and b(96%) are skipped; selection lands on c(10%)."""
    mgr = _mk_manager(tmp_path, [
        {"id": "a", "api_key": "jwt-a", "priority": 0},
        {"id": "b", "api_key": "jwt-b", "priority": 1},
        {"id": "c", "api_key": "jwt-c", "priority": 2},
    ])
    await mgr.load_credentials()

    quotas = {
        "jwt-a": _balance_quota(used=960),   # 96% -> exhausted
        "jwt-b": _balance_quota(used=960),   # 96% -> exhausted
        "jwt-c": _balance_quota(used=100),   # 10% -> healthy
    }

    async def fake_fetch(_self, api_key):
        return quotas[api_key]
    monkeypatch.setattr("zai.usage_monitor.UsageMonitor.fetch_quota", fake_fetch)

    picked = await mgr.get_next_account()
    assert picked.id == "c"
    assert mgr.accounts["a"].quota_exhausted is True
    assert mgr.accounts["b"].quota_exhausted is True
    assert mgr.accounts["c"].quota_exhausted is False
    assert mgr.get_current_account_id() == "c"


async def test_all_accounts_exhausted_yields_none(tmp_path, monkeypatch):
    """When every account is >= threshold, selection returns None."""
    mgr = _mk_manager(tmp_path, [
        {"id": "a", "api_key": "jwt-a", "priority": 0},
        {"id": "b", "api_key": "jwt-b", "priority": 1},
        {"id": "c", "api_key": "jwt-c", "priority": 2},
    ])
    await mgr.load_credentials()

    async def fake_fetch(_self, _api_key):
        return _balance_quota(used=990)      # 99% everywhere
    monkeypatch.setattr("zai.usage_monitor.UsageMonitor.fetch_quota", fake_fetch)

    picked = await mgr.get_next_account()
    assert picked is None
    assert all(a.quota_exhausted for a in mgr.accounts.values())


async def test_rebuild_preserves_sticky_account(tmp_path):
    """
    Regression: adding an account must NOT silently move the sticky selection.

    Before the fix, _rebuild_order() re-sorted _order by priority but left
    _current_index pointing at the same numeric position, so inserting a new
    higher-priority account (which lands at index 0) shifted the sticky
    pointer onto a DIFFERENT account. The sticky account id must survive the
    rebuild regardless of where its priority places it in the new order.
    """
    mgr = _mk_manager(tmp_path, [
        {"id": "a", "api_key": "jwt-a", "priority": 0},
        {"id": "b", "api_key": "jwt-b", "priority": 1},
    ])
    await mgr.load_credentials()
    # Advance the sticky pointer onto "b" (index 1).
    await mgr.force_switch("b")
    assert mgr.get_current_account_id() == "b"

    # Add "c" with priority 0 -> it ties with "a" on priority and sorts between
    # "a" and "b" (tiebreak by id), shifting "b" one position right. The sticky
    # account ("b") must still be "b".
    await mgr.add_account("jwt-c", account_id="c", priority=0)
    assert mgr.get_current_account_id() == "b"

    # Sanity: order is now [a, c, b] and the index moved to track b.
    assert mgr._order == ["a", "c", "b"]
    assert mgr._current_index == 2

