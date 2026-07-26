# -*- coding: utf-8 -*-

"""
Integration tests for ZAI Gateway.

Covers the critical request paths end-to-end through the FastAPI app with a
mocked Z.AI upstream:

  A. Authentication & Auth          (Bearer, x-api-key, missing/invalid)
  B. OpenAI endpoints               (/v1/chat/completions, /v1/models)
  C. Anthropic endpoints            (/v1/messages: text passthrough, vision)
  D. Account rotation & failover    (sequential, circuit breaker, quota skip,
                                     forced switch)
  E. Quota monitoring               (admin snapshot, parsing, percentages,
                                     reset timestamps, background-style refresh)
  F. Admin endpoints                (list, refresh, switch, add)
  G. Dashboard                      (page, SSE, account partial)

Upstream is mocked deterministically (no real sockets, no wall-clock sleeps):
  * OpenAI chat + vision (General API) -> patch ``ZAIClient.chat_completion``.
  * Anthropic-native /v1/messages      -> ``respx`` over the shared httpx client.
Circuit-breaker timing is exercised by manipulating ``Account`` state directly.

Run:
    pytest tests/integration/ -v
"""

import asyncio
import json
import time

import httpx
import pytest
import respx

import config
import routes.anthropic as anthropic_routes
import routes.openai as openai_routes
from zai.account_errors import ErrorType
from zai.account_manager import AccountManager
from zai.client import ZAIResult

from .conftest import (
    DEFAULT_ACCOUNTS,
    ERROR_1305_BODY,
    ERROR_1308_BODY,
    ERROR_BAD_REQUEST_BODY,
    healthy_quota,
    make_anthropic_message,
    make_anthropic_sse,
    make_chat_response,
    make_openai_sse,
    make_response,
    near_exhausted_quota,
)

pytestmark = [pytest.mark.integration]

ANTHROPIC_BASE = config.ZAI_ANTHROPIC_BASE_URL.rstrip("/")
ANTHROPIC_URL = f"{ANTHROPIC_BASE}/v1/messages"

# The exact Aliyun WAF interstitial shape observed in zai_stream_err.log: an
# HTML block page (typically HTTP 405) the upstream returns when the gateway IP
# is transiently flagged. Its raw HTML must NEVER be forwarded to the client.
WAF_HTML_405 = (
    '<!doctype html><html lang="zh-cn"><meta charset="utf-8">'
    "<title>405</title><body>your request has been blocked as it may cause "
    "potential threats to the server's security. "
    "errors.aliyun.com traceid: abc123def</body></html>"
)

# A secret-shaped sentinel embedded into synthetic exceptions. If an internal
# error ever leaked the exception text to the client (instead of the fixed
# "Internal Server Error" detail), this string would appear in the body.
_LEAK_SENTINEL = "zai.INTERNAL-SECRET-SHOULD-NOT-LEAK." + "z" * 40


# --------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------

def _patch_chat(monkeypatch, handler):
    """
    Patch ZAIClient.chat_completion with an async handler.

    The handler receives (api_key, base_url, payload, stream) and returns a
    ZAIResult. ``self`` is bound so the per-account api_key is observable.
    """
    async def fake_chat(self, base_url, payload, stream):
        return await handler(self._api_key, base_url, payload, stream)

    monkeypatch.setattr("zai.client.ZAIClient.chat_completion", fake_chat)


def _ok_chat_handler(content="hello", record=None):
    """A handler that always returns a 200 chat completion, recording calls."""
    async def handler(api_key, base_url, payload, stream):
        if record is not None:
            record.append({"api_key": api_key, "base_url": base_url,
                           "model": payload.get("model"), "stream": stream})
        if stream:
            req = httpx.Request("POST", f"{base_url}/chat/completions")
            return ZAIResult(
                response=httpx.Response(
                    200, content=make_openai_sse(content), request=req,
                    headers={"content-type": "text/event-stream"},
                )
            )
        return ZAIResult(response=make_response(200, make_chat_response(content),
                                                base_url))
    return handler


# ==================================================================================================
# A. Authentication & Auth
# ==================================================================================================

class TestAuthentication:
    def test_valid_bearer_token_returns_200(self, client, auth_headers):
        r = client.get("/v1/models", headers=auth_headers)
        assert r.status_code == 200

    def test_missing_token_returns_401(self, client):
        r = client.get("/v1/models")
        assert r.status_code == 401

    def test_invalid_token_returns_401(self, client):
        r = client.get("/v1/models", headers={"Authorization": "Bearer wrong-key"})
        assert r.status_code == 401

    def test_malformed_authorization_header_returns_401(self, client, proxy_key):
        # Missing the "Bearer " prefix.
        r = client.get("/v1/models", headers={"Authorization": proxy_key})
        assert r.status_code == 401

    def test_anthropic_x_api_key_header_accepted(self, client, monkeypatch, proxy_key):
        _patch_chat(monkeypatch, _ok_chat_handler())
        # Vision request so it routes through the mocked ZAIClient (not respx).
        r = client.post(
            "/v1/messages",
            headers={"x-api-key": proxy_key},
            json={
                "model": "glm-4.6", "max_tokens": 64,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "hi"},
                    {"type": "image", "source": {"type": "base64",
                     "media_type": "image/png", "data": "AAAA"}},
                ]}],
            },
        )
        assert r.status_code == 200, r.text

    def test_anthropic_missing_key_returns_401(self, client):
        r = client.post(
            "/v1/messages",
            json={"model": "glm-4.6", "max_tokens": 64,
                  "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 401

    def test_anthropic_invalid_x_api_key_returns_401(self, client):
        r = client.post(
            "/v1/messages",
            headers={"x-api-key": "nope"},
            json={"model": "glm-4.6", "max_tokens": 64,
                  "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 401

    def test_admin_requires_auth(self, client):
        assert client.get("/admin/accounts").status_code == 401


# ==================================================================================================
# B. OpenAI Endpoints
# ==================================================================================================

class TestOpenAIEndpoints:
    def test_models_list_returns_advertised(self, client, auth_headers):
        r = client.get("/v1/models", headers=auth_headers)
        assert r.status_code == 200
        body = r.json()
        assert body["object"] == "list"
        ids = [m["id"] for m in body["data"]]
        assert ids == config.ADVERTISED_MODELS
        assert "glm-4.6" in ids
        assert all(m["owned_by"] == "z.ai" for m in body["data"])

    def test_text_request_routes_to_coding_api(self, client, auth_headers, monkeypatch):
        record = []
        _patch_chat(monkeypatch, _ok_chat_handler(record=record))
        r = client.post(
            "/v1/chat/completions",
            headers=auth_headers,
            json={"model": "glm-4.6",
                  "messages": [{"role": "user", "content": "hello"}]},
        )
        assert r.status_code == 200, r.text
        assert r.json()["choices"][0]["message"]["content"] == "hello"
        assert record[0]["base_url"] == config.ZAI_CODING_BASE_URL.rstrip("/")
        assert record[0]["model"] == "glm-4.6"
        assert record[0]["stream"] is False

    def test_vision_request_routes_to_general_api(self, client, auth_headers, monkeypatch):
        record = []
        _patch_chat(monkeypatch, _ok_chat_handler(record=record))
        r = client.post(
            "/v1/chat/completions",
            headers=auth_headers,
            json={"model": "glm-4.6", "messages": [{"role": "user", "content": [
                {"type": "text", "text": "what is in this image?"},
                {"type": "image_url",
                 "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANS"}},
            ]}]},
        )
        assert r.status_code == 200, r.text
        # Images -> General API + upgraded vision model.
        assert record[0]["base_url"] == config.ZAI_GENERAL_BASE_URL.rstrip("/")
        assert record[0]["model"] == config.DEFAULT_VISION_MODEL

    def test_streaming_request_yields_sse(self, client, auth_headers, monkeypatch):
        record = []
        _patch_chat(monkeypatch, _ok_chat_handler(content="streamed", record=record))
        with client.stream(
            "POST", "/v1/chat/completions",
            headers=auth_headers,
            json={"model": "glm-4.6", "stream": True,
                  "messages": [{"role": "user", "content": "go"}]},
        ) as r:
            assert r.status_code == 200
            assert r.headers["content-type"].startswith("text/event-stream")
            body = b"".join(r.iter_bytes())
        assert b"chat.completion.chunk" in body
        assert b"streamed" in body
        assert b"[DONE]" in body
        assert record[0]["stream"] is True

    def test_health_and_root_no_auth(self, client):
        assert client.get("/").status_code == 200
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "healthy"


# ==================================================================================================
# C. Anthropic Endpoints
# ==================================================================================================

class TestAnthropicEndpoints:
    def test_text_native_passthrough_to_coding(self, client, auth_headers):
        with respx.mock:
            route = respx.post(ANTHROPIC_URL).mock(
                return_value=httpx.Response(200, json=make_anthropic_message("native ok"))
            )
            r = client.post(
                "/v1/messages",
                headers=auth_headers,
                json={"model": "glm-4.6", "max_tokens": 128,
                      "messages": [{"role": "user", "content": "hello"}]},
            )
        assert r.status_code == 200, r.text
        assert route.called
        body = r.json()
        assert body["type"] == "message"
        assert body["content"][0]["text"] == "native ok"
        # The upstream model should be the routed coding model.
        sent = json.loads(route.calls.last.request.content)
        assert sent["model"] == "glm-4.6"

    def test_text_native_streaming_sse(self, client, auth_headers):
        with respx.mock:
            respx.post(ANTHROPIC_URL).mock(
                return_value=httpx.Response(
                    200, content=make_anthropic_sse("streamy"),
                    headers={"content-type": "text/event-stream"},
                )
            )
            with client.stream(
                "POST", "/v1/messages",
                headers=auth_headers,
                json={"model": "glm-4.6", "max_tokens": 128, "stream": True,
                      "messages": [{"role": "user", "content": "go"}]},
            ) as r:
                assert r.status_code == 200
                body = b"".join(r.iter_bytes())
        assert b"message_start" in body
        assert b"streamy" in body
        assert b"message_stop" in body

    def test_vision_converts_and_routes_to_general(self, client, auth_headers, monkeypatch):
        record = []
        _patch_chat(monkeypatch, _ok_chat_handler(content="a cat", record=record))
        r = client.post(
            "/v1/messages",
            headers=auth_headers,
            json={"model": "glm-4.6", "max_tokens": 128,
                  "messages": [{"role": "user", "content": [
                      {"type": "text", "text": "describe"},
                      {"type": "image", "source": {"type": "base64",
                       "media_type": "image/png", "data": "AAAA"}},
                  ]}]},
        )
        assert r.status_code == 200, r.text
        # Vision -> General API via ZAIClient, response converted to Anthropic.
        assert record[0]["base_url"] == config.ZAI_GENERAL_BASE_URL.rstrip("/")
        assert record[0]["model"] == config.DEFAULT_VISION_MODEL
        body = r.json()
        assert body["type"] == "message"
        assert body["content"][0]["type"] == "text"
        assert body["content"][0]["text"] == "a cat"

    def test_vision_streaming_emits_anthropic_events(self, client, auth_headers, monkeypatch):
        _patch_chat(monkeypatch, _ok_chat_handler(content="streamed vision"))
        with client.stream(
            "POST", "/v1/messages",
            headers=auth_headers,
            json={"model": "glm-4.6", "max_tokens": 128, "stream": True,
                  "messages": [{"role": "user", "content": [
                      {"type": "text", "text": "describe"},
                      {"type": "image", "source": {"type": "base64",
                       "media_type": "image/png", "data": "AAAA"}},
                  ]}]},
        ) as r:
            assert r.status_code == 200
            body = b"".join(r.iter_bytes())
        # Synthesized Anthropic stream from a buffered OpenAI vision response.
        assert b"message_start" in body
        assert b"content_block_delta" in body
        assert b"streamed vision" in body
        assert b"message_stop" in body

    # ---- Aliyun WAF block: clean error, never raw HTML (mirrors openai.py) ----

    def test_native_waf_block_returns_clean_429_no_html(self, client, auth_headers):
        """Native-Anthropic path: a WAF 405 HTML page -> clean 429, no raw HTML."""
        with respx.mock:
            respx.post(ANTHROPIC_URL).mock(
                return_value=httpx.Response(
                    405, content=WAF_HTML_405.encode("utf-8"),
                    headers={"content-type": "text/html"},
                )
            )
            r = client.post(
                "/v1/messages",
                headers=auth_headers,
                json={"model": "glm-4.6", "max_tokens": 128,
                      "messages": [{"role": "user", "content": "hello"}]},
            )
        assert r.status_code == 429, r.text
        body = r.json()
        assert body["type"] == "error"
        assert body["error"]["type"] == "upstream_blocked"
        # The clean static message is returned; NO raw WAF HTML leaks through.
        assert "Aliyun WAF" in body["error"]["message"]
        assert "<!doctype" not in r.text.lower()
        assert "errors.aliyun.com" not in r.text
        assert "potential threats" not in r.text

    def test_native_normal_json_4xx_uses_classify_not_waf(self, client, auth_headers):
        """A plain JSON 400 is NOT misread as WAF: normal FATAL classify handling."""
        with respx.mock:
            respx.post(ANTHROPIC_URL).mock(
                return_value=httpx.Response(
                    400, json={"error": {"type": "invalid_request_error",
                                          "message": "bad params"}},
                )
            )
            r = client.post(
                "/v1/messages",
                headers=auth_headers,
                json={"model": "glm-4.6", "max_tokens": 128,
                      "messages": [{"role": "user", "content": "hello"}]},
            )
        # classify_error(400, ...) -> FATAL: original status + api_error envelope.
        assert r.status_code == 400, r.text
        body = r.json()
        assert body["type"] == "error"
        assert body["error"]["type"] == "api_error"
        assert body["error"]["message"] == "bad params"

    def test_vision_waf_block_returns_clean_429_no_html(
        self, client, auth_headers, monkeypatch
    ):
        """Vision path: a WAF 405 HTML page -> clean 429, no raw HTML."""
        async def handler(api_key, base_url, payload, stream):
            req = httpx.Request("POST", f"{base_url}/chat/completions")
            return ZAIResult(response=httpx.Response(
                405, content=WAF_HTML_405.encode("utf-8"), request=req,
                headers={"content-type": "text/html"},
            ))

        _patch_chat(monkeypatch, handler)
        r = client.post(
            "/v1/messages",
            headers=auth_headers,
            json={"model": "glm-4.6", "max_tokens": 128,
                  "messages": [{"role": "user", "content": [
                      {"type": "text", "text": "describe"},
                      {"type": "image", "source": {"type": "base64",
                       "media_type": "image/png", "data": "AAAA"}},
                  ]}]},
        )
        assert r.status_code == 429, r.text
        body = r.json()
        assert body["type"] == "error"
        assert body["error"]["type"] == "upstream_blocked"
        assert "Aliyun WAF" in body["error"]["message"]
        assert "<!doctype" not in r.text.lower()
        assert "errors.aliyun.com" not in r.text


# ==================================================================================================
# D. Account Rotation & Failover
# ==================================================================================================

class TestRotationAndFailover:
    def test_sequential_failover_on_429(self, client, auth_headers, monkeypatch):
        """Account A returns 429/1305 (recoverable) -> gateway falls over to B."""
        calls = []

        async def handler(api_key, base_url, payload, stream):
            calls.append(api_key)
            if api_key == "key-aaaa-1111":
                return ZAIResult(response=make_response(429, ERROR_1305_BODY, base_url))
            return ZAIResult(response=make_response(200, make_chat_response("from-b"),
                                                    base_url))

        _patch_chat(monkeypatch, handler)
        r = client.post(
            "/v1/chat/completions",
            headers=auth_headers,
            json={"model": "glm-4.6",
                  "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 200, r.text
        assert r.json()["choices"][0]["message"]["content"] == "from-b"
        assert calls[0] == "key-aaaa-1111"          # tried A first (priority 0)
        assert "key-bbbb-2222" in calls             # failed over to B

    def test_quota_exhausted_1308_advances_account(self, client, auth_headers, monkeypatch):
        """429/1308 marks A quota-exhausted and the next selection moves on."""
        calls = []

        async def handler(api_key, base_url, payload, stream):
            calls.append(api_key)
            if api_key == "key-aaaa-1111":
                return ZAIResult(response=make_response(429, ERROR_1308_BODY, base_url))
            return ZAIResult(response=make_response(200, make_chat_response("ok"),
                                                    base_url))

        _patch_chat(monkeypatch, handler)
        r = client.post(
            "/v1/chat/completions",
            headers=auth_headers,
            json={"model": "glm-4.6",
                  "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 200, r.text
        manager = client.app.state.account_manager
        assert manager.accounts["acc-a"].quota_exhausted is True
        # Sticky index advanced past the exhausted account.
        assert manager.get_current_account_id() != "acc-a"

    def test_fatal_error_returned_without_failover(self, client, auth_headers, monkeypatch):
        """A non-quota 400 is FATAL: returned immediately, no failover."""
        calls = []

        async def handler(api_key, base_url, payload, stream):
            calls.append(api_key)
            return ZAIResult(response=make_response(400, ERROR_BAD_REQUEST_BODY, base_url))

        _patch_chat(monkeypatch, handler)
        r = client.post(
            "/v1/chat/completions",
            headers=auth_headers,
            json={"model": "glm-4.6",
                  "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 400
        assert r.json()["error"]["type"] == "zai_api_error"
        assert len(calls) == 1  # no failover on fatal

    def test_network_error_fails_over(self, client, auth_headers, monkeypatch):
        """Pure network failure on A (no response) -> recoverable -> try B."""
        calls = []

        async def handler(api_key, base_url, payload, stream):
            calls.append(api_key)
            if api_key == "key-aaaa-1111":
                return ZAIResult(network_error="ConnectTimeout: upstream down")
            return ZAIResult(response=make_response(200, make_chat_response("recovered"),
                                                    base_url))

        _patch_chat(monkeypatch, handler)
        r = client.post(
            "/v1/chat/completions",
            headers=auth_headers,
            json={"model": "glm-4.6",
                  "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 200, r.text
        assert r.json()["choices"][0]["message"]["content"] == "recovered"
        assert "key-bbbb-2222" in calls

    def test_force_switch_via_admin(self, client, auth_headers):
        r = client.post("/admin/accounts/acc-c/switch", headers=auth_headers)
        assert r.status_code == 200
        assert r.json()["current_account_id"] == "acc-c"
        assert client.app.state.account_manager.get_current_account_id() == "acc-c"


# --- Circuit breaker (unit-level on AccountManager for deterministic timing) ---

class TestCircuitBreaker:
    @staticmethod
    def _mk_manager(tmp_path, accounts):
        creds = tmp_path / "accounts.json"
        creds.write_text(json.dumps(accounts), encoding="utf-8")
        state = tmp_path / "state.json"
        return AccountManager(str(creds), str(state))

    def test_open_then_half_open_after_cooldown(self, tmp_path, monkeypatch):
        """3 failures open the circuit; once cooldown elapses it half-opens."""
        async def run():
            mgr = self._mk_manager(tmp_path, [
                {"id": "a", "api_key": "k1", "priority": 0},
                {"id": "b", "api_key": "k2", "priority": 1},
            ])
            await mgr.load_credentials()

            async def noop_quota(account):
                account.quota_checked_at = time.time()
            monkeypatch.setattr(mgr, "_refresh_quota", noop_quota)

            # Disable probabilistic retry for deterministic skip behaviour.
            monkeypatch.setattr(config, "ACCOUNT_PROBABILISTIC_RETRY_CHANCE", 0.0)
            import zai.account_manager as am
            monkeypatch.setattr(am, "ACCOUNT_PROBABILISTIC_RETRY_CHANCE", 0.0)

            # Three consecutive recoverable failures on 'a'.
            for _ in range(3):
                await mgr.report_failure("a", ErrorType.RECOVERABLE, 500, "server")
            assert mgr.accounts["a"].failures == 3

            # Circuit OPEN: 'a' is cooling down -> selection skips to 'b'.
            picked = await mgr.get_next_account()
            assert picked.id == "b"

            listing = {x["id"]: x for x in mgr.list_accounts()}
            assert listing["a"]["circuit_state"] == "open"
            assert listing["a"]["cooldown_remaining_seconds"] > 0

            # Simulate cooldown elapse by backdating the last failure.
            effective = config.ACCOUNT_RECOVERY_TIMEOUT * (2 ** (3 - 1))
            mgr.accounts["a"].last_failure_time = time.time() - effective - 1

            # Observable half-open state once the cooldown window has elapsed.
            half = {x["id"]: x for x in mgr.list_accounts()}["a"]
            assert half["circuit_state"] == "half-open"
            assert half["cooldown_remaining_seconds"] == 0.0

            # 'a' is selectable again (half-open retry). Selection is sticky to
            # 'b' from the previous pick, so exclude 'b' (as the failover loop
            # would after 'b' is tried) to drive the ring walk back to 'a'.
            picked2 = await mgr.get_next_account(exclude_accounts={"b"})
            assert picked2.id == "a"

            # A success closes the circuit.
            await mgr.report_success("a")
            assert mgr.accounts["a"].failures == 0
            closed = {x["id"]: x for x in mgr.list_accounts()}["a"]
            assert closed["circuit_state"] == "closed"

        asyncio.run(run())

    def test_quota_aware_skip_at_96_percent(self, tmp_path, monkeypatch):
        """An account whose quota is at 96% (>= threshold) is skipped."""
        async def run():
            mgr = self._mk_manager(tmp_path, [
                {"id": "a", "api_key": "k1", "priority": 0},
                {"id": "b", "api_key": "k2", "priority": 1},
            ])
            await mgr.load_credentials()

            quotas = {"k1": near_exhausted_quota(), "k2": healthy_quota()}

            async def fake_fetch(self_monitor, api_key):
                return quotas[api_key]
            monkeypatch.setattr(
                "zai.usage_monitor.UsageMonitor.fetch_quota", fake_fetch
            )

            picked = await mgr.get_next_account()
            # 'a' at 96% weekly >= 95% threshold -> skipped in favour of 'b'.
            assert picked.id == "b"
            assert mgr.accounts["a"].quota_exhausted is True

        asyncio.run(run())


# ==================================================================================================
# E. Quota Monitoring
# ==================================================================================================

class TestQuotaMonitoring:
    def test_admin_accounts_returns_quota_after_refresh(self, client, auth_headers, gateway):
        gateway.quota_map["key-aaaa-1111"] = healthy_quota()
        # Force a refresh so quota snapshots are populated.
        assert client.post("/admin/accounts/refresh", headers=auth_headers).status_code == 200

        r = client.get("/admin/accounts", headers=auth_headers)
        assert r.status_code == 200
        data = r.json()
        acc_a = next(a for a in data["accounts"] if a["id"] == "acc-a")
        q = acc_a["quota"]
        assert q is not None
        assert q["plan"] == "pro"
        assert q["session"]["percentage"] == 15.0
        assert q["weekly"]["percentage"] == 20.0

    def test_quota_percentages_and_max(self, client):
        q = healthy_quota()
        assert q.session.percentage == 15.0
        assert q.weekly.percentage == 20.0
        # max_token_percentage uses the higher of session/weekly (excludes time).
        assert q.max_token_percentage == 20.0

    def test_searches_time_window_parsed(self, client):
        q = healthy_quota()
        assert q.time_limit is not None
        assert q.time_limit.kind == "time"
        assert q.time_limit.percentage == 45.0
        # Per-model usage details preserved.
        codes = {d["modelCode"] for d in q.time_limit.details}
        assert "search-prime" in codes

    def test_reset_timestamp_parsed_correctly(self, client):
        q = healthy_quota()
        assert q.session.next_reset_ms == 1770648402389
        # epoch seconds = ms / 1000.
        assert q.session.next_reset_epoch == pytest.approx(1770648402.389, abs=1e-3)

    def test_background_refresh_updates_quota(self, client, auth_headers, gateway):
        """refresh_all_quotas re-reads the (mocked) monitor and updates state."""
        manager = client.app.state.account_manager

        # Start healthy, then flip the source to near-exhausted and refresh.
        gateway.quota_map["key-aaaa-1111"] = healthy_quota()

        async def first():
            await manager.refresh_all_quotas()
        asyncio.run(first())
        assert manager.accounts["acc-a"].quota.max_token_percentage == 20.0
        assert manager.accounts["acc-a"].quota_exhausted is False

        gateway.quota_map["key-aaaa-1111"] = near_exhausted_quota()

        async def second():
            await manager.refresh_all_quotas()
        asyncio.run(second())
        assert manager.accounts["acc-a"].quota.max_token_percentage == 96.0
        assert manager.accounts["acc-a"].quota_exhausted is True


# ==================================================================================================
# F. Admin Endpoints
# ==================================================================================================

class TestAdminEndpoints:
    def test_list_accounts_masks_keys(self, client, auth_headers):
        r = client.get("/admin/accounts", headers=auth_headers)
        assert r.status_code == 200
        data = r.json()
        assert data["count"] == len(DEFAULT_ACCOUNTS)
        for a in data["accounts"]:
            assert "..." in a["api_key"] or a["api_key"] == "****"
            assert a["api_key"] not in ("key-aaaa-1111", "key-bbbb-2222")
            assert "circuit_state" in a
            assert "stats" in a

    def test_refresh_triggers_quota_fetch(self, client, auth_headers, gateway):
        gateway.quota_map["key-bbbb-2222"] = near_exhausted_quota()
        r = client.post("/admin/accounts/refresh", headers=auth_headers)
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "refreshed"
        acc_b = next(a for a in body["accounts"] if a["id"] == "acc-b")
        assert acc_b["quota"]["weekly"]["percentage"] == 96.0

    def test_switch_forces_sticky_index(self, client, auth_headers):
        r = client.post("/admin/accounts/acc-b/switch", headers=auth_headers)
        assert r.status_code == 200
        assert r.json()["current_account_id"] == "acc-b"

    def test_switch_next_advances(self, client, auth_headers):
        # Pin to A, then "next" should advance to B (priority order).
        client.post("/admin/accounts/acc-a/switch", headers=auth_headers)
        r = client.post("/admin/accounts/next/switch", headers=auth_headers)
        assert r.status_code == 200
        assert r.json()["current_account_id"] == "acc-b"

    def test_switch_unknown_account_404(self, client, auth_headers):
        r = client.post("/admin/accounts/does-not-exist/switch", headers=auth_headers)
        assert r.status_code == 404

    def test_add_new_account(self, client, auth_headers):
        r = client.post(
            "/admin/accounts",
            headers=auth_headers,
            json={"api_key": "key-dddd-4444", "name": "acc-d", "priority": 5},
        )
        assert r.status_code == 200, r.text
        assert r.json()["id"] == "acc-d"
        # It now appears in the listing.
        listing = client.get("/admin/accounts", headers=auth_headers).json()
        assert any(a["id"] == "acc-d" for a in listing["accounts"])

    def test_add_duplicate_key_conflict(self, client, auth_headers):
        r = client.post(
            "/admin/accounts",
            headers=auth_headers,
            json={"api_key": "key-aaaa-1111", "name": "dup"},
        )
        assert r.status_code == 409


# ==================================================================================================
# G. Dashboard
# ==================================================================================================

class TestDashboard:
    # The dashboard read views now require auth (signed session cookie OR the
    # admin Bearer header). Tests authenticate via the Bearer header, which
    # verify_dashboard_access accepts the same way HTMX/fetch calls do.
    def test_dashboard_page_renders_html(self, client, auth_headers):
        r = client.get("/dashboard", headers=auth_headers)
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/html")
        assert "dashboard" in r.text.lower()

    def test_dashboard_grid_lists_accounts(self, client, auth_headers):
        r = client.get("/dashboard/grid", headers=auth_headers)
        assert r.status_code == 200
        # Each account card carries its id in a data attribute.
        for acc in DEFAULT_ACCOUNTS:
            assert f'data-account-id="{acc["id"]}"' in r.text

    def test_dashboard_account_partial(self, client, auth_headers):
        r = client.get("/dashboard/partial/account/acc-a", headers=auth_headers)
        assert r.status_code == 200
        assert 'data-account-id="acc-a"' in r.text

    def test_dashboard_partial_unknown_404(self, client, auth_headers):
        r = client.get("/dashboard/partial/account/nope", headers=auth_headers)
        assert r.status_code == 404

    def test_dashboard_requires_auth(self, client):
        """Unauthenticated dashboard navigations are rejected (login prompt)."""
        for path in ("/dashboard", "/dashboard/grid",
                     "/dashboard/partial/account/acc-a"):
            r = client.get(path)
            assert r.status_code == 401, path

    def test_dashboard_bearer_auth_accepts_correct_key(self, client, proxy_key):
        """Regression (Round 11): the Bearer header must authorize against the
        dashboard via a constant-time compare (not ``==``). The correct key is
        accepted; wrong / near-miss keys are rejected."""
        # Correct key -> authorized.
        r = client.get("/dashboard", headers={"Authorization": f"Bearer {proxy_key}"})
        assert r.status_code == 200
        # Wrong key -> 401.
        r = client.get("/dashboard", headers={"Authorization": "Bearer wrong-key"})
        assert r.status_code == 401
        # Near-miss (same length, last byte differs) -> 401.
        miss = proxy_key[:-1] + ("x" if proxy_key[-1:] != "x" else "y")
        r = client.get("/dashboard", headers={"Authorization": f"Bearer {miss}"})
        assert r.status_code == 401
        # Prefix-only / empty bearer -> 401.
        r = client.get("/dashboard", headers={"Authorization": "Bearer"})
        assert r.status_code == 401

    def test_dashboard_login_sets_cookie_then_authorizes(self, client, proxy_key):
        """POST /dashboard/login with the proxy key authorizes via cookie."""
        bad = client.post("/dashboard/login", json={"api_key": "wrong"})
        assert bad.status_code == 401

        ok = client.post("/dashboard/login", json={"api_key": proxy_key})
        assert ok.status_code == 200
        page = client.get("/dashboard")
        assert page.status_code == 200

        client.post("/dashboard/logout")

    def test_dashboard_account_refresh_endpoint(self, client, auth_headers):
        """Per-account refresh hits POST /admin/accounts/{id}/refresh."""
        r = client.post("/admin/accounts/acc-a/refresh", headers=auth_headers)
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "refreshed"
        assert body["account"]["id"] == "acc-a"
        assert "current_account_id" in body

    def test_dashboard_stream_sse(self, client):
        """
        Drive the SSE handler's generator directly.

        The endpoint loops forever (5s heartbeat) and only stops on client
        disconnect, which the blocking TestClient transport cannot cancel
        cleanly. We invoke the route function with a Request, consume the first
        ``accounts`` frame, then close the async generator (cutting the
        post-yield sleep). This exercises the real handler deterministically
        without a wall-clock wait or a hung connection.
        """
        from starlette.requests import Request
        from routes.dashboard import dashboard_stream

        app = client.app

        async def drive():
            async def receive():
                return {"type": "http.request"}

            scope = {
                "type": "http", "method": "GET", "path": "/dashboard/stream",
                "headers": [], "query_string": b"", "app": app,
            }
            request = Request(scope, receive)
            response = await dashboard_stream(request)

            frames = []
            agen = response.body_iterator
            try:
                async for chunk in agen:
                    frames.append(
                        chunk if isinstance(chunk, bytes) else chunk.encode()
                    )
                    if any(b"event: accounts" in f for f in frames):
                        break
            finally:
                await agen.aclose()
            return b"".join(frames)

        buf = asyncio.run(drive())
        assert b"retry: 5000" in buf            # initial retry hint
        assert b"event: accounts" in buf
        payload_line = next(
            line for line in buf.split(b"\n") if line.startswith(b"data: ")
        )
        data = json.loads(payload_line[len(b"data: "):])
        assert "accounts" in data
        assert "current_account_id" in data
        assert isinstance(data["accounts"], list)


# ==================================================================================================
# H. Internal-error regression: generic 500, no exception/token leak
# ==================================================================================================
#
# Each generation route wraps its body in ``except Exception as e: ... raise
# HTTPException(500, "Internal Server Error") from e``. The exception text is
# logged server-side but MUST NOT reach the client: it can embed upstream
# fragments, file paths, attribute names or pieces of the account JWT. These
# tests pin that contract by raising an exception carrying a secret sentinel
# and asserting the response carries only the generic detail.

class TestInternalErrorNoLeak:
    def test_openai_default_route_internal_error_is_generic_500(self, client, auth_headers, monkeypatch):
        """Default OpenAI path: an unexpected exception from the upstream call
        surfaces as a fixed 500 with no exception internals in the body."""
        # Force the default (non-zcode-plan) path regardless of the env default.
        monkeypatch.setattr(openai_routes, "ROUTE_GENERATION_VIA_ZCODE_PLAN", False)

        async def handler(api_key, base_url, payload, stream):
            raise RuntimeError(f"decode failed for {_LEAK_SENTINEL}")

        _patch_chat(monkeypatch, handler)

        r = client.post(
            "/v1/chat/completions",
            headers=auth_headers,
            json={"model": "glm-4.6",
                  "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 500, r.text
        assert r.json()["detail"] == "Internal Server Error"
        # The exception text (and its embedded secret) must never reach the client.
        assert _LEAK_SENTINEL not in r.text
        # The proxy key itself must never echo back either.
        assert config.PROXY_API_KEY not in r.text

    def test_zcode_plan_route_internal_error_is_generic_500(self, client, auth_headers, monkeypatch):
        """zcode-plan path: an unexpected exception from generate_via_zcode_plan
        surfaces as a fixed 500 with no exception internals in the body."""

        async def boom(*args, **kwargs):
            raise RuntimeError(f"jwt fragment {_LEAK_SENTINEL} unparseable")

        monkeypatch.setattr(openai_routes, "generate_via_zcode_plan", boom)
        monkeypatch.setattr(openai_routes, "ROUTE_GENERATION_VIA_ZCODE_PLAN", True)

        r = client.post(
            "/v1/chat/completions",
            headers=auth_headers,
            json={"model": "glm-4.6",
                  "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 500, r.text
        assert r.json()["detail"] == "Internal Server Error"
        assert _LEAK_SENTINEL not in r.text
        assert config.PROXY_API_KEY not in r.text

    def test_anthropic_native_route_internal_error_is_generic_500(self, client, auth_headers, monkeypatch):
        """Anthropic-native path: an unexpected exception from the native request
        helper surfaces as a fixed 500 with no exception internals in the body."""

        async def boom(*args, **kwargs):
            raise RuntimeError(f"upstream fragment {_LEAK_SENTINEL} leaked")

        monkeypatch.setattr(anthropic_routes, "_native_anthropic_request", boom)

        r = client.post(
            "/v1/messages",
            headers=auth_headers,
            json={"model": "glm-4.6", "max_tokens": 128,
                  "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 500, r.text
        assert r.json()["detail"] == "Internal Server Error"
        assert _LEAK_SENTINEL not in r.text
        assert config.PROXY_API_KEY not in r.text
