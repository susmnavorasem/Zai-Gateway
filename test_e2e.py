# -*- coding: utf-8 -*-
"""End-to-end HTTP tests using FastAPI TestClient with a mocked Z.AI upstream."""
import os
os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")
import json

import pytest
import httpx
from fastapi.testclient import TestClient

import config


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Point account config at a temp file with two accounts.
    creds = tmp_path / "accounts.json"
    creds.write_text(json.dumps([
        {"id": "a", "api_key": "key-aaaa-1111", "priority": 0},
        {"id": "b", "api_key": "key-bbbb-2222", "priority": 1},
    ]), encoding="utf-8")
    state = tmp_path / "state.json"
    monkeypatch.setattr(config, "ACCOUNTS_CONFIG_FILE", str(creds))
    monkeypatch.setattr(config, "ACCOUNTS_STATE_FILE", str(state))

    # Reload modules that captured config values at import time is unnecessary;
    # account_manager reads config attributes lazily, but main passes the paths.
    import importlib
    import main as main_mod
    importlib.reload(main_mod)
    # Re-point reloaded main to temp paths (it imported names at module load).
    main_mod.ACCOUNTS_CONFIG_FILE = str(creds)
    main_mod.ACCOUNTS_STATE_FILE = str(state)

    # Stub quota so no real network call happens during selection.
    from zai.usage_monitor import AccountQuota
    async def fake_fetch(self, api_key):
        return AccountQuota(plan="pro", ok=True)
    monkeypatch.setattr("zai.usage_monitor.UsageMonitor.fetch_quota", fake_fetch)

    return main_mod


def _make_chat_response():
    return {
        "id": "chatcmpl-1", "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
    }


def test_models_requires_auth(client):
    with TestClient(client.app) as c:
        r = c.get("/v1/models")
        assert r.status_code == 401
        r2 = c.get("/v1/models", headers={"Authorization": f"Bearer {config.PROXY_API_KEY}"})
        assert r2.status_code == 200
        ids = [m["id"] for m in r2.json()["data"]]
        assert "glm-4.6" in ids


def test_chat_completion_success(client, monkeypatch):
    captured = {}
    async def fake_chat(self, base_url, payload, stream):
        from zai.client import ZAIResult
        captured["base_url"] = base_url
        captured["model"] = payload["model"]
        body = json.dumps(_make_chat_response()).encode()
        req = httpx.Request("POST", base_url + "/chat/completions")
        resp = httpx.Response(200, content=body, request=req)
        return ZAIResult(response=resp)
    monkeypatch.setattr("zai.client.ZAIClient.chat_completion", fake_chat)

    with TestClient(client.app) as c:
        r = c.post("/v1/chat/completions",
                   headers={"Authorization": f"Bearer {config.PROXY_API_KEY}"},
                   json={"model": "glm-4.6", "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 200, r.text
        assert r.json()["choices"][0]["message"]["content"] == "hello"
        # Text routed to coding endpoint.
        assert captured["base_url"] == config.ZAI_CODING_BASE_URL.rstrip("/")
        assert captured["model"] == "glm-4.6"


def test_chat_vision_routes_to_general(client, monkeypatch):
    captured = {}
    async def fake_chat(self, base_url, payload, stream):
        from zai.client import ZAIResult
        captured["base_url"] = base_url
        captured["model"] = payload["model"]
        body = json.dumps(_make_chat_response()).encode()
        req = httpx.Request("POST", base_url + "/chat/completions")
        return ZAIResult(response=httpx.Response(200, content=body, request=req))
    monkeypatch.setattr("zai.client.ZAIClient.chat_completion", fake_chat)

    with TestClient(client.app) as c:
        r = c.post("/v1/chat/completions",
                   headers={"Authorization": f"Bearer {config.PROXY_API_KEY}"},
                   json={"model": "glm-4.6", "messages": [{"role": "user", "content": [
                       {"type": "text", "text": "what"},
                       {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
                   ]}]})
        assert r.status_code == 200, r.text
        assert captured["base_url"] == config.ZAI_GENERAL_BASE_URL.rstrip("/")
        assert captured["model"] == config.DEFAULT_VISION_MODEL


def test_failover_on_recoverable(client, monkeypatch):
    calls = []
    async def fake_chat(self, base_url, payload, stream):
        from zai.client import ZAIResult
        calls.append(self._api_key)
        req = httpx.Request("POST", base_url + "/chat/completions")
        if self._api_key == "key-aaaa-1111":
            # First account: 429 quota -> recoverable.
            body = json.dumps({"error": {"message": "rate", "code": "1305"}}).encode()
            return ZAIResult(response=httpx.Response(429, content=body, request=req))
        body = json.dumps(_make_chat_response()).encode()
        return ZAIResult(response=httpx.Response(200, content=body, request=req))
    monkeypatch.setattr("zai.client.ZAIClient.chat_completion", fake_chat)

    with TestClient(client.app) as c:
        r = c.post("/v1/chat/completions",
                   headers={"Authorization": f"Bearer {config.PROXY_API_KEY}"},
                   json={"model": "glm-4.6", "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 200, r.text
        # Tried account a first, failed over to b.
        assert calls[0] == "key-aaaa-1111"
        assert "key-bbbb-2222" in calls


def test_fatal_error_returned(client, monkeypatch):
    async def fake_chat(self, base_url, payload, stream):
        from zai.client import ZAIResult
        req = httpx.Request("POST", base_url + "/chat/completions")
        body = json.dumps({"error": {"message": "bad request", "code": "invalid"}}).encode()
        return ZAIResult(response=httpx.Response(400, content=body, request=req))
    monkeypatch.setattr("zai.client.ZAIClient.chat_completion", fake_chat)

    with TestClient(client.app) as c:
        r = c.post("/v1/chat/completions",
                   headers={"Authorization": f"Bearer {config.PROXY_API_KEY}"},
                   json={"model": "glm-4.6", "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 400
        assert r.json()["error"]["type"] == "zai_api_error"


def test_admin_accounts_and_switch(client, monkeypatch):
    with TestClient(client.app) as c:
        h = {"Authorization": f"Bearer {config.PROXY_API_KEY}"}
        r = c.get("/admin/accounts", headers=h)
        assert r.status_code == 200
        data = r.json()
        assert data["count"] == 2
        assert all("..." in a["api_key"] for a in data["accounts"])
        # Force switch to b.
        r2 = c.post("/admin/accounts/b/switch", headers=h)
        assert r2.status_code == 200
        assert r2.json()["current_account_id"] == "b"
        # Unknown account -> 404.
        r3 = c.post("/admin/accounts/zzz/switch", headers=h)
        assert r3.status_code == 404


def test_anthropic_vision_non_stream(client, monkeypatch):
    async def fake_chat(self, base_url, payload, stream):
        from zai.client import ZAIResult
        req = httpx.Request("POST", base_url + "/chat/completions")
        body = json.dumps(_make_chat_response()).encode()
        return ZAIResult(response=httpx.Response(200, content=body, request=req))
    monkeypatch.setattr("zai.client.ZAIClient.chat_completion", fake_chat)

    with TestClient(client.app) as c:
        r = c.post("/v1/messages",
                   headers={"x-api-key": config.PROXY_API_KEY},
                   json={"model": "glm-4.6", "max_tokens": 100, "messages": [
                       {"role": "user", "content": [
                           {"type": "text", "text": "describe"},
                           {"type": "image", "source": {"type": "base64",
                            "media_type": "image/png", "data": "AAAA"}},
                       ]}]})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["type"] == "message"
        assert body["content"][0]["text"] == "hello"
