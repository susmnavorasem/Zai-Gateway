# -*- coding: utf-8 -*-

"""
Shared fixtures and realistic Z.AI mock data for the ZAI Gateway integration
tests.

Design notes
------------
* The gateway app reads ``ACCOUNTS_CONFIG_FILE`` / ``ACCOUNTS_STATE_FILE`` from
  the ``main`` module namespace at lifespan startup. We therefore write a temp
  ``accounts.json``, repoint both ``config`` and the (reloaded) ``main`` module
  at it, and let the FastAPI lifespan load it.
* Account selection (`AccountManager.get_next_account`) calls
  ``UsageMonitor.fetch_quota`` on first/stale use. We stub that at the class
  level so NO real network quota call happens; tests drive per-account quota
  through ``quota_map`` keyed by api_key.
* Upstream Z.AI traffic is mocked at two boundaries:
    - ``ZAIClient.chat_completion``  -> OpenAI chat + vision (General API) path.
    - ``respx`` over the shared httpx client -> Anthropic-native ``/v1/messages``
      passthrough path (which does NOT go through ZAIClient).

All upstream mocking is deterministic: no sleeps, no real sockets, no retries
around timing. Circuit-breaker timing is driven by manipulating account state
directly rather than wall-clock waits.
"""

import importlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

os.environ.setdefault('PROXY_API_KEY', 'test-proxy-key-for-ci-only')

# Ensure the gateway package root is importable regardless of pytest CWD.
_GATEWAY_ROOT = Path(__file__).resolve().parents[2]
if str(_GATEWAY_ROOT) not in sys.path:
    sys.path.insert(0, str(_GATEWAY_ROOT))

import config  # noqa: E402
from zai.usage_monitor import parse_quota_response, AccountQuota  # noqa: E402


# ==================================================================================================
# Realistic Z.AI mock payloads
# ==================================================================================================

# Quota response as observed from Z.AI's monitor endpoint:
#   session  = TOKENS_LIMIT unit=3 (5h rolling)
#   weekly   = TOKENS_LIMIT unit=6 (7d rolling)
#   searches = TIME_LIMIT (monthly web/tool calls), with per-model usageDetails
REALISTIC_QUOTA_PAYLOAD = {
    "code": 200,
    "success": True,
    "data": {
        "level": "pro",
        "limits": [
            {
                "type": "TOKENS_LIMIT", "unit": 3, "number": 5,
                "usage": 800000000, "currentValue": 127694464,
                "remaining": 672305536, "percentage": 15,
                "nextResetTime": 1770648402389,
            },
            {
                "type": "TOKENS_LIMIT", "unit": 6, "number": 7,
                "usage": 5600000000, "currentValue": 1120000000,
                "remaining": 4480000000, "percentage": 20,
                "nextResetTime": 1771080000000,
            },
            {
                "type": "TIME_LIMIT", "unit": 5, "number": 1,
                "usage": 4000, "currentValue": 1828, "remaining": 2172,
                "percentage": 45, "nextResetTime": 1772640000000,
                "usageDetails": [
                    {"modelCode": "search-prime", "usage": 1433},
                    {"modelCode": "search-std", "usage": 395},
                ],
            },
        ],
    },
}

# A near-exhausted account: weekly token window at 96% (>= 95% switch threshold).
NEAR_EXHAUSTED_QUOTA_PAYLOAD = {
    "code": 200,
    "success": True,
    "data": {
        "level": "pro",
        "limits": [
            {
                "type": "TOKENS_LIMIT", "unit": 3, "number": 5,
                "usage": 800000000, "currentValue": 200000000,
                "remaining": 600000000, "percentage": 25,
                "nextResetTime": 1770648402389,
            },
            {
                "type": "TOKENS_LIMIT", "unit": 6, "number": 7,
                "usage": 5600000000, "currentValue": 5376000000,
                "remaining": 224000000, "percentage": 96,
                "nextResetTime": 1771080000000,
            },
        ],
    },
}

# Z.AI rate / concurrency limit (HTTP 429, business code 1305).
ERROR_1305_BODY = {
    "error": {"code": "1305", "message": "API rate limit / concurrency exceeded"}
}

# Z.AI quota exhausted (business code 1308). Returned with HTTP 429.
ERROR_1308_BODY = {
    "error": {"code": "1308", "message": "Account quota exhausted for this period"}
}

# A genuinely fatal, non-quota client error (HTTP 400, no quota marker).
ERROR_BAD_REQUEST_BODY = {
    "error": {"code": "invalid_request", "message": "malformed messages array"}
}


def healthy_quota() -> AccountQuota:
    """An AccountQuota well below the switch threshold (session 15%, weekly 20%)."""
    return parse_quota_response(REALISTIC_QUOTA_PAYLOAD)


def near_exhausted_quota() -> AccountQuota:
    """An AccountQuota at/above the switch threshold (weekly 96%)."""
    return parse_quota_response(NEAR_EXHAUSTED_QUOTA_PAYLOAD)


def make_chat_response(content: str = "hello", model: str = "glm-4.6") -> dict:
    """Build a non-streaming OpenAI chat.completion body."""
    return {
        "id": "chatcmpl-test-1",
        "object": "chat.completion",
        "created": 1770000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11},
    }


def make_openai_sse(content: str = "hello") -> bytes:
    """Build an OpenAI-style chat.completion.chunk SSE byte stream."""
    chunks = [
        {
            "id": "chatcmpl-test-1", "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"role": "assistant"},
                         "finish_reason": None}],
        },
        {
            "id": "chatcmpl-test-1", "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": content},
                         "finish_reason": None}],
        },
        {
            "id": "chatcmpl-test-1", "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
    ]
    lines = "".join(
        f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks
    )
    lines += "data: [DONE]\n\n"
    return lines.encode("utf-8")


def make_anthropic_message(text: str = "hello", model: str = "glm-4.6") -> dict:
    """Build a native Anthropic Messages response body."""
    return {
        "id": "msg_test_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 9, "output_tokens": 2},
    }


def make_anthropic_sse(text: str = "hello") -> bytes:
    """Build a native Anthropic Messages SSE byte stream."""
    events = [
        ("message_start", {
            "type": "message_start",
            "message": {
                "id": "msg_test_1", "type": "message", "role": "assistant",
                "model": "glm-4.6", "content": [], "stop_reason": None,
                "usage": {"input_tokens": 9, "output_tokens": 0},
            },
        }),
        ("content_block_start", {
            "type": "content_block_start", "index": 0,
            "content_block": {"type": "text", "text": ""},
        }),
        ("content_block_delta", {
            "type": "content_block_delta", "index": 0,
            "delta": {"type": "text_delta", "text": text},
        }),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 2},
        }),
        ("message_stop", {"type": "message_stop"}),
    ]
    out = "".join(
        f"event: {e}\ndata: {json.dumps(d, ensure_ascii=False)}\n\n"
        for e, d in events
    )
    return out.encode("utf-8")


def make_response(status: int, body: dict, base_url: str = "https://api.z.ai"):
    """Build an httpx.Response for a mocked ZAIClient.chat_completion result."""
    req = httpx.Request("POST", f"{base_url}/chat/completions")
    return httpx.Response(
        status, content=json.dumps(body).encode("utf-8"), request=req
    )


# ==================================================================================================
# Account / app fixtures
# ==================================================================================================

# Three accounts at distinct priorities so sequential rotation is deterministic.
DEFAULT_ACCOUNTS = [
    {"id": "acc-a", "api_key": "key-aaaa-1111", "priority": 0},
    {"id": "acc-b", "api_key": "key-bbbb-2222", "priority": 1},
    {"id": "acc-c", "api_key": "key-cccc-3333", "priority": 2},
]


@pytest.fixture
def proxy_key() -> str:
    """The Bearer/x-api-key value clients must present."""
    return config.PROXY_API_KEY


@pytest.fixture
def auth_headers(proxy_key) -> dict:
    """OpenAI-style Authorization header."""
    return {"Authorization": f"Bearer {proxy_key}"}


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    """
    A freshly reloaded ``main`` module wired to a temp accounts file.

    Returns a namespace with:
        .main        -> the reloaded main module (.app is the FastAPI app)
        .app         -> the FastAPI app
        .accounts    -> the account dicts written to disk
        .quota_map   -> {api_key: AccountQuota} consulted by the stubbed monitor
                        (defaults to a healthy quota for unknown keys)
        .creds_file  -> path to the temp accounts.json
    """
    creds = tmp_path / "accounts.json"
    creds.write_text(json.dumps(DEFAULT_ACCOUNTS), encoding="utf-8")
    state = tmp_path / "accounts_state.json"

    monkeypatch.setattr(config, "ACCOUNTS_CONFIG_FILE", str(creds))
    monkeypatch.setattr(config, "ACCOUNTS_STATE_FILE", str(state))

    import main as main_mod
    importlib.reload(main_mod)
    # main imported the path names at module-load; repoint the reloaded copy.
    main_mod.ACCOUNTS_CONFIG_FILE = str(creds)
    main_mod.ACCOUNTS_STATE_FILE = str(state)

    # Per-account quota registry; default healthy so selection never blocks.
    quota_map: dict = {}

    async def fake_fetch_quota(self, api_key):
        return quota_map.get(api_key, healthy_quota())

    monkeypatch.setattr(
        "zai.usage_monitor.UsageMonitor.fetch_quota", fake_fetch_quota
    )

    return SimpleNamespace(
        main=main_mod,
        app=main_mod.app,
        accounts=list(DEFAULT_ACCOUNTS),
        quota_map=quota_map,
        creds_file=creds,
        state_file=state,
    )


@pytest.fixture
def client(gateway):
    """
    An entered FastAPI TestClient (runs lifespan: shared client + manager).

    Importing TestClient is deferred to fixture call time so a broken global
    interpreter never breaks collection of unrelated modules.
    """
    from fastapi.testclient import TestClient

    with TestClient(gateway.app) as c:
        yield c
