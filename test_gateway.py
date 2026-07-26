# -*- coding: utf-8 -*-
"""Functional tests for ZAI Gateway core logic. Run with the kiro venv pytest."""
import os
os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")
import asyncio
import json
import time


from zai.account_errors import classify_error, is_quota_error, ErrorType
from zai.usage_monitor import parse_quota_response
from zai.model_router import route, messages_have_images
from zai.converters_core import (
    sanitize_json_schema, anthropic_image_to_openai, openai_tool_to_dict,
    coerce_arguments_to_str,
)
from zai.converters_openai import build_zai_payload
from zai.converters_anthropic import (
    build_zai_payload_from_anthropic, openai_response_to_anthropic,
)
from zai.account_manager import AccountManager
import config


# ---------------- error classification ----------------

def test_classify_recoverable():
    assert classify_error(401, None) == ErrorType.RECOVERABLE
    assert classify_error(403, None) == ErrorType.RECOVERABLE
    assert classify_error(402, None) == ErrorType.RECOVERABLE
    assert classify_error(429, None) == ErrorType.RECOVERABLE
    assert classify_error(500, None) == ErrorType.RECOVERABLE
    assert classify_error(503, None) == ErrorType.RECOVERABLE
    assert classify_error(400, "insufficient balance") == ErrorType.RECOVERABLE

def test_classify_fatal():
    assert classify_error(400, "bad json") == ErrorType.FATAL
    assert classify_error(404, None) == ErrorType.FATAL
    assert classify_error(422, None) == ErrorType.FATAL

def test_is_quota_error():
    # 402 and explicit quota wording are true exhaustion signals.
    assert is_quota_error(402, None) is True
    assert is_quota_error(400, "quota exceeded") is True
    assert is_quota_error(500, None) is False
    # M2: a bare 429 / rate-limit is NOT quota exhaustion (cooldown only).
    assert is_quota_error(429, None) is False
    assert is_quota_error(400, "1305 rate limit") is False
    # ...but a 429 that explicitly mentions quota IS exhaustion.
    assert is_quota_error(429, "quota exceeded") is True


def test_is_rate_limit_error():
    from zai.account_errors import is_rate_limit_error
    assert is_rate_limit_error(429, None) is True
    assert is_rate_limit_error(400, "1305 concurrency limit") is True
    assert is_rate_limit_error(429, "quota exceeded") is False
    assert is_rate_limit_error(402, None) is False


# ---------------- quota parsing ----------------

def test_parse_quota_session_weekly_time():
    payload = {"data": {"level": "pro", "limits": [
        {"type": "TOKENS_LIMIT", "unit": 3, "number": 5, "usage": 800000000,
         "currentValue": 127694464, "remaining": 672305536, "percentage": 15,
         "nextResetTime": 1770648402389},
        {"type": "TOKENS_LIMIT", "unit": 6, "number": 7, "usage": 800000000,
         "currentValue": 760000000, "remaining": 40000000, "percentage": 95},
        {"type": "TIME_LIMIT", "unit": 5, "number": 1, "usage": 4000,
         "currentValue": 1828, "remaining": 2172, "percentage": 45,
         "usageDetails": [{"modelCode": "search-prime", "usage": 1433}]},
    ]}}
    q = parse_quota_response(payload)
    assert q.plan == "pro"
    assert q.session is not None and q.session.percentage == 15.0
    assert q.weekly is not None and q.weekly.percentage == 95.0
    assert q.time_limit is not None and q.time_limit.kind == "time"
    # max token percentage uses session+weekly, excludes time -> 95
    assert q.max_token_percentage == 95.0
    assert q.session.next_reset_ms == 1770648402389
    assert q.to_dict()["weekly"]["remaining"] == 40000000


# ---------------- model routing ----------------

def test_route_text_to_coding():
    d = route("glm-4.6", [{"role": "user", "content": "hi"}])
    assert d.api == "coding" and d.is_vision is False
    assert d.base_url == config.ZAI_CODING_BASE_URL.rstrip("/")
    assert d.model == "glm-4.6"

def test_route_explicit_vision_to_general():
    d = route("glm-4.6v", [{"role": "user", "content": "hi"}])
    assert d.api == "general" and d.is_vision is True
    assert d.base_url == config.ZAI_GENERAL_BASE_URL.rstrip("/")

def test_route_images_upgrade_to_vision():
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "what is this"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]}]
    assert messages_have_images(msgs) is True
    d = route("glm-4.6", msgs)
    assert d.is_vision is True and d.model == config.DEFAULT_VISION_MODEL

def test_route_anthropic_text_base():
    d = route("glm-4.6", [{"role": "user", "content": "hi"}], anthropic=True)
    assert d.api == "anthropic"
    assert d.base_url == config.ZAI_ANTHROPIC_BASE_URL.rstrip("/")


# ---------------- converters_core ----------------

def test_sanitize_drops_empty_required():
    s = sanitize_json_schema({"type": "object", "required": [], "properties": {"a": {"type": "string"}}})
    assert "required" not in s
    assert s["properties"]["a"]["type"] == "string"

def test_anthropic_image_base64_to_openai():
    blk = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "ABC"}}
    out = anthropic_image_to_openai(blk)
    assert out["type"] == "image_url"
    assert out["image_url"]["url"] == "data:image/png;base64,ABC"

def test_openai_tool_flat_and_standard():
    std = openai_tool_to_dict({"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}})
    assert std["function"]["name"] == "f"
    flat = openai_tool_to_dict({"name": "g", "input_schema": {"type": "object"}})
    assert flat["function"]["name"] == "g"

def test_coerce_arguments():
    assert coerce_arguments_to_str({"a": 1}) == '{"a": 1}'
    assert coerce_arguments_to_str("{}") == "{}"
    assert coerce_arguments_to_str(None) == "{}"


# ---------------- converters_openai ----------------

class _Obj:
    def __init__(self, **kw): self.__dict__.update(kw)
    def model_dump(self, exclude_none=False):
        d = dict(self.__dict__)
        return {k: v for k, v in d.items() if not (exclude_none and v is None)}

def test_build_openai_payload_passthrough_images():
    req = _Obj(
        messages=[_Obj(role="user", content=[
            {"type": "text", "text": "hi"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
        ])],
        stream=True, temperature=0.5, top_p=None, max_tokens=100,
        max_completion_tokens=None, stop=None, tools=None, reasoning_effort="high",
    )
    p = build_zai_payload(req, "glm-4.6v")
    assert p["model"] == "glm-4.6v"
    assert p["stream"] is True
    assert p["temperature"] == 0.5
    assert p["max_tokens"] == 100
    assert p["thinking"] == {"type": "enabled"}
    # image_url preserved natively (no conversion)
    content = p["messages"][0]["content"]
    assert any(b.get("type") == "image_url" for b in content)


# ---------------- converters_anthropic ----------------

def test_anthropic_to_zai_and_back():
    req = _Obj(
        model="glm-4.6", max_tokens=512, stream=False,
        system="be helpful", temperature=0.2, top_p=None, top_k=None,
        stop_sequences=None, tools=None, tool_choice=None, thinking=None,
        messages=[_Obj(role="user", content="hello")],
    )
    p = build_zai_payload_from_anthropic(req, "glm-4.6")
    assert p["messages"][0]["role"] == "system"
    assert p["messages"][1]["content"] == "hello"
    assert p["max_tokens"] == 512

    openai_resp = {
        "id": "cmpl-1", "choices": [{"message": {"content": "hi there"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
    }
    a = openai_response_to_anthropic(openai_resp, "glm-4.6")
    assert a["type"] == "message" and a["role"] == "assistant"
    assert a["content"][0]["text"] == "hi there"
    assert a["stop_reason"] == "end_turn"
    assert a["usage"]["input_tokens"] == 5


def test_anthropic_tool_use_roundtrip():
    openai_resp = {
        "id": "x", "choices": [{"message": {"content": None, "tool_calls": [
            {"id": "call_1", "function": {"name": "search", "arguments": '{"q": "z"}'}}
        ]}, "finish_reason": "tool_calls"}], "usage": {},
    }
    a = openai_response_to_anthropic(openai_resp, "glm-4.6")
    assert a["stop_reason"] == "tool_use"
    tu = [b for b in a["content"] if b["type"] == "tool_use"][0]
    assert tu["name"] == "search" and tu["input"] == {"q": "z"}


# ---------------- account manager: sequential rotation + circuit + quota ----------------

def _mk_manager(tmp_path, accounts):
    creds = tmp_path / "accounts.json"
    creds.write_text(json.dumps(accounts), encoding="utf-8")
    state = tmp_path / "state.json"
    return AccountManager(str(creds), str(state))

def test_sequential_rotation_on_exhaustion(tmp_path):
    async def run():
        mgr = _mk_manager(tmp_path, [
            {"id": "a", "api_key": "k1", "priority": 0},
            {"id": "b", "api_key": "k2", "priority": 1},
        ])
        await mgr.load_credentials()
        # Avoid real network quota calls.
        async def noop_quota(account): account.quota_checked_at = time.time()
        mgr._refresh_quota = noop_quota  # type: ignore

        first = await mgr.get_next_account()
        assert first.id == "a"  # priority 0 first
        # Same account returned repeatedly (sticky, not round-robin).
        again = await mgr.get_next_account()
        assert again.id == "a"
        # Mark quota-exhausted -> should advance to b.
        await mgr.report_failure("a", ErrorType.RECOVERABLE, 429, "quota", quota_exhausted=True)
        nxt = await mgr.get_next_account()
        assert nxt.id == "b"
    asyncio.run(run())

def test_circuit_breaker_skips_failed(tmp_path):
    async def run():
        mgr = _mk_manager(tmp_path, [
            {"id": "a", "api_key": "k1", "priority": 0},
            {"id": "b", "api_key": "k2", "priority": 1},
        ])
        await mgr.load_credentials()
        async def noop_quota(account): account.quota_checked_at = time.time()
        mgr._refresh_quota = noop_quota  # type: ignore
        # Force a fresh failure on 'a' so it is in cooldown.
        await mgr.report_failure("a", ErrorType.RECOVERABLE, 500, "server")
        # Disable probabilistic retry for determinism.
        config.ACCOUNT_PROBABILISTIC_RETRY_CHANCE = 0.0
        import zai.account_manager as am
        am.ACCOUNT_PROBABILISTIC_RETRY_CHANCE = 0.0
        acc = await mgr.get_next_account()
        assert acc.id == "b"  # a is cooling down, skipped
    asyncio.run(run())

def test_force_switch_and_list(tmp_path):
    async def run():
        mgr = _mk_manager(tmp_path, [
            {"id": "a", "api_key": "key12345", "priority": 0},
            {"id": "b", "api_key": "key67890", "priority": 1},
        ])
        await mgr.load_credentials()
        cur = await mgr.force_switch("b")
        assert cur == "b"
        assert mgr.get_current_account_id() == "b"
        listing = mgr.list_accounts()
        assert len(listing) == 2
        # secrets masked
        assert all("..." in a["api_key"] or a["api_key"] == "****" for a in listing)
        nxt = await mgr.force_switch("next")
        assert nxt == "a"
    asyncio.run(run())
