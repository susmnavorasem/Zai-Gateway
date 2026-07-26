# -*- coding: utf-8 -*-

"""Unit tests for the zcode-plan generation request builder."""

import config
from zai import zcode_plan as zp


def test_generation_url_is_zcode_plan_anthropic_messages():
    url = zp.build_generation_url()
    assert url == config.ZCODE_PLAN_ANTHROPIC_BASE_URL.rstrip("/") + "/v1/messages"
    # Must target the zcode.z.ai zcode-plan backend, NOT api.z.ai.
    assert "zcode.z.ai/api/v1/zcode-plan/anthropic" in url
    assert "api.z.ai" not in url


def test_base_url_override():
    url = zp.build_generation_url("https://example.test/zp")
    assert url == "https://example.test/zp/v1/messages"


def test_identity_headers_match_desktop_client():
    h = zp.build_identity_headers("3.1.2")
    # Desktop appends the Vercel AI SDK UA suffix (captured live 2026-06-23).
    assert h["User-Agent"] == "ZCode/3.1.2 ai-sdk/provider-utils/4.0.27 runtime/node.js/24"
    assert h["X-ZCode-App-Version"] == "3.1.2"
    assert h["X-ZCode-Agent"] == "glm"
    assert h["X-Title"].startswith("Z Code@")
    assert h["HTTP-Referer"] == config.ZCODE_IDENTITY_REFERER


def test_build_headers_uses_jwt_as_bearer_and_anthropic_version():
    h = zp.build_headers("the-zcode-jwt", include_trace=False)
    assert h["Authorization"] == "Bearer the-zcode-jwt"
    assert h["anthropic-version"] == "2023-06-01"
    assert h["Content-Type"] == "application/json"
    # No captcha token supplied -> header absent.
    assert "x-aliyun-captcha-verify-param" not in h


def test_build_headers_includes_captcha_when_provided():
    tok = zp.CaptchaToken(verify_param="VP123", region="sgp")
    h = zp.build_headers("jwt", captcha=tok)
    assert h["x-aliyun-captcha-verify-param"] == "VP123"
    assert h["x-aliyun-captcha-verify-region"] == "sgp"


def test_build_headers_sends_x_api_key_mirroring_desktop():
    """The desktop client sends the zcode-plan JWT BOTH as the Authorization
    Bearer token AND as the Anthropic-style x-api-key header. Omitting
    x-api-key is the likely root cause of the historical 3012/405 rejections.
    Captured live 2026-06-23."""
    h = zp.build_headers("the-zcode-jwt")
    assert h["x-api-key"] == "the-zcode-jwt"
    assert h["Authorization"] == "Bearer the-zcode-jwt"


def test_build_headers_trace_ids_present_and_unique():
    h1 = zp.build_headers("jwt")
    h2 = zp.build_headers("jwt")
    for k in ("x-request-id", "x-zcode-trace-id", "x-query-id", "x-session-id"):
        assert k in h1
    assert h1["x-request-id"] != h2["x-request-id"]
    # Desktop sends bare UUIDs for all trace ids (captured live 2026-06-23);
    # the previous `query_<uuid>` form was a fingerprint delta.
    import uuid as _uuid
    _uuid.UUID(h1["x-query-id"])  # must parse as a UUID
    assert "-" in h1["x-query-id"]


def test_inject_system_blocks_prepends_identity_and_keeps_user_string():
    body = {"model": "glm-5.2", "messages": [], "system": "be concise"}
    out = zp.inject_system_blocks(body)
    assert len(out["system"]) == 3
    assert out["system"][0]["text"] == "You are ZCode, an interactive coding agent"
    assert out["system"][-1] == {"type": "text", "text": "be concise"}


def test_inject_system_blocks_no_existing_system():
    out = zp.inject_system_blocks({"model": "glm-5.2", "messages": []})
    assert len(out["system"]) == 2
    assert out["system"][0]["text"].startswith("You are ZCode")


def test_inject_system_blocks_preserves_user_block_list_and_cache_control():
    body = {
        "system": [
            {"type": "text", "text": "u1", "cache_control": {"type": "ephemeral"}},
            "u2",
        ],
        "messages": [],
    }
    out = zp.inject_system_blocks(body)
    # 2 official + 2 user.
    assert len(out["system"]) == 4
    assert out["system"][2] == {"type": "text", "text": "u1", "cache_control": {"type": "ephemeral"}}
    assert out["system"][3] == {"type": "text", "text": "u2"}


def test_system_blocks_contain_exact_em_dash():
    # The desktop bundle uses U+2014 (em dash); the gateway inspects these.
    assert "\u2014" in zp.ZCODE_SYSTEM_BLOCKS[1]["text"]


def test_route_generation_flag_defaults_off():
    # A bare host re-point without a captcha solver makes generation worse
    # (403 code 3007 vs the prior 401), so the flag must default OFF.
    assert config.ROUTE_GENERATION_VIA_ZCODE_PLAN is False