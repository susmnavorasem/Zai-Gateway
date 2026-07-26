# -*- coding: utf-8 -*-

"""
Unit tests for the HTTP-200 business-error detection (zcode-plan upstream quirk).

Root cause being guarded against: the zcode-plan Anthropic backend returns HTTP
200 with a JSON body ``{"code": <int>, "msg": "..."}`` (e.g. 1005 "exceed quota
limit") instead of a real Anthropic Messages object. Because the route handlers
branch on ``status_code == 200`` as "success", that body used to reach the
Anthropic->OpenAI converter, which found no content/usage/id and emitted a
synthetic ``{content: null, usage: 0, id: chatcmpl-<uuid>}`` -- a silent,
malformed "success". These tests pin the behavior of
``zai.account_errors.detect_200_business_error`` (and friends) on the REAL
captured body shape, plus the streaming variant in routes/openai.py.
"""

import os

os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

from routes.openai import (  # noqa: E402
    _openai_sse_from_anthropic_stream,
    _try_parse_business_error,
)
from zai.account_errors import (  # noqa: E402
    ErrorType,
    classify_business_error,
    detect_200_business_error,
    is_business_quota_error,
)


# --------------------------------------------------------------------------
# detect_200_business_error on the REAL captured body shape
# --------------------------------------------------------------------------

def test_detect_quota_exhausted_body_1005():
    """The exact body captured live on 2026-06-23: a 200 + business-error
    envelope for quota exhaustion. Must be detected as an error, not passed
    through as a (null-content) success."""
    body = {"code": 1005, "msg": "exceed quota limit"}
    biz = detect_200_business_error(body)
    assert biz is not None
    msg, code, reason = biz
    assert code == 1005
    assert "exceed quota limit" in msg
    assert reason == "1005"


def test_detect_does_not_fire_on_real_anthropic_message():
    """A genuine Anthropic Messages object (typed "message" with content) must
    NOT be flagged as a business error -- even an empty-content turn."""
    # A normal text turn.
    assert detect_200_business_error({
        "id": "msg_1", "type": "message", "role": "assistant",
        "content": [{"type": "text", "text": "hi"}],
        "usage": {"input_tokens": 5, "output_tokens": 1},
    }) is None
    # An empty-content turn (tool-only / stop) is still a real message.
    assert detect_200_business_error({
        "id": "msg_2", "type": "message", "role": "assistant",
        "content": [], "stop_reason": "end_turn",
    }) is None


def test_detect_api_z_ai_error_shape():
    """The api.z.ai-style nested error envelope must also be detected."""
    body = {"error": {"code": 1113, "message": "insufficient balance"}}
    biz = detect_200_business_error(body)
    assert biz is not None
    msg, code, _reason = biz
    assert code == 1113
    assert "insufficient balance" in msg


def test_detect_ignores_unrelated_dict():
    """A dict that is neither a message nor an error envelope is left alone."""
    assert detect_200_business_error({"foo": "bar"}) is None
    assert detect_200_business_error({}) is None
    assert detect_200_business_error("not a dict") is None


# --------------------------------------------------------------------------
# Classification of the detected business error (drives failover)
# --------------------------------------------------------------------------

def test_classify_quota_codes_are_recoverable_and_quota():
    """1005/1308/1113 are genuine quota exhaustion: RECOVERABLE (rotate) and
    must set the quota-exhausted flag so the account is deprioritized."""
    for code in (1005, 1308, 1113):
        assert classify_business_error("1005", code) == ErrorType.RECOVERABLE
        assert is_business_quota_error("1005", code) is True


def test_classify_rate_limit_is_recoverable_not_quota():
    """1305 is a transient concurrency/rate limit: RECOVERABLE but NOT a quota
    exhaustion (must not permanently flag the account)."""
    assert classify_business_error("1305", 1305) == ErrorType.RECOVERABLE
    assert is_business_quota_error("1305", 1305) is False


def test_classify_param_error_is_fatal():
    """3001 is a request-shape problem (the request itself is bad): FATAL, so
    we return to the client instead of pointlessly rotating accounts."""
    assert classify_business_error("3001", 3001) == ErrorType.FATAL


# --------------------------------------------------------------------------
# Streaming variant: a 200 + business-error body (no SSE framing) is surfaced
# as a terminal error chunk instead of an empty stream.
# --------------------------------------------------------------------------

class _BusinessErrorStream:
    """Models the upstream returning HTTP 200 with a single JSON business-error
    body (NOT an SSE stream) -- the exact symptom: code 1005, quota exhausted."""

    def __init__(self, body: bytes):
        self._body = body
        self.closed = False

    async def aiter_bytes(self):
        yield self._body

    async def aclose(self):
        self.closed = True


async def _collect(gen):
    out = []
    async for chunk in gen:
        out.append(chunk)
    return b"".join(out)


async def test_stream_200_business_error_surfaces_error_chunk():
    """A streaming request that gets a 200 business-error body must emit a chunk
    containing the error text and then terminate with [DONE] -- NOT an empty,
    silently-"successful" stream."""
    body = b'{"code": 1005, "msg": "exceed quota limit"}'
    resp = _BusinessErrorStream(body)
    gen = _openai_sse_from_anthropic_stream(resp, None, "glm-5.2", "chatcmpl-x")
    blob = await _collect(gen)
    text = blob.decode("utf-8")
    # The error is surfaced to the client (not swallowed).
    assert "exceed quota limit" in text
    assert "1005" in text
    # The stream still terminates cleanly.
    assert text.rstrip().endswith("data: [DONE]")
    # The upstream response was closed.
    assert resp.closed is True


def test_try_parse_business_error_partial_json_is_none():
    """A partial buffer (incomplete JSON, no SSE framing yet) must not be
    misreported as a business error -- avoids false positives mid-accumulation."""
    assert _try_parse_business_error('{"code": 1005, "msg": "exc') is None
    assert _try_parse_business_error("") is None


def test_try_parse_business_error_real_body():
    """The complete real body parses to the business-error message."""
    msg = _try_parse_business_error('{"code": 1005, "msg": "exceed quota limit"}')
    assert msg is not None
    assert "exceed quota limit" in msg
    assert "1005" in msg


def test_try_parse_business_error_real_message_is_none():
    """A complete genuine Anthropic message must not parse as a business error."""
    import json as _json
    real = _json.dumps({
        "type": "message", "role": "assistant",
        "content": [{"type": "text", "text": "hello"}],
    })
    assert _try_parse_business_error(real) is None


class _BusinessErrorWithSSETokensStream:
    """Defect 7: a 200 business-error envelope whose msg literally contains
    "data:" / "event:" substrings. The old substring guard
    (`"data:" not in buffer and "event:" not in buffer`) would treat this as an
    SSE stream and never detect the error -> silent empty stream, no failover.
    Structural detection (buffer starts with "{") still catches it."""

    def __init__(self, body: bytes):
        self._body = body
        self.closed = False

    async def aiter_bytes(self):
        yield self._body

    async def aclose(self):
        self.closed = True


async def test_stream_200_business_error_with_sse_tokens_in_msg_detected():
    """Defect 7: an envelope whose msg contains "data:"/"event:" on a 200
    non-SSE body IS still detected -> error chunk + terminal finish + [DONE]."""
    body = b'{"code":3001,"msg":"invalid data: x event: y"}'
    resp = _BusinessErrorWithSSETokensStream(body)
    gen = _openai_sse_from_anthropic_stream(resp, None, "glm-5.2", "chatcmpl-x")
    blob = await _collect(gen)
    text = blob.decode("utf-8")
    assert "invalid data: x event: y" in text
    assert "3001" in text
    assert text.rstrip().endswith("data: [DONE]")
    assert resp.closed is True


class _RealAnthropicSSEStream:
    """A genuine Anthropic SSE stream beginning with event:/data: lines. Defect
    7 guard must NOT misfire on this (it is not a business-error envelope)."""

    def __init__(self):
        self.closed = False

    async def aiter_bytes(self):
        yield (
            b"event: content_block_delta\n"
            b'data: {"type":"content_block_delta","index":0,'
            b'"delta":{"type":"text_delta","text":"real"}}\n\n'
        )
        yield (
            b"event: message_delta\n"
            b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\n'
        )

    async def aclose(self):
        self.closed = True


async def test_stream_real_anthropic_sse_not_misdetected_as_business_error():
    """Defect 7: a real Anthropic SSE stream still streams normally (the
    structural detector keys on a leading "{", which SSE never has)."""
    resp = _RealAnthropicSSEStream()
    gen = _openai_sse_from_anthropic_stream(resp, None, "glm-5.2", "chatcmpl-x")
    blob = await _collect(gen)
    text = blob.decode("utf-8")
    assert "real" in text
    assert "[upstream error]" not in text
    assert text.rstrip().endswith("data: [DONE]")
