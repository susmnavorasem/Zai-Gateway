# -*- coding: utf-8 -*-

"""
Unit tests for the zcode-plan streaming PRE-FLIGHT peek that fails over on an
immediate (pre-content) upstream error instead of surfacing it on the first
account (routes/openai.py :: _scan_sse_prefix / _peek_stream_for_immediate_error
/ _drain_after_prefix).

Root cause fixed: glm-5.2 under load returns HTTP 200 then opens the SSE stream
with a single Anthropic ``error`` event (code 1305 "model traffic too high") and
zero content. The old streaming arm committed to StreamingResponse +
report_success on the 200 BEFORE inspecting the body, so the error was surfaced
to the client on account #1 with NO failover -- unlike the non-streaming path
which rotates across all accounts. The pre-flight peek restores parity.
"""

import os


os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

from routes.openai import (  # noqa: E402
    _scan_sse_prefix,
    _peek_stream_for_immediate_error,
    _drain_after_prefix,
)


def test_scan_prefix_error_event_returns_classification():
    text = (
        "event: error\n"
        'data: {"type":"error","error":{"type":"overloaded_error",'
        '"code":"1305","message":"model traffic too high, try later"}}\n\n'
    )
    verdict = _scan_sse_prefix(text)
    assert isinstance(verdict, tuple)
    msg, code, reason = verdict
    assert "traffic too high" in msg
    assert code == 1305
    assert reason == "1305"


def test_scan_prefix_business_error_json_envelope():
    text = '{"code":1005,"msg":"exceed quota limit"}'
    verdict = _scan_sse_prefix(text)
    assert isinstance(verdict, tuple)
    msg, code, reason = verdict
    assert code == 1005
    assert reason == "1005"


def test_scan_prefix_healthy_message_start():
    text = (
        "event: message_start\n"
        'data: {"type":"message_start","message":{"id":"msg_1","role":"assistant"}}\n\n'
    )
    assert _scan_sse_prefix(text) == "healthy"


def test_scan_prefix_healthy_content_delta():
    text = (
        "event: content_block_delta\n"
        'data: {"type":"content_block_delta","index":0,'
        '"delta":{"type":"text_delta","text":"Hello"}}\n\n'
    )
    assert _scan_sse_prefix(text) == "healthy"


def test_scan_prefix_partial_buffer_undetermined():
    assert _scan_sse_prefix("event: mess") is None
    assert _scan_sse_prefix('{"code":130') is None


def test_scan_prefix_ping_then_content_is_healthy():
    text = (
        "event: ping\ndata: {\"type\":\"ping\"}\n\n"
        "event: content_block_delta\n"
        'data: {"type":"content_block_delta","index":0,'
        '"delta":{"type":"text_delta","text":"hi"}}\n\n'
    )
    assert _scan_sse_prefix(text) == "healthy"


def test_scan_prefix_ping_then_error_fails_over():
    text = (
        "event: ping\ndata: {\"type\":\"ping\"}\n\n"
        "event: error\n"
        'data: {"type":"error","error":{"code":"1305","message":"overloaded"}}\n\n'
    )
    verdict = _scan_sse_prefix(text)
    assert isinstance(verdict, tuple)
    assert verdict[1] == 1305


class _ErrorHeadStream:
    async def aiter_bytes(self):
        yield (
            b"event: error\n"
            b'data: {"type":"error","error":{"type":"overloaded_error",'
            b'"code":"1305","message":"too high"}}\n\n'
        )
        yield b"data: [DONE]\n\n"


class _HealthyHeadStream:
    async def aiter_bytes(self):
        yield (
            b"event: message_start\n"
            b'data: {"type":"message_start","message":{"id":"m","role":"assistant"}}\n\n'
        )
        yield (
            b"event: content_block_delta\n"
            b'data: {"type":"content_block_delta","index":0,'
            b'"delta":{"type":"text_delta","text":"chunk-A"}}\n\n'
        )


async def _drain(it):
    out = []
    async for c in it:
        out.append(c)
    return b"".join(out)


async def test_peek_detects_immediate_error():
    it = _ErrorHeadStream().aiter_bytes()
    prefix, err = await _peek_stream_for_immediate_error(it)
    assert err is not None
    msg, code, reason = err
    assert code == 1305
    assert b"error" in prefix


async def test_peek_passes_healthy_and_preserves_all_bytes():
    it = _HealthyHeadStream().aiter_bytes()
    prefix, err = await _peek_stream_for_immediate_error(it)
    assert err is None
    assert b"message_start" in prefix
    full = await _drain(_drain_after_prefix(prefix, it))
    assert b"message_start" in full
    assert b"chunk-A" in full
    # The unique message id appears once -> the peeked prefix was not duplicated.
    assert full.count(b'"id":"m"') == 1
