# -*- coding: utf-8 -*-

"""
Unit tests for the OpenAI-compatible SSE transform of the zcode-plan path
(routes/openai.py :: _openai_sse_from_anthropic_stream).

Defect F: a mid-stream upstream error must still terminate the SSE stream with
a terminal finish chunk + ``data: [DONE]`` so the client (OpenCode) never hangs
waiting for a terminator.
"""

import os


os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

from routes.openai import _openai_sse_from_anthropic_stream


class _GoodStream:
    """A response whose aiter_bytes() yields a couple of valid Anthropic SSE
    events then completes normally."""

    async def aiter_bytes(self):
        yield (
            b"event: content_block_delta\n"
            b'data: {"type":"content_block_delta","index":0,'
            b'"delta":{"type":"text_delta","text":"OK"}}\n\n'
        )
        yield (
            b"event: message_delta\n"
            b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\n'
        )

    async def aclose(self):
        pass


class _BoomStream:
    """A response that yields one good chunk then raises mid-stream."""

    def __init__(self):
        self.closed = False

    async def aiter_bytes(self):
        yield (
            b"event: content_block_delta\n"
            b'data: {"type":"content_block_delta","index":0,'
            b'"delta":{"type":"text_delta","text":"partial"}}\n\n'
        )
        raise RuntimeError("upstream stream exploded")

    async def aclose(self):
        self.closed = True


async def _collect(gen):
    out = []
    async for chunk in gen:
        out.append(chunk)
    return b"".join(out)


async def test_sse_happy_path_ends_with_done():
    resp = _GoodStream()
    gen = _openai_sse_from_anthropic_stream(resp, None, "glm-5.2", "chatcmpl-x")
    blob = await _collect(gen)
    assert b"OK" in blob
    assert blob.rstrip().endswith(b"data: [DONE]")


async def test_sse_midstream_error_still_emits_done(monkeypatch):
    """Defect F: an exception mid-stream must NOT truncate the stream without a
    terminator. The client must still receive a terminal finish chunk + [DONE]."""
    resp = _BoomStream()
    owner = None
    gen = _openai_sse_from_anthropic_stream(resp, owner, "glm-5.2", "chatcmpl-x")
    blob = await _collect(gen)
    text = blob.decode("utf-8")
    # The partial content made it through before the error.
    assert "partial" in text
    # A terminal finish chunk was emitted on error.
    assert '"finish_reason": "stop"' in text or '"finish_reason":"stop"' in text
    # And the stream is always terminated with [DONE].
    assert text.rstrip().endswith("data: [DONE]")
    # The upstream response was closed in the finally.
    assert resp.closed is True


async def test_sse_owner_client_closed_on_completion():
    """The per-request owner client is closed when the stream completes."""
    class _Owner:
        def __init__(self):
            self.closed = False

        async def aclose(self):
            self.closed = True

    resp = _GoodStream()
    owner = _Owner()
    gen = _openai_sse_from_anthropic_stream(resp, owner, "glm-5.2", "chatcmpl-x")
    await _collect(gen)
    assert owner.closed is True


class _TextThenToolUseStream:
    """A stream that emits a text block (Anthropic index 0) followed by a
    tool_use block (Anthropic index 1) with one input_json_delta.

    Regression: BUG-1. Without per-stream index remapping the tool_use block
    would be emitted as tool_calls[0].index == 1 (the Anthropic block index)
    instead of the OpenAI-required tool_calls[0].index == 0."""

    async def aiter_bytes(self):
        # text block at Anthropic index 0
        yield (
            b"event: content_block_start\n"
            b'data: {"type":"content_block_start","index":0,'
            b'"content_block":{"type":"text","text":""}}\n\n'
        )
        yield (
            b"event: content_block_delta\n"
            b'data: {"type":"content_block_delta","index":0,'
            b'"delta":{"type":"text_delta","text":"thinking"}}\n\n'
        )
        yield (
            b"event: content_block_stop\n"
            b'data: {"type":"content_block_stop","index":0}\n\n'
        )
        # tool_use block at Anthropic index 1
        yield (
            b"event: content_block_start\n"
            b'data: {"type":"content_block_start","index":1,'
            b'"content_block":{"type":"tool_use","id":"toolu_1","name":"run"}}\n\n'
        )
        yield (
            b"event: content_block_delta\n"
            b'data: {"type":"content_block_delta","index":1,'
            b'"delta":{"type":"input_json_delta","partial_json":"{\\"x\\":1}"}}\n\n'
        )
        yield (
            b"event: content_block_stop\n"
            b'data: {"type":"content_block_stop","index":1}\n\n'
        )
        yield (
            b"event: message_delta\n"
            b'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"}}\n\n'
        )

    async def aclose(self):
        pass


class _CRLFStream:
    r"""CRLF-delimited SSE events (Defect 3). Without CRLF->LF normalization the
    "\n\n" splitter never matches "\r\n\r\n" and the stream silently empties."""

    async def aiter_bytes(self):
        yield (
            b"event: content_block_delta\r\n"
            b'data: {"type":"content_block_delta","index":0,'
            b'"delta":{"type":"text_delta","text":"CRLF-OK"}}\r\n\r\n'
        )
        yield (
            b"event: message_delta\r\n"
            b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\r\n\r\n'
        )

    async def aclose(self):
        pass


async def test_sse_crlf_delimited_events_are_flushed():
    """Defect 3: CRLF-delimited SSE events must be parsed and produce chunks."""
    resp = _CRLFStream()
    gen = _openai_sse_from_anthropic_stream(resp, None, "glm-5.2", "chatcmpl-x")
    blob = await _collect(gen)
    text = blob.decode("utf-8")
    assert "CRLF-OK" in text
    assert '"finish_reason": "stop"' in text or '"finish_reason":"stop"' in text
    assert text.rstrip().endswith("data: [DONE]")


def _count_finish_chunks(text):
    """Count data-chunks (excluding [DONE]) carrying a non-null finish_reason."""
    import json as _json
    n = 0
    for line in text.splitlines():
        if not line.startswith("data: ") or "[DONE]" in line:
            continue
        try:
            chunk = _json.loads(line[len("data: "):])
        except (ValueError, TypeError):
            continue
        if chunk.get("choices", [{}])[0].get("finish_reason") is not None:
            n += 1
    return n


class _NoMessageDeltaStream:
    """Clean EOF WITHOUT a message_delta (Defect 4a): no terminal finish chunk
    is produced on the normal path, so the generator must synthesize one."""

    async def aiter_bytes(self):
        yield (
            b"event: content_block_delta\n"
            b'data: {"type":"content_block_delta","index":0,'
            b'"delta":{"type":"text_delta","text":"partial-only"}}\n\n'
        )

    async def aclose(self):
        pass


class _ResidualEventStream:
    r"""Final event NOT terminated by a blank line (Defect 4b): it is left as a
    residual in the buffer at EOF and must still be parsed/emitted."""

    async def aiter_bytes(self):
        yield (
            b"event: content_block_delta\n"
            b'data: {"type":"content_block_delta","index":0,'
            b'"delta":{"type":"text_delta","text":"first"}}\n\n'
        )
        yield (
            b"event: content_block_delta\n"
            b'data: {"type":"content_block_delta","index":0,'
            b'"delta":{"type":"text_delta","text":"trailing"}}'
        )

    async def aclose(self):
        pass


async def test_sse_clean_eof_without_message_delta_emits_one_finish():
    """Defect 4a: clean EOF w/o message_delta -> exactly one synthetic
    finish_reason:stop chunk, then [DONE]."""
    resp = _NoMessageDeltaStream()
    gen = _openai_sse_from_anthropic_stream(resp, None, "glm-5.2", "chatcmpl-x")
    blob = await _collect(gen)
    text = blob.decode("utf-8")
    assert "partial-only" in text
    assert _count_finish_chunks(text) == 1
    assert text.rstrip().endswith("data: [DONE]")


async def test_sse_residual_trailing_event_is_parsed():
    """Defect 4b: a final event not terminated by a blank line is still parsed."""
    resp = _ResidualEventStream()
    gen = _openai_sse_from_anthropic_stream(resp, None, "glm-5.2", "chatcmpl-x")
    blob = await _collect(gen)
    text = blob.decode("utf-8")
    assert "first" in text
    assert "trailing" in text
    assert text.rstrip().endswith("data: [DONE]")


async def test_sse_normal_message_delta_not_double_finished():
    """Defect 4c: a normal stream with a message_delta finish chunk must NOT get
    a second (duplicate) synthetic finish chunk."""
    resp = _GoodStream()
    gen = _openai_sse_from_anthropic_stream(resp, None, "glm-5.2", "chatcmpl-x")
    blob = await _collect(gen)
    text = blob.decode("utf-8")
    assert _count_finish_chunks(text) == 1
    assert text.rstrip().endswith("data: [DONE]")


async def test_sse_tool_use_gets_zero_based_index_after_text():
    """BUG-1: a tool_use block appearing after a text block must map to
    tool_calls[].index == 0 (OpenAI numbering), NOT the Anthropic block
    index (1). The per-stream tool_index_map renumbers the blocks."""
    import json as _json

    resp = _TextThenToolUseStream()
    gen = _openai_sse_from_anthropic_stream(resp, None, "glm-5.2", "chatcmpl-x")
    blob = await _collect(gen)
    text = blob.decode("utf-8")

    # Collect every tool_calls-bearing chunk.
    tool_indices = []
    for line in text.splitlines():
        if not line.startswith("data: ") or "[DONE]" in line:
            continue
        try:
            chunk = _json.loads(line[len("data: "):])
        except (ValueError, TypeError):
            continue
        delta = chunk.get("choices", [{}])[0].get("delta", {})
        for tc in delta.get("tool_calls", []):
            tool_indices.append(tc.get("index"))

    # The opener + the input_json_delta must both carry index 0 (not 1).
    assert tool_indices == [0, 0], (
        f"Expected tool_calls indices [0, 0] (OpenAI numbering), got {tool_indices}"
    )


class _UpstreamErrorEventStream:
    r"""Upstream returns HTTP 200 then an Anthropic ``error`` SSE event
    (overload / rate limit) and a bare ``data: [DONE]`` instead of content.

    Regression: the upstream signals overload at start/mid of stream with
        event: error
        data: {"type":"error","error":{"type":"overloaded_error",
               "code":"1305","message":"..."}}
    Without an ``error`` handler in anthropic_sse_line_to_openai the event
    was silently discarded, the loop drained "cleanly", and a synthetic
    empty finish_reason:stop chunk was emitted -- the client saw a
    normal-looking but EMPTY turn (the "writes a couple lines then drops"
    symptom). The error must instead be surfaced as a visible content
    chunk."""

    async def aiter_bytes(self):
        yield (
            b"event: error\n"
            b'data: {"type":"error","error":{"type":"overloaded_error",'
            b'"code":"1305","message":"model traffic too high, try later"}}\n\n'
        )
        yield b"data: [DONE]\n\n"

    async def aclose(self):
        pass


async def test_sse_upstream_error_event_surfaces_error_not_empty_stop():
    """An Anthropic ``error`` event on a 200 stream must surface a visible
    ``[upstream error]`` content chunk + a terminal finish chunk + [DONE],
    instead of being silently swallowed into an empty clean stop."""
    resp = _UpstreamErrorEventStream()
    gen = _openai_sse_from_anthropic_stream(resp, None, "glm-5.2", "chatcmpl-x")
    blob = await _collect(gen)
    text = blob.decode("utf-8")
    # The upstream error message is surfaced to the client as content.
    assert "[upstream error]" in text
    assert "model traffic too high" in text
    # Exactly one terminal finish chunk (no duplicate synthetic stop).
    assert _count_finish_chunks(text) == 1
    assert text.rstrip().endswith("data: [DONE]")
