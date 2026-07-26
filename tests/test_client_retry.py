# -*- coding: utf-8 -*-

"""
Unit tests for zai/client.py ZAIClient retry behaviour.

Focus: Defect G. When the upstream returns a retryable status (429/5xx) for
EVERY attempt, the client exhausts retries and must hand the route a response
whose body is still readable. Previously, in streaming mode the per-attempt
response was closed before retrying but the closed object was still stored and
returned, so the route's error-body reader hit `httpx.StreamClosed` and lost the
error body entirely (misclassification + opaque "Unknown error").

The fix buffers status/headers/body and rebuilds a fresh buffered response.
"""

import json
import os

import httpx

os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

import config
from zai.client import ZAIClient


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------

class _MockStreamClient:
    """
    Minimal stand-in for the streaming code path of httpx.AsyncClient.

    Yields queued responses from ``send``; ``build_request`` returns a plain
    httpx.Request (only its identity matters for the rebuilt response).
    """

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def build_request(self, method, url, *, json=None, headers=None):
        return httpx.Request(method, url)

    async def send(self, request, stream=False):
        self.calls += 1
        return self._responses.pop(0)


def _streaming_response(status, body):
    """
    A response opened in streaming mode.

    Real streaming responses (obtained via ``client.send(req, stream=True)``)
    are readable EXACTLY ONCE via ``aread()`` before the stream is closed; a
    subsequent ``aread()`` raises ``httpx.StreamClosed``. A plain buffered
    ``httpx.Response`` (built with ``content=``) does NOT behave that way — it
    is already closed at construction yet its body survives — so checking
    ``is_closed`` to decide whether to raise would make the body unreadable on
    the very first read and never reproduce Defect G.

    Instead we model the stream's lifecycle explicitly: the body can be read
    once; once ``aclose()`` runs (or a second read is attempted) the stream is
    closed and further reads raise ``StreamClosed``. This is exactly the
    invariant the defect-G fix relies on (buffer the body BEFORE closing).
    """
    content = body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode()
    resp = httpx.Response(
        status, content=content, request=httpx.Request("POST", "https://api.z.ai/x")
    )
    state = {"read": False, "closed": False}

    async def _aread():
        if state["closed"] or state["read"]:
            raise httpx.StreamClosed(
                "Attempted to read or stream content, but the stream has been closed."
            )
        state["read"] = True
        return content

    async def _aclose():
        state["closed"] = True

    resp.aread = _aread
    resp.aclose = _aclose
    return resp


def _make_post_client(responses):
    """
    Build a fake client whose .post yields the given (status, content) queue.

    ``content`` is already bytes: the real client's ``post`` signature uses
    ``json=`` as a kwarg, which would shadow the stdlib ``json`` module inside
    the fake, so bodies are serialized up front.
    """
    queue = list(responses)
    calls = {"n": 0}

    class _MockPostClient:
        async def post(self, url, json=None, headers=None, timeout=None):
            calls["n"] += 1
            status, content = queue.pop(0)
            return httpx.Response(
                status, content=content, request=httpx.Request("POST", url)
            )

    return _MockPostClient(), calls


def _bytes(body):
    """Serialize a JSON body to bytes up front (avoids json-kwarg shadowing)."""
    return body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode()


# --------------------------------------------------------------------------
# Defect G: streaming retryable-until-exhausted returns a READABLE response
# --------------------------------------------------------------------------

async def test_stream_retryable_exhaustion_body_is_readable(monkeypatch):
    """
    Defect G: a streaming request that 429s on every attempt must return a
    response whose body the route can still read (not a StreamClosed object).
    """
    # No real waiting during retries.
    import asyncio
    await asyncio.sleep(0)

    error_body = {"error": {"message": "rate limited", "code": 1305}}
    responses = [_streaming_response(429, error_body) for _ in range(config.MAX_RETRIES)]
    mock = _MockStreamClient(responses)

    async def _no_sleep(_delay):
        return None

    monkeypatch.setattr("zai.client.asyncio.sleep", _no_sleep)

    client = ZAIClient("key", shared_client=mock)
    result = await client.chat_completion(
        "https://api.z.ai", {"messages": []}, stream=True
    )
    await client.close()

    assert result.network_error is None
    assert result.response is not None
    assert result.response.status_code == 429
    assert mock.calls == config.MAX_RETRIES
    # The error body must survive — this is the core of defect G.
    raw = await result.response.aread()
    assert json.loads(raw) == error_body


async def test_buffered_retryable_exhaustion_body_is_readable(monkeypatch):
    """Non-streaming variant: error body still readable after retry exhaustion."""
    error_body = {"error": {"message": "overload", "code": 1305}}
    content = _bytes(error_body)
    queue = [(503, content) for _ in range(config.MAX_RETRIES)]
    mock, calls = _make_post_client(queue)

    async def _no_sleep(_delay):
        return None

    monkeypatch.setattr("zai.client.asyncio.sleep", _no_sleep)

    client = ZAIClient("key", shared_client=mock)
    result = await client.chat_completion(
        "https://api.z.ai", {"messages": []}, stream=False
    )
    await client.close()

    assert result.response.status_code == 503
    assert calls["n"] == config.MAX_RETRIES
    raw = await result.response.aread()
    assert json.loads(raw) == error_body


async def test_stream_429_then_200_succeeds(monkeypatch):
    """Sanity: a single transient 429 followed by 200 still resolves to 200."""
    mock = _MockStreamClient([
        _streaming_response(429, {"error": {"code": 1305}}),
        _streaming_response(200, {"choices": [{"message": {"content": "hi"}}]}),
    ])

    async def _no_sleep(_delay):
        return None

    monkeypatch.setattr("zai.client.asyncio.sleep", _no_sleep)

    client = ZAIClient("key", shared_client=mock)
    result = await client.chat_completion(
        "https://api.z.ai", {"messages": []}, stream=True
    )
    await client.close()

    assert result.response.status_code == 200
    assert mock.calls == 2


async def test_no_sleep_on_final_retry_attempt(monkeypatch):
    """
    Defect 2: on an all-429 run the per-attempt backoff must NOT fire on the
    final attempt. With MAX_RETRIES attempts there are exactly MAX_RETRIES-1
    inter-attempt sleeps; the previously unguarded `await asyncio.sleep(delay)`
    burned one extra (pointless) sleep on the exhausted attempt.
    """
    error_body = {"error": {"message": "rate limited", "code": 1305}}
    queue = [(429, _bytes(error_body)) for _ in range(config.MAX_RETRIES)]
    mock, calls = _make_post_client(queue)

    sleeps = {"n": 0}

    async def _count_sleep(_delay):
        sleeps["n"] += 1

    monkeypatch.setattr("zai.client.asyncio.sleep", _count_sleep)

    client = ZAIClient("key", shared_client=mock)
    result = await client.chat_completion(
        "https://api.z.ai", {"messages": []}, stream=False
    )
    await client.close()

    assert result.response.status_code == 429
    assert calls["n"] == config.MAX_RETRIES
    assert sleeps["n"] == config.MAX_RETRIES - 1


async def test_non_retryable_4xx_returned_immediately(monkeypatch):
    """A 400 (non-retryable) is returned on the first attempt without retry."""
    mock, calls = _make_post_client([
        (400, _bytes({"error": {"message": "bad", "code": 3001}}))
    ])

    client = ZAIClient("key", shared_client=mock)
    result = await client.chat_completion(
        "https://api.z.ai", {"messages": []}, stream=False
    )
    await client.close()

    assert result.response.status_code == 400
    assert calls["n"] == 1
