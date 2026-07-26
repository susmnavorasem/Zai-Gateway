# -*- coding: utf-8 -*-

"""
Unit tests for the native Anthropic route helper
(routes/anthropic.py :: _native_anthropic_request).

Focus: Defect I (site 2). On the STREAMING path a fresh per-attempt
``httpx.AsyncClient`` is constructed for every retry. If the POST fails with a
network error *before* a response is produced (build_request/send raises), the
client must be closed inside the helper — otherwise every such failure leaks a
connection pool / fd (the caller only inspects the exception, it never sees the
client). The buffered path is unaffected (it reuses the shared client).

Mirror of the defect-I fix in ``zai/zcode_generation._post_once``.

No real sockets: the per-attempt client and the shared client are stubbed, and
the retry backoff sleeps are zeroed.
"""

import asyncio
import os

import httpx

os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

import config  # noqa: E402
from routes import anthropic as ar  # noqa: E402


async def _no_sleep(_delay):
    """Zero out retry backoff so tests never sleep for real.

    ``_native_anthropic_request`` imports ``asyncio`` inside the function, so
    we patch the stdlib module itself (the function's ``import asyncio``
    resolves to this same object).
    """
    return None


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------

class _RecordingStreamingOwner:
    """Per-attempt streaming client stand-in.

    ``send`` raises the supplied network exception (modelling a connect/read
    failure before any response is produced), and records whether ``aclose``
    was ever called (i.e. whether the leaked-client fix ran).
    """

    def __init__(self, exc):
        self.exc = exc
        self.closed = False
        self.sends = 0

    def build_request(self, method, url, *, json=None, headers=None):
        return httpx.Request(method, url)

    async def send(self, request, stream=False):
        self.sends += 1
        raise self.exc

    async def aclose(self):
        self.closed = True


class _SharedClientStub:
    """Shared-client stub for the buffered branch (post should never be called
    on the streaming network-error path, but the helper still requires one)."""

    async def post(self, *a, **k):
        raise AssertionError("buffered post must not run on the streaming path")


# --------------------------------------------------------------------------
# Defect I (site 2): streaming network error closes the per-attempt client
# --------------------------------------------------------------------------

async def test_native_anthropic_stream_network_error_closes_owner(monkeypatch):
    """Defect I, site 2: a streaming attempt whose POST raises a network error
    before a response is produced must close the freshly created per-attempt
    AsyncClient on EVERY attempt (not leak one fd per retry), and surface the
    error to the caller as (None, network_error)."""
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)

    # Every per-attempt streaming client raises a network error on send.
    owners = []

    def fake_async_client(**kwargs):
        owner = _RecordingStreamingOwner(httpx.ConnectError("connection refused"))
        owners.append(owner)
        return owner

    monkeypatch.setattr(ar.httpx, "AsyncClient", fake_async_client)

    response, net_err = await ar._native_anthropic_request(
        api_key="k",
        base_url="https://api.z.ai",
        payload={"model": "glm-4.6", "messages": []},
        stream=True,
        shared_client=_SharedClientStub(),
    )

    # After exhausting retries the helper surfaces a network error, no response.
    assert response is None
    assert net_err is not None
    assert "ConnectError" in net_err
    # MAX_RETRIES attempts were made (one owner created per attempt).
    assert len(owners) == config.MAX_RETRIES
    # Defect I: every leaked per-attempt client was closed.
    assert all(o.closed for o in owners), [
        f"attempt {i} leaked (closed={o.closed})" for i, o in enumerate(owners)
    ]


async def test_native_anthropic_stream_timeout_closes_owner(monkeypatch):
    """Defect I (site 2) variant: a TimeoutException (not just a connect
    error) must likewise close the per-attempt client on each attempt."""
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)

    owners = []

    def fake_async_client(**kwargs):
        owner = _RecordingStreamingOwner(httpx.ReadTimeout("read timed out"))
        owners.append(owner)
        return owner

    monkeypatch.setattr(ar.httpx, "AsyncClient", fake_async_client)

    response, net_err = await ar._native_anthropic_request(
        api_key="k",
        base_url="https://api.z.ai",
        payload={"model": "glm-4.6", "messages": []},
        stream=True,
        shared_client=_SharedClientStub(),
    )

    assert response is None
    assert net_err is not None
    assert "ReadTimeout" in net_err
    assert len(owners) == config.MAX_RETRIES
    assert all(o.closed for o in owners)


# --------------------------------------------------------------------------
# Defect 2: no backoff sleep on the final (exhausted) retry attempt
# --------------------------------------------------------------------------

class _All429SharedClient:
    """Buffered-path shared client that returns 429 on every POST."""

    def __init__(self):
        self.posts = 0

    async def post(self, url, json=None, headers=None, timeout=None):
        self.posts += 1
        return httpx.Response(
            429,
            content=b'{"error": {"message": "rate limited"}}',
            request=httpx.Request("POST", url),
        )


async def test_native_anthropic_no_sleep_on_final_attempt(monkeypatch):
    """Defect 2: an all-429 buffered run must back off only BETWEEN attempts.

    With MAX_RETRIES attempts there should be exactly MAX_RETRIES-1 sleeps; the
    previously unguarded ``await asyncio.sleep(delay)`` fired one extra sleep on
    the final, exhausted attempt before exiting the loop.
    """
    sleeps = {"n": 0}

    async def _count_sleep(_delay):
        sleeps["n"] += 1

    monkeypatch.setattr(asyncio, "sleep", _count_sleep)

    shared = _All429SharedClient()
    response, net_err = await ar._native_anthropic_request(
        api_key="k",
        base_url="https://api.z.ai",
        payload={"model": "glm-4.6", "messages": []},
        stream=False,
        shared_client=shared,
    )

    assert response is not None
    assert response.status_code == 429
    assert shared.posts == config.MAX_RETRIES
    assert sleeps["n"] == config.MAX_RETRIES - 1
