# -*- coding: utf-8 -*-

"""
Unit tests for the zcode-plan generation executor (zai/zcode_generation.py) and
the OpenAI<->Anthropic converters that feed it.

The captcha solver and the HTTP POST are both mocked; no Node, no network.

Coverage:
  * happy path: solve -> 200 -> token consumed (invalidated)
  * 403 -> invalidate + re-solve + retry ONCE -> 200
  * body code 3007 (HTTP non-403) -> re-solve + retry ONCE
  * persistent 403 after retry -> surfaces upstream response (no infinite loop)
  * captcha unavailable -> captcha_error set, response None, no POST attempted
  * network error -> network_error set
  * body mutations: system blocks injected, metadata.user_id, cache_control
  * OpenAI->Anthropic and Anthropic->OpenAI conversions
"""

import os

import httpx

os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

import zai.zcode_generation as gen
from zai.zcode_generation import (
    generate_via_zcode_plan,
    _body_signals_captcha_failure,
    _apply_cache_control,
    CAPTCHA_FAIL_CODE,
)
from zai.zcode_plan import CaptchaToken
from zai.converters_anthropic import (
    build_anthropic_body_from_openai,
    anthropic_message_to_openai,
    openai_messages_to_anthropic,
)
from models.openai import ChatCompletionRequest


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------

class _FakeSolver:
    """A captcha solver stub: counts solves, tracks invalidations."""

    def __init__(self, *, unavailable=False):
        self.solves = 0
        self.invalidations = 0
        self.unavailable = unavailable

    async def solve_captcha(self, *, force=False):
        if self.unavailable:
            from zai.captcha import CaptchaSolverUnavailable
            raise CaptchaSolverUnavailable("captcha solver unavailable: missing jsdom")
        self.solves += 1
        return CaptchaToken(verify_param=f"VP{self.solves}", region="rg")

    def invalidate(self):
        self.invalidations += 1


def _resp(status, body, *, headers=None):
    req = httpx.Request("POST", "https://zcode.z.ai/api/v1/zcode-plan/anthropic/v1/messages")
    import json as _json
    content = body if isinstance(body, (bytes, bytearray)) else _json.dumps(body).encode()
    return httpx.Response(status, content=content, request=req, headers=headers or {})


class _SeqClient:
    """Shared-client stub whose .post returns queued responses in order."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0
        self.sent_headers = []

    async def post(self, url, json=None, headers=None, timeout=None):
        self.calls += 1
        self.sent_headers.append(headers or {})
        return self._responses.pop(0)


_OK_ANTHROPIC = {
    "id": "msg_1", "type": "message", "role": "assistant", "model": "glm-5.2",
    "content": [{"type": "text", "text": "OK"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 5, "output_tokens": 1},
}


def _body():
    return {"model": "glm-5.2", "max_tokens": 64,
            "messages": [{"role": "user", "content": "say OK"}]}


# --------------------------------------------------------------------------
# Captcha-failure signal
# --------------------------------------------------------------------------

def test_body_signals_captcha_failure():
    import json
    assert _body_signals_captcha_failure(json.dumps({"code": 3007}).encode()) is True
    assert _body_signals_captcha_failure(json.dumps({"code": "3007"}).encode()) is True
    assert _body_signals_captcha_failure(
        json.dumps({"error": {"code": 3007}}).encode()) is True
    assert _body_signals_captcha_failure(json.dumps({"code": 1308}).encode()) is False
    assert _body_signals_captcha_failure(b"") is False
    assert _body_signals_captcha_failure(b"not json") is False
    assert CAPTCHA_FAIL_CODE == 3007


# --------------------------------------------------------------------------
# Happy path
# --------------------------------------------------------------------------

async def test_happy_path_200_consumes_token():
    solver = _FakeSolver()
    client = _SeqClient([_resp(200, _OK_ANTHROPIC)])
    result = await generate_via_zcode_plan(
        zcode_jwt="jwt-x", anthropic_body=_body(), solver=solver,
        shared_client=client, stream=False,
    )
    assert result.response is not None
    assert result.response.status_code == 200
    assert solver.solves == 1
    assert solver.invalidations == 1  # token consumed
    assert client.calls == 1
    # captcha header was attached
    assert "x-aliyun-captcha-verify-param" in client.sent_headers[0]


# --------------------------------------------------------------------------
# 403 -> re-solve + retry once
# --------------------------------------------------------------------------

async def test_403_triggers_resolve_and_retry_once_success():
    solver = _FakeSolver()
    client = _SeqClient([
        _resp(403, {"code": 3007, "msg": "captcha verify failed"}),
        _resp(200, _OK_ANTHROPIC),
    ])
    result = await generate_via_zcode_plan(
        zcode_jwt="jwt-x", anthropic_body=_body(), solver=solver,
        shared_client=client, stream=False,
    )
    assert result.response.status_code == 200
    assert client.calls == 2            # exactly one retry
    assert solver.solves == 2           # initial + re-solve
    # second attempt used a fresh param
    assert client.sent_headers[1]["x-aliyun-captcha-verify-param"] == "VP2"


async def test_body_3007_non_403_triggers_retry():
    solver = _FakeSolver()
    client = _SeqClient([
        _resp(400, {"code": 3007, "msg": "captcha verify failed"}),
        _resp(200, _OK_ANTHROPIC),
    ])
    result = await generate_via_zcode_plan(
        zcode_jwt="jwt-x", anthropic_body=_body(), solver=solver,
        shared_client=client, stream=False,
    )
    assert result.response.status_code == 200
    assert client.calls == 2
    assert solver.solves == 2


async def test_403_without_3007_does_not_resolve():
    """Defect 5: a 403 whose body does NOT carry code 3007 is a genuine
    authorization error, NOT the captcha gate. It must be surfaced as-is
    WITHOUT re-solving the captcha (the old code re-solved on any 403)."""
    solver = _FakeSolver()
    client = _SeqClient([_resp(403, {"code": 1002, "msg": "forbidden"})])
    result = await generate_via_zcode_plan(
        zcode_jwt="jwt-x", anthropic_body=_body(), solver=solver,
        shared_client=client, stream=False,
    )
    # The 403 is surfaced (buffered) without a retry.
    assert result.response.status_code == 403
    assert client.calls == 1            # NO retry
    assert solver.solves == 1           # NO re-solve (only the initial solve)
    assert solver.invalidations == 1    # spent token still invalidated
    # Body preserved for the caller (rebuilt buffered response).
    import json as _json
    assert _json.loads(await result.response.aread())["code"] == 1002


async def test_persistent_403_retries_once_then_surfaces():
    solver = _FakeSolver()
    client = _SeqClient([
        _resp(403, {"code": 3007}),
        _resp(403, {"code": 3007}),
    ])
    result = await generate_via_zcode_plan(
        zcode_jwt="jwt-x", anthropic_body=_body(), solver=solver,
        shared_client=client, stream=False,
    )
    # surfaces the upstream 403 (no infinite loop), exactly one retry
    assert result.response.status_code == 403
    assert client.calls == 2
    assert solver.solves == 2


async def test_non_captcha_error_returns_immediately():
    solver = _FakeSolver()
    client = _SeqClient([_resp(429, {"code": 1305, "msg": "rate limit"})])
    result = await generate_via_zcode_plan(
        zcode_jwt="jwt-x", anthropic_body=_body(), solver=solver,
        shared_client=client, stream=False,
    )
    assert result.response.status_code == 429
    assert client.calls == 1            # no retry for non-captcha errors
    assert solver.solves == 1


# --------------------------------------------------------------------------
# Graceful degradation + network errors
# --------------------------------------------------------------------------

async def test_captcha_unavailable_sets_error_no_post():
    solver = _FakeSolver(unavailable=True)
    client = _SeqClient([_resp(200, _OK_ANTHROPIC)])
    result = await generate_via_zcode_plan(
        zcode_jwt="jwt-x", anthropic_body=_body(), solver=solver,
        shared_client=client, stream=False,
    )
    assert result.response is None
    assert result.captcha_error is not None
    assert "unavailable" in result.captcha_error.lower()
    assert client.calls == 0            # never attempted the POST


async def test_network_error_sets_network_error():
    solver = _FakeSolver()

    class _BoomClient:
        async def post(self, *a, **k):
            raise httpx.ConnectError("boom")

    result = await generate_via_zcode_plan(
        zcode_jwt="jwt-x", anthropic_body=_body(), solver=solver,
        shared_client=_BoomClient(), stream=False,
    )
    assert result.response is None
    assert result.network_error is not None
    assert "ConnectError" in result.network_error


# --------------------------------------------------------------------------
# Body mutations
# --------------------------------------------------------------------------

async def test_body_mutations_applied():
    solver = _FakeSolver()
    captured = {}

    class _CaptureClient:
        async def post(self, url, json=None, headers=None, timeout=None):
            captured["body"] = json
            captured["url"] = url
            return _resp(200, _OK_ANTHROPIC)

    await generate_via_zcode_plan(
        zcode_jwt="jwt-x", anthropic_body=_body(), solver=solver,
        shared_client=_CaptureClient(), stream=False,
    )
    body = captured["body"]
    # ZCode identity system blocks injected (first block is the identity line)
    assert isinstance(body["system"], list)
    assert body["system"][0]["text"].startswith("You are ZCode")
    # model id mapped to the zcode-plan wire id (glm-5.2 -> GLM-5.2)
    assert body["model"] == "GLM-5.2"
    # No account_user_id supplied -> metadata omitted entirely (the desktop
    # client never sends a synthetic placeholder user id).
    assert "metadata" not in body
    # message content coerced to the typed-block array form (never bare string)
    last_user = body["messages"][-1]
    assert isinstance(last_user["content"], list)
    # cache_control on the last user text block
    assert last_user["content"][-1]["cache_control"] == {"type": "ephemeral"}
    # correct upstream URL
    assert captured["url"].endswith("/zcode-plan/anthropic/v1/messages")


async def test_body_metadata_uses_real_account_user_id():
    """When an account user_id is known, it is sent as metadata.user_id."""
    solver = _FakeSolver()
    captured = {}

    class _CaptureClient:
        async def post(self, url, json=None, headers=None, timeout=None):
            captured["body"] = json
            return _resp(200, _OK_ANTHROPIC)

    await generate_via_zcode_plan(
        zcode_jwt="jwt-x", anthropic_body=_body(), solver=solver,
        shared_client=_CaptureClient(), stream=False,
        account_user_id="482f4f29-1841-4fdd-85e4-47ee6bf56400",
    )
    body = captured["body"]
    assert body["metadata"]["user_id"] == "482f4f29-1841-4fdd-85e4-47ee6bf56400"


def test_apply_cache_control_list_content():
    body = {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
    ]}
    out = _apply_cache_control(body)
    assert out["messages"][0]["content"][-1]["cache_control"] == {"type": "ephemeral"}


def test_apply_cache_control_no_user_is_safe():
    body = {"messages": [{"role": "assistant", "content": "x"}]}
    out = _apply_cache_control(body)
    assert out == body


# --------------------------------------------------------------------------
# Converters
# --------------------------------------------------------------------------

def test_build_anthropic_body_from_openai_system_and_params():
    req = ChatCompletionRequest(
        model="glm-5.2",
        messages=[
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hello"},
        ],
        max_tokens=128, temperature=0.5, stop=["STOP"],
    )
    body = build_anthropic_body_from_openai(req, "glm-5.2")
    assert body["system"] == "be brief"
    assert body["max_tokens"] == 128
    assert body["temperature"] == 0.5
    assert body["stop_sequences"] == ["STOP"]
    assert body["messages"] == [{"role": "user", "content": "hello"}]


def test_openai_messages_to_anthropic_tool_roundtrip():
    msgs = [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "get", "arguments": "{\"x\": 1}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "result-text"},
    ]
    system, out = openai_messages_to_anthropic(msgs)
    assert system is None
    # assistant tool_use
    assert out[0]["role"] == "assistant"
    assert out[0]["content"][0]["type"] == "tool_use"
    assert out[0]["content"][0]["input"] == {"x": 1}
    # tool result -> user tool_result
    assert out[1]["role"] == "user"
    assert out[1]["content"][0]["type"] == "tool_result"
    assert out[1]["content"][0]["tool_use_id"] == "call_1"


def test_anthropic_message_to_openai_text_and_tool():
    msg = {
        "id": "msg_x", "model": "glm-5.2",
        "content": [
            {"type": "text", "text": "hello"},
            {"type": "tool_use", "id": "t1", "name": "fn", "input": {"a": 2}},
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 3, "output_tokens": 4},
    }
    out = anthropic_message_to_openai(msg, "glm-5.2")
    assert out["object"] == "chat.completion"
    choice = out["choices"][0]
    assert choice["message"]["content"] == "hello"
    assert choice["message"]["tool_calls"][0]["function"]["name"] == "fn"
    assert choice["finish_reason"] == "tool_calls"
    assert out["usage"]["total_tokens"] == 7


def test_anthropic_message_to_openai_plain_text_stop():
    out = anthropic_message_to_openai(_OK_ANTHROPIC, "glm-5.2")
    assert out["choices"][0]["message"]["content"] == "OK"
    assert out["choices"][0]["finish_reason"] == "stop"
    assert "tool_calls" not in out["choices"][0]["message"]


# --------------------------------------------------------------------------
# Defect A + E: first-attempt non-200 (non-captcha) closes the streaming owner
# client AND invalidates the spent captcha token before returning.
# --------------------------------------------------------------------------

class _RecordingOwner:
    """Stand-in streaming owner client recording whether it was closed."""

    def __init__(self):
        self.closed = False

    async def aclose(self):
        self.closed = True


def _stream_resp(status, body):
    """A response whose aread() yields the body (mimics a streaming response)."""
    import json as _json
    req = httpx.Request(
        "POST", "https://zcode.z.ai/api/v1/zcode-plan/anthropic/v1/messages"
    )
    content = body if isinstance(body, (bytes, bytearray)) else _json.dumps(body).encode()
    return httpx.Response(status, content=content, request=req)


async def test_stream_non200_closes_owner_and_invalidates(monkeypatch):
    """A streaming first attempt that returns 400/3001 (non-captcha) must close
    the per-request owner client (defect A) and invalidate the spent token
    (defect E), instead of leaking the connection and reusing the param."""
    solver = _FakeSolver()
    owner = _RecordingOwner()

    async def fake_post_once(client, url, headers, body, *, stream):
        # Streaming path returns (response, owner_client).
        return _stream_resp(400, {"code": 3001, "msg": "parameter error"}), owner

    monkeypatch.setattr(gen, "_post_once", fake_post_once)

    result = await generate_via_zcode_plan(
        zcode_jwt="jwt-x", anthropic_body=_body(), solver=solver,
        shared_client=_SeqClient([]), stream=True,
    )
    # Non-captcha error is surfaced (buffered), not retried.
    assert result.response is not None
    assert result.response.status_code == 400
    assert result.owner_client is None          # owner not handed back
    assert owner.closed is True                 # defect A: owner was closed
    assert solver.invalidations == 1            # defect E: token invalidated
    assert solver.solves == 1                   # no re-solve for a non-captcha err


async def test_stream_non200_owner_closed_even_when_buffered(monkeypatch):
    """Same as above but assert the leaked-client fix specifically: the owner is
    closed exactly once and no owner client escapes to the caller."""
    solver = _FakeSolver()
    owner = _RecordingOwner()

    async def fake_post_once(client, url, headers, body, *, stream):
        return _stream_resp(429, {"code": 1305, "msg": "rate limit"}), owner

    monkeypatch.setattr(gen, "_post_once", fake_post_once)

    result = await generate_via_zcode_plan(
        zcode_jwt="jwt-x", anthropic_body=_body(), solver=solver,
        shared_client=_SeqClient([]), stream=True,
    )
    assert result.response.status_code == 429
    assert result.owner_client is None
    assert owner.closed is True


# --------------------------------------------------------------------------
# Defect I: a network/build error DURING the streaming POST (before any response
# is produced) must close the freshly created owner AsyncClient, so the failed
# attempt does not leak a connection pool / fd. The exception re-raises so the
# caller's network-error handling still applies (no owner client is returned).
# --------------------------------------------------------------------------

class _RecordingStreamingOwner(_RecordingOwner):
    """A streaming owner client stub: build_request + send that raises once.

    Replaces the per-request AsyncClient built inside ``_post_once`` for the
    streaming branch. ``send`` raises the supplied network exception, modelling
    a connect/read failure before any response is produced.
    """

    def __init__(self, exc):
        super().__init__()
        self.exc = exc
        self.built = 0
        self.sent = 0

    def build_request(self, method, url, *, json=None, headers=None):
        self.built += 1
        return httpx.Request(method, url)

    async def send(self, request, stream=False):
        self.sent += 1
        raise self.exc


def _streaming_url():
    return "https://zcode.z.ai/api/v1/zcode-plan/anthropic/v1/messages"


async def test_post_once_stream_network_error_closes_owner(monkeypatch):
    """Defect I, site 1 (_post_once): when the streaming POST fails with a
    network error before a response is produced, the per-request owner
    AsyncClient must be closed (not leaked) and the error re-raised."""
    owner = _RecordingStreamingOwner(httpx.ConnectError("connection refused"))

    def fake_async_client(**kwargs):
        return owner

    monkeypatch.setattr(gen.httpx, "AsyncClient", fake_async_client)

    raised = False
    try:
        await gen._post_once(
            client=_SeqClient([]),
            url=_streaming_url(),
            headers={"x-api-key": "k"},
            body={"model": "glm-5.2"},
            stream=True,
        )
    except httpx.ConnectError:
        raised = True

    # The network error re-raises (caller's network-error arm depends on it).
    assert raised is True
    # The owner attempt actually went through send (so the failure was real).
    assert owner.sent == 1
    # Defect I: the owner was closed, not leaked.
    assert owner.closed is True


async def test_stream_network_error_closes_owner_via_generate(monkeypatch):
    """Defect I (site 1), end-to-end via generate_via_zcode_plan: a streaming
    request whose first POST fails at the network level returns a
    network_error result with NO owner_client handed back (the owner was
    closed inside _post_once, not leaked)."""
    owner = _RecordingStreamingOwner(httpx.ReadTimeout("read timed out"))

    def fake_async_client(**kwargs):
        return owner

    monkeypatch.setattr(gen.httpx, "AsyncClient", fake_async_client)

    result = await generate_via_zcode_plan(
        zcode_jwt="jwt-x", anthropic_body=_body(), solver=_FakeSolver(),
        shared_client=_SeqClient([]), stream=True,
    )

    assert result.response is None
    assert result.owner_client is None          # nothing handed back
    assert result.network_error is not None
    assert "ReadTimeout" in result.network_error
    # The owner built for the failed streaming attempt was closed, not leaked.
    assert owner.closed is True
    # A network failure consumed (then invalidated) the captcha token before
    # the attempt, so a subsequent request would mint a fresh param.
    assert owner.sent == 1
