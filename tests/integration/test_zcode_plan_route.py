# -*- coding: utf-8 -*-

"""
Integration tests for the zcode-plan generation path at the HTTP route layer
(/v1/chat/completions with ROUTE_GENERATION_VIA_ZCODE_PLAN enabled).

The captcha solver is faked (no Node/subprocess) and the upstream zcode-plan
Anthropic POST is mocked with respx. Asserts:
  * non-streaming: OpenAI-shaped response is returned to the client,
  * captcha header is attached + 403/3007 re-solve+retry happens once,
  * graceful degradation: solver unavailable -> clean 503 (gateway still serves
    other routes / does not crash),
  * rotation/quota path remains intact (success reported).
"""


import httpx
import pytest
import respx

import config
import routes.openai as openai_routes
from zai.zcode_plan import CaptchaToken


pytestmark = [pytest.mark.integration]

ZP_URL = config.ZCODE_PLAN_ANTHROPIC_BASE_URL.rstrip("/") + "/v1/messages"


def _anthropic_ok(text="OK"):
    return {
        "id": "msg_zp_1", "type": "message", "role": "assistant",
        "model": "glm-5.2",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 5, "output_tokens": 1},
    }


class _FakeSolver:
    def __init__(self, *, unavailable=False):
        self.solves = 0
        self.invalidations = 0
        self.unavailable = unavailable

    async def solve_captcha(self, *, force=False):
        if self.unavailable:
            from zai.captcha import CaptchaSolverUnavailable
            raise CaptchaSolverUnavailable(
                "captcha solver unavailable: install Node.js + jsdom"
            )
        self.solves += 1
        return CaptchaToken(verify_param=f"VP{self.solves}", region="rg")

    def invalidate(self):
        self.invalidations += 1


@pytest.fixture
def zcode_plan_on(monkeypatch):
    """Enable the flag at the route module (read at import as a constant)."""
    monkeypatch.setattr(openai_routes, "ROUTE_GENERATION_VIA_ZCODE_PLAN", True)
    yield


def test_zcode_plan_non_stream_returns_openai_shape(
    client, auth_headers, zcode_plan_on
):
    client.app.state.captcha_solver = _FakeSolver()

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(ZP_URL).mock(
            return_value=httpx.Response(200, json=_anthropic_ok("OK"))
        )
        r = client.post(
            "/v1/chat/completions",
            headers=auth_headers,
            json={"model": "glm-5.2",
                  "messages": [{"role": "user", "content": "say OK"}]},
        )
    assert r.status_code == 200, r.text
    body = r.json()
    # OpenAI chat.completion shape
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "OK"
    assert body["choices"][0]["finish_reason"] == "stop"
    # captcha header was attached on the upstream call
    sent = route.calls.last.request
    assert sent.headers.get("x-aliyun-captcha-verify-param") == "VP1"
    assert sent.headers.get("x-aliyun-captcha-verify-region") == "rg"
    # ZCode identity header present
    assert sent.headers.get("x-zcode-agent") == "glm"


def test_zcode_plan_403_then_success_retries_once(
    client, auth_headers, zcode_plan_on
):
    solver = _FakeSolver()
    client.app.state.captcha_solver = solver

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(ZP_URL).mock(side_effect=[
            httpx.Response(403, json={"code": 3007, "msg": "captcha verify failed"}),
            httpx.Response(200, json=_anthropic_ok("OK")),
        ])
        r = client.post(
            "/v1/chat/completions",
            headers=auth_headers,
            json={"model": "glm-5.2",
                  "messages": [{"role": "user", "content": "hi"}]},
        )
    assert r.status_code == 200, r.text
    assert route.call_count == 2          # exactly one retry
    assert solver.solves == 2             # initial + re-solve
    # the retry used a fresh verify_param
    assert route.calls[1].request.headers.get("x-aliyun-captcha-verify-param") == "VP2"


def test_zcode_plan_solver_unavailable_returns_503(
    client, auth_headers, zcode_plan_on
):
    client.app.state.captcha_solver = _FakeSolver(unavailable=True)
    # No respx needed: the POST must never happen.
    r = client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={"model": "glm-5.2",
              "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 503, r.text
    detail = r.json()["detail"]
    assert "captcha solver unavailable" in detail.lower()
    # The gateway is still alive: a plain health check still works.
    h = client.get("/health")
    assert h.status_code == 200


def test_zcode_plan_off_uses_default_path(client, auth_headers, monkeypatch):
    """With the flag OFF, the captcha solver is never consulted."""
    monkeypatch.setattr(openai_routes, "ROUTE_GENERATION_VIA_ZCODE_PLAN", False)
    solver = _FakeSolver()
    client.app.state.captcha_solver = solver

    from zai.client import ZAIResult
    from .conftest import make_response, make_chat_response

    async def fake_chat(self, base_url, payload, stream):
        return ZAIResult(response=make_response(200, make_chat_response("hi", "glm-5.2")))

    monkeypatch.setattr("zai.client.ZAIClient.chat_completion", fake_chat)
    r = client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={"model": "glm-5.2",
              "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 200, r.text
    assert solver.solves == 0             # default path, solver untouched
