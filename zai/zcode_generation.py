# -*- coding: utf-8 -*-

"""
zcode-plan generation executor.

When ``config.ROUTE_GENERATION_VIA_ZCODE_PLAN`` is enabled, chat generation is
routed to the ZCode "Coding Plan" backend's ONLY working generation handler:

    POST https://zcode.z.ai/api/v1/zcode-plan/anthropic/v1/messages
        Authorization: Bearer {zcode_jwt}
        anthropic-version: 2023-06-01
        + ZCode desktop identity headers
        + x-aliyun-captcha-verify-param / x-aliyun-captcha-verify-region

This module owns the per-attempt mechanics for ONE account:
  * attach a freshly-minted (or cached) captcha token,
  * POST the Anthropic body (streaming or buffered),
  * on HTTP 403 or body code 3007 ("captcha verify failed"), invalidate the
    captcha token, re-solve, and retry exactly ONCE,
  * surface the upstream response (any status) to the caller for the existing
    classify/rotation machinery.

The request builder lives in ``zcode_plan.py`` (side-effect free); the captcha
solving lives in ``captcha.py``. Account rotation, circuit-breaking and quota
remain owned by the route handlers + AccountManager.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import httpx
from loguru import logger

from config import (
    CONNECT_TIMEOUT,
    REQUEST_TIMEOUT,
    STREAMING_READ_TIMEOUT,
)
from zai import zcode_plan
from zai.captcha import CaptchaSolver, CaptchaSolverUnavailable


# Upstream business code for a failed/absent captcha (HTTP 403 body {"code":3007}).
CAPTCHA_FAIL_CODE = 3007


@dataclass
class ZCodeGenResult:
    """
    Outcome of a zcode-plan generation attempt for one account.

    Attributes:
        response: The httpx.Response (open if streaming) on any HTTP reply.
        owner_client: The per-request client owning a streaming response (the
                      caller MUST close it after consuming the stream). None for
                      buffered / shared-client requests.
        network_error: Set when the request failed at the network level.
        captcha_error: Set when the captcha solver was unavailable / failed, so
                       the route can surface a clear, distinct error.
    """
    response: Optional[httpx.Response] = None
    owner_client: Optional[httpx.AsyncClient] = None
    network_error: Optional[str] = None
    captcha_error: Optional[str] = None


def _body_signals_captcha_failure(raw: bytes) -> bool:
    """Return True if a (buffered) error body carries the 3007 captcha code."""
    if not raw:
        return False
    try:
        data = json.loads(raw.decode("utf-8", errors="replace"))
    except (ValueError, TypeError):
        return False
    if not isinstance(data, dict):
        return False
    code = data.get("code")
    if code == CAPTCHA_FAIL_CODE or str(code) == str(CAPTCHA_FAIL_CODE):
        return True
    err = data.get("error")
    if isinstance(err, dict):
        ecode = err.get("code")
        if ecode == CAPTCHA_FAIL_CODE or str(ecode) == str(CAPTCHA_FAIL_CODE):
            return True
    return False


async def _post_once(
    client: httpx.AsyncClient,
    url: str,
    headers: Dict[str, str],
    body: Dict[str, Any],
    *,
    stream: bool,
) -> Tuple[Optional[httpx.Response], Optional[httpx.AsyncClient]]:
    """
    Perform a single POST. For streaming, build a dedicated client so the open
    response can outlive this call; return it as owner_client for the caller to
    close. For buffered requests reuse the provided (shared) client.

    Defect I: on a network/build error during the streaming path the freshly
    created owner AsyncClient would be lost (the caller only catches the
    exception and returns a network_error result with no client to close),
    leaking a connection/fd per failed streaming attempt. Close the owner here
    if no response is produced, then re-raise so the caller's handling is
    unchanged.
    """
    if stream:
        owner = httpx.AsyncClient(
            timeout=httpx.Timeout(
                connect=CONNECT_TIMEOUT,
                read=STREAMING_READ_TIMEOUT,
                write=CONNECT_TIMEOUT,
                pool=CONNECT_TIMEOUT,
            ),
            follow_redirects=True,
        )
        send_headers = dict(headers)
        send_headers["Connection"] = "close"
        try:
            req = owner.build_request("POST", url, json=body, headers=send_headers)
            resp = await owner.send(req, stream=True)
            return resp, owner
        except BaseException:
            # No response came back: the owner is unowned and must be closed to
            # avoid leaking its connection pool. Re-raise so the caller's
            # network-error handling (which expects no client to close) still
            # applies.
            await _safe_aclose(owner)
            raise

    resp = await client.post(url, json=body, headers=headers, timeout=REQUEST_TIMEOUT)
    return resp, None


async def generate_via_zcode_plan(
    *,
    zcode_jwt: str,
    anthropic_body: Dict[str, Any],
    solver: CaptchaSolver,
    shared_client: httpx.AsyncClient,
    stream: bool,
    account_user_id: str = "",
) -> ZCodeGenResult:
    """
    Execute a single-account generation against the zcode-plan Anthropic
    endpoint, attaching a captcha token and retrying ONCE on 403/3007.

    Args:
        zcode_jwt: The account's zcode-plan JWT (Bearer auth; never logged).
        anthropic_body: Anthropic Messages body. ZCode identity system blocks
                        are injected here (idempotent).
        solver: Shared CaptchaSolver (token cache + concurrency lock).
        shared_client: Gateway shared httpx client (used for buffered requests).
        stream: Whether to request an SSE stream.

    Returns:
        ZCodeGenResult. On captcha unavailability, ``captcha_error`` is set and
        ``response`` is None (caller surfaces a clean error, no rotation churn).
    """
    url = zcode_plan.build_generation_url()
    # Inject the ZCode identity system blocks + zcode-plan body mutations.
    body = dict(anthropic_body)
    # Map the OpenCode model id to the zcode-plan wire id (e.g. glm-5.2 ->
    # GLM-5.2), matching the desktop client / billing capability strings.
    if isinstance(body.get("model"), str):
        body["model"] = zcode_plan.map_model_id(body["model"])
    zcode_plan.inject_system_blocks(body)
    # Coerce message content to the typed-block array form the official AI-SDK
    # client always sends (bare-string content triggers host 3001).
    zcode_plan.normalize_message_content(body)
    # The desktop client sends metadata.user_id = the real account user id only
    # when one exists; it never sends a synthetic placeholder. Mirror that: set
    # the real id when known, otherwise omit metadata entirely.
    uid = (account_user_id or "").strip()
    if uid:
        meta = body.get("metadata")
        if not isinstance(meta, dict):
            meta = {}
        meta["user_id"] = uid
        body["metadata"] = meta
    body = _apply_cache_control(body)

    # First attempt: solve (or reuse cached) captcha and POST.
    try:
        token = await solver.solve_captcha()
    except CaptchaSolverUnavailable as e:
        logger.warning(f"zcode-plan generation blocked: {e}")
        return ZCodeGenResult(captcha_error=str(e))

    headers = zcode_plan.build_headers(zcode_jwt, captcha=token)

    try:
        resp, owner = await _post_once(
            shared_client, url, headers, body, stream=stream
        )
    except (httpx.TimeoutException, httpx.RequestError) as e:
        return ZCodeGenResult(network_error=f"{type(e).__name__}: {e}")

    # Detect the captcha gate. For streaming we must buffer to inspect the body;
    # only do so on a non-200 (a 200 stream is the happy path, pass through).
    needs_retry = False
    if resp.status_code != 200:
        # Any non-200 (INCLUDING 403) may or may not be the captcha gate. A 403
        # is only a captcha failure when the body carries code 3007 (defect 5):
        # inspect the buffered body and only re-solve on that signal; otherwise
        # treat it as a normal non-captcha error (e.g. a genuine 403, 400/3001,
        # 429, 5xx) and surface it without churning the captcha.
        raw = await _peek_body(resp)
        if _body_signals_captcha_failure(raw):
            needs_retry = True
        if not needs_retry:
            # Not a captcha problem (e.g. 400/3001, 429, 5xx). The body has
            # been buffered into raw and rewrapped below, so the original
            # response and its per-request streaming client are no longer
            # needed: close them to avoid leaking a connection/fd (defect A).
            # Also invalidate the now-spent single-use captcha token so the
            # next request mints a fresh one, not a consumed param (defect E).
            await _safe_close(resp, owner)
            solver.invalidate()
            return ZCodeGenResult(
                response=_rebuild_buffered(resp, raw), owner_client=None
            )

    if not needs_retry:
        # 200 (or already returned). Mark the captcha token consumed.
        solver.invalidate()
        return ZCodeGenResult(response=resp, owner_client=owner)

    # ---- Captcha gate hit: invalidate, re-solve, retry ONCE. ----
    logger.info("zcode-plan captcha gate hit (403/3007); re-solving once")
    await _safe_close(resp, owner)
    solver.invalidate()

    try:
        token = await solver.solve_captcha(force=True)
    except CaptchaSolverUnavailable as e:
        logger.warning(f"zcode-plan captcha re-solve failed: {e}")
        return ZCodeGenResult(captcha_error=str(e))

    headers = zcode_plan.build_headers(zcode_jwt, captcha=token)
    try:
        resp, owner = await _post_once(
            shared_client, url, headers, body, stream=stream
        )
    except (httpx.TimeoutException, httpx.RequestError) as e:
        return ZCodeGenResult(network_error=f"{type(e).__name__}: {e}")

    # Token is single-use regardless of outcome.
    solver.invalidate()

    if resp.status_code != 200 and not stream:
        raw = await _peek_body(resp)
        return ZCodeGenResult(response=_rebuild_buffered(resp, raw), owner_client=None)
    return ZCodeGenResult(response=resp, owner_client=owner)


def _apply_cache_control(body: Dict[str, Any]) -> Dict[str, Any]:
    """
    Add anthropic ``cache_control`` to the last user message's last text block,
    mirroring the desktop client (improves prompt caching; harmless if ignored).
    """
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return body
    # Find the last user message.
    for msg in reversed(messages):
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            if content:
                msg["content"] = [{
                    "type": "text",
                    "text": content,
                    "cache_control": {"type": "ephemeral"},
                }]
            return body
        if isinstance(content, list):
            for blk in reversed(content):
                if isinstance(blk, dict) and blk.get("type") == "text":
                    blk.setdefault("cache_control", {"type": "ephemeral"})
                    return body
        return body
    return body


async def _peek_body(resp: httpx.Response) -> bytes:
    """Read a (possibly streaming) response body fully for inspection."""
    try:
        return await resp.aread()
    except Exception:  # noqa: BLE001
        return b""


def _rebuild_buffered(resp: httpx.Response, raw: bytes) -> httpx.Response:
    """
    Wrap an already-read body in a fresh httpx.Response so downstream code
    (which calls .aread()/.json()) can consume it again.
    """
    new = httpx.Response(
        status_code=resp.status_code,
        headers=resp.headers,
        content=raw,
        request=resp.request,
    )
    return new


async def _safe_close(
    resp: Optional[httpx.Response], owner: Optional[httpx.AsyncClient]
) -> None:
    """Best-effort close of a response + its owning streaming client."""
    if resp is not None:
        try:
            await resp.aclose()
        except Exception:  # noqa: BLE001
            pass
    if owner is not None:
        try:
            await owner.aclose()
        except Exception:  # noqa: BLE001
            pass


async def _safe_aclose(client: Optional[httpx.AsyncClient]) -> None:
    """Best-effort close of a standalone client (no response attached)."""
    if client is None:
        return
    try:
        await client.aclose()
    except Exception:  # noqa: BLE001
        pass
