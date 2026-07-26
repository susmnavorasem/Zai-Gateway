# -*- coding: utf-8 -*-

"""
Anthropic-compatible routes for ZAI Gateway.

Endpoint:
- POST /v1/messages   Anthropic Messages API (stream + non-stream)

Routing strategy:
- Text requests are sent to Z.AI's native Anthropic endpoint
  (https://api.z.ai/api/anthropic/v1/messages). Because that endpoint speaks
  the Anthropic protocol natively, both the request and the streaming SSE are
  proxied through with minimal transformation.
- Vision requests (image content) must use the General (OpenAI) API, which has
  no Anthropic protocol. For these we convert Anthropic -> OpenAI, call the
  General chat completions endpoint, and convert the response back to Anthropic
  (non-streaming; streaming vision is collected then emitted as a single
  Anthropic message_* event sequence).

Integrates with AccountManager for sequential, quota-aware failover.
"""

import hmac
import json
import re
import uuid
from typing import Any, Dict, Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Security
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader
from loguru import logger

from config import (
    PROXY_API_KEY,
    MAX_RETRIES,
    BASE_RETRY_DELAY,
    CONNECT_TIMEOUT,
    REQUEST_TIMEOUT,
    STREAMING_READ_TIMEOUT,
    MAX_FAILOVER_ATTEMPTS,
)
from models.anthropic import MessagesRequest
from zai.account_errors import (
    classify_error,
    is_quota_error,
    is_waf_block,
    ErrorType,
    detect_200_business_error,
    classify_business_error,
    is_business_quota_error,
    is_transient_overload,
)
from zai.client import ZAIClient
from zai.converters_anthropic import (
    build_zai_payload_from_anthropic,
    openai_response_to_anthropic,
)
from zai.model_router import route, messages_have_images


api_key_header = APIKeyHeader(name="Authorization", auto_error=False)
x_api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)


# [DIAGNOSTIC — raw-upstream logging, DEBUG-gated. See _diag_log_upstream.]
_SECRET_RE = re.compile(
    r"(?i)(Bearer\s+)([A-Za-z0-9._\-]{12,})|(eyJ[A-Za-z0-9._\-]{12,})"
)


def _redact_secrets(text: str) -> str:
    """Mask anything that looks like a Bearer token / JWT for safe logging."""
    def _sub(m: "re.Match[str]") -> str:
        if m.group(1):
            return f"{m.group(1)}<redacted>"
        return "<redacted-jwt>"

    return _SECRET_RE.sub(_sub, text)


def _diag_log_upstream(label: str, status_code: int, headers, body: bytes) -> None:
    """Debug-only raw-upstream log for diagnosis (gated behind LOG_LEVEL=DEBUG).

    Emits the first 2KB of the upstream body (secrets redacted) only when the
    effective log level enables DEBUG, so it never clutters production logs.
    """
    # loguru exposes level filtering via a numeric threshold per sink; compare
    # the DEBUG level's number against the core's effective min level.
    if logger.level("DEBUG").no < logger._core.min_level:  # type: ignore[attr-defined]
        return
    try:
        ct = headers.get("content-type") if headers else None
    except Exception:  # noqa: BLE001
        ct = None
    snippet = _redact_secrets(body[:2000].decode("utf-8", errors="replace"))
    logger.debug(
        f"[DIAG {label}] upstream status={status_code} "
        f"content-type={ct!r} body[:2000]={snippet}"
    )


async def verify_api_key(
    auth_header: str = Security(api_key_header),
    x_api_key: str = Security(x_api_key_header),
) -> bool:
    """
    Validate the client key.

    Accepts either `Authorization: Bearer {key}` (OpenAI-style) or
    `x-api-key: {key}` (Anthropic-style).
    """
    if auth_header and hmac.compare_digest(auth_header, f"Bearer {PROXY_API_KEY}"):
        return True
    if x_api_key and hmac.compare_digest(x_api_key, PROXY_API_KEY):
        return True
    logger.warning("Rejected Anthropic request with invalid API key")
    raise HTTPException(status_code=401, detail="Invalid or missing API Key")


router = APIRouter()


def _waf_blocked_response(*, cooling_down: bool = False) -> JSONResponse:
    """Build the clean 429 ``upstream_blocked`` error (Anthropic shape) returned
    on an Aliyun WAF block and during the post-block generation cooldown.

    The response SHAPE is identical in both cases (type ``upstream_blocked``);
    only the human-readable hint differs. Never leaks the raw WAF HTML page.
    """
    if cooling_down:
        message = (
            "Upstream is cooling down after a recent block (Aliyun WAF). "
            "Backing off to let it clear; retry shortly."
        )
    else:
        message = (
            "Upstream temporarily blocked the request (Aliyun WAF). "
            "This is usually a transient IP rate-limit; retry shortly."
        )
    return JSONResponse(
        status_code=429,
        content={"type": "error", "error": {
            "type": "upstream_blocked", "message": message}},
    )


def _sse(event: str, data: Dict[str, Any]) -> str:
    """Format a single Anthropic SSE event line."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _anthropic_stream_from_message(message: Dict[str, Any]):
    """
    Emit an Anthropic SSE sequence for a fully-formed (non-streamed) message.

    Used for the vision path where the upstream is OpenAI (General API): we
    collect the full response, convert it, then replay it as Anthropic stream
    events so streaming clients still work.
    """
    msg_id = message.get("id", f"msg_{uuid.uuid4().hex[:24]}")
    model = message.get("model", "")

    # message_start
    yield _sse("message_start", {
        "type": "message_start",
        "message": {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": message.get("usage", {"input_tokens": 0, "output_tokens": 0}),
        },
    })

    blocks = message.get("content", [])
    for index, block in enumerate(blocks):
        btype = block.get("type")
        if btype == "text":
            yield _sse("content_block_start", {
                "type": "content_block_start",
                "index": index,
                "content_block": {"type": "text", "text": ""},
            })
            yield _sse("content_block_delta", {
                "type": "content_block_delta",
                "index": index,
                "delta": {"type": "text_delta", "text": block.get("text", "")},
            })
            yield _sse("content_block_stop", {
                "type": "content_block_stop", "index": index,
            })
        elif btype == "tool_use":
            yield _sse("content_block_start", {
                "type": "content_block_start",
                "index": index,
                "content_block": {
                    "type": "tool_use",
                    "id": block.get("id", ""),
                    "name": block.get("name", ""),
                    "input": {},
                },
            })
            yield _sse("content_block_delta", {
                "type": "content_block_delta",
                "index": index,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": json.dumps(block.get("input", {}), ensure_ascii=False),
                },
            })
            yield _sse("content_block_stop", {
                "type": "content_block_stop", "index": index,
            })

    yield _sse("message_delta", {
        "type": "message_delta",
        "delta": {
            "stop_reason": message.get("stop_reason", "end_turn"),
            "stop_sequence": None,
        },
        "usage": message.get("usage", {"output_tokens": 0}),
    })
    yield _sse("message_stop", {"type": "message_stop"})


async def _read_error(response) -> tuple[str, str]:
    """Parse an upstream error body into (message, reason)."""
    try:
        raw = await response.aread()
        text = raw.decode("utf-8", errors="replace")
    except Exception:
        return "Unknown error", ""
    message, reason = text, ""
    try:
        data = json.loads(text)
        err = data.get("error", data) if isinstance(data, dict) else {}
        if isinstance(err, dict):
            message = err.get("message", text)
            reason = str(err.get("code", "")) or str(err.get("type", ""))
        if isinstance(data, dict) and not reason:
            reason = str(data.get("code", ""))
    except (json.JSONDecodeError, AttributeError):
        pass
    return message, reason


async def _passthrough_stream(response):
    """
    Proxy an upstream Anthropic SSE byte stream to the client, closing the
    response and its owning streaming client in a finally block.

    ``response`` is passed explicitly (not captured from a loop closure) so each
    streaming request binds to its own response — fixes B023 late-binding where
    a generator defined inside the failover loop resolved ``response`` to the
    last iteration's value.
    """
    owner = getattr(response, "_zai_owner_client", None)
    try:
        async for chunk in response.aiter_bytes():
            yield chunk
    finally:
        try:
            await response.aclose()
        except Exception:  # noqa: BLE001
            pass
        if owner is not None:
            try:
                await owner.aclose()
            except Exception:  # noqa: BLE001
                pass


async def _native_anthropic_request(
    api_key: str,
    base_url: str,
    payload: Dict[str, Any],
    stream: bool,
    shared_client: httpx.AsyncClient,
):
    """
    Call Z.AI's native Anthropic /v1/messages endpoint with retry.

    Returns an httpx.Response (open if streaming) or raises on network failure
    after exhausting retries. Mirrors ZAIClient retry semantics but targets the
    Anthropic protocol path.
    """
    import asyncio

    url = f"{base_url.rstrip('/')}/v1/messages"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
        "Accept-Language": "en-US,en",
    }

    last_error = None
    # Defect H: mirror the client.py fix. On a retryable status (429/5xx) the
    # streaming response + its owner client are closed before retrying, so
    # storing the (closed) response would make the route read a StreamClosed
    # error and lose the error body -> misclassification. Buffer status/headers/
    # body/request and rebuild a buffered response after retries are exhausted.
    last_status: Optional[int] = None
    last_headers: Optional[httpx.Headers] = None
    last_content: bytes = b""
    last_request: Optional[httpx.Request] = None

    for attempt in range(MAX_RETRIES):
        try:
            if stream:
                headers["Connection"] = "close"
                client = httpx.AsyncClient(
                    timeout=httpx.Timeout(
                        connect=CONNECT_TIMEOUT,
                        read=STREAMING_READ_TIMEOUT,
                        write=CONNECT_TIMEOUT,
                        pool=CONNECT_TIMEOUT,
                    ),
                    follow_redirects=True,
                )
                try:
                    req = client.build_request("POST", url, json=payload, headers=headers)
                    response = await client.send(req, stream=True)
                except BaseException:
                    # Defect I (mirror of zcode_generation._post_once): a
                    # network/build failure before a streaming response is
                    # produced would leak the freshly created per-request
                    # AsyncClient (the caller only inspects the exception). Close
                    # it here, then re-raise into the shared network-error arm.
                    try:
                        await client.aclose()
                    except Exception:  # noqa: BLE001
                        pass
                    raise
                # Attach the owning client so caller can close it.
                response._zai_owner_client = client  # type: ignore[attr-defined]
            else:
                response = await shared_client.post(
                    url, json=payload, headers=headers, timeout=REQUEST_TIMEOUT
                )

            if response.status_code == 200:
                return response, None
            if response.status_code == 429 or 500 <= response.status_code < 600:
                last_status = response.status_code
                last_headers = response.headers
                last_request = response.request
                try:
                    last_content = await response.aread()
                except Exception:  # noqa: BLE001 - body read is best-effort
                    last_content = b""
                delay = BASE_RETRY_DELAY * (2 ** attempt)
                if stream:
                    try:
                        await response.aclose()
                        await response._zai_owner_client.aclose()  # type: ignore[attr-defined]
                    except Exception:
                        pass
                # Only back off when another attempt will follow; on the final
                # attempt skip the sleep and let the loop end so the buffered
                # response is rebuilt below.
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(delay)
                continue
            return response, None
        except (httpx.TimeoutException, httpx.RequestError) as e:
            last_error = f"{type(e).__name__}: {e}"
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(BASE_RETRY_DELAY * (2 ** attempt))

    if last_status is not None:
        rebuilt = httpx.Response(
            status_code=last_status,
            headers=last_headers or {},
            content=last_content,
            request=last_request,
        )
        return rebuilt, None
    return None, last_error or "Unknown network error"


@router.post("/v1/messages", dependencies=[Depends(verify_api_key)])
async def messages(request: Request, request_data: MessagesRequest):
    """
    Anthropic Messages endpoint with multi-account failover.

    Text -> native Anthropic upstream (protocol passthrough).
    Vision -> OpenAI General API, converted to/from Anthropic format.
    """
    logger.info(
        f"/v1/messages model={request_data.model} stream={request_data.stream}"
    )
    # Per-chat sticky key: OpenCode sends a stable id per chat (X-Session-Id,
    # mirrored by x-session-affinity). None if absent -> legacy global rotation.
    session_key = (
        request.headers.get("x-session-id")
        or request.headers.get("x-session-affinity")
    )

    manager = request.app.state.account_manager
    shared_client = request.app.state.http_client

    # Anti-WAF pacing: if a recent Aliyun WAF block opened the global cooldown,
    # fail fast with the clean upstream_blocked 429 WITHOUT solving a captcha or
    # POSTing upstream (covers both native and vision generation paths), so we
    # stop hammering a blocked IP and give the WAF time to clear. Auto-expires.
    if manager.is_waf_cooldown_active():
        logger.info("anthropic generation skipped: WAF cooldown active")
        return _waf_blocked_response(cooling_down=True)

    has_images = messages_have_images(request_data.messages)
    # Vision must go through the OpenAI General API (no Anthropic protocol there).
    use_anthropic_native = not has_images
    decision = route(request_data.model, request_data.messages, anthropic=use_anthropic_native)

    all_ids = list(manager.accounts.keys())
    if not all_ids:
        raise HTTPException(status_code=503, detail="No accounts configured")
    # A request must be able to try EVERY account once (full quota/1305 sweep),
    # while the *2 retry inflation stays bounded. The len(all_ids) floor keeps a
    # legitimate failover from being shrunk below a single full sweep by a small
    # MAX_FAILOVER_ATTEMPTS; MAX_FAILOVER_ATTEMPTS acts as a ceiling on the *2
    # inflation. WAF hammering is NOT reintroduced: a WAF block short-circuits
    # the loop (immediate return) and the global cooldown fast-fails subsequent
    # requests. See config.MAX_FAILOVER_ATTEMPTS.
    max_attempts = max(1, min(len(all_ids) * 2, max(len(all_ids), MAX_FAILOVER_ATTEMPTS)))

    tried: set = set()
    last_msg = None
    last_status = None

    for _ in range(max_attempts):
        account = await manager.get_next_account(
            exclude_accounts=tried, model=request_data.model, session_key=session_key
        )
        if account is None:
            detail = "No available accounts."
            if last_msg:
                detail += f" Last error: {last_msg}"
            raise HTTPException(status_code=last_status or 503, detail=detail)
        tried.add(account.id)

        try:
            if use_anthropic_native:
                # ---- Native Anthropic passthrough ----
                payload = _anthropic_native_payload(request_data, decision.model)
                response, net_err = await _native_anthropic_request(
                    account.api_key, decision.base_url, payload,
                    request_data.stream, shared_client,
                )

                if response is None:
                    last_msg, last_status = net_err, 502
                    await manager.report_failure(
                        account.id, ErrorType.RECOVERABLE, 502, net_err
                    )
                    if len(all_ids) == 1:
                        break
                    continue

                if response.status_code == 200:
                    if request_data.stream:
                        # Provisional success: a 200 business-error delivered as
                        # a non-SSE body would only surface mid-stream and can't
                        # be retracted here. Count success up-front for streams.
                        await manager.report_success(account.id)
                        return StreamingResponse(
                            _passthrough_stream(response),
                            media_type="text/event-stream",
                        )
                    body = await response.aread()
                    # [DIAGNOSTIC — temporary] log raw upstream body before parse.
                    _diag_log_upstream(
                        "anthropic-native non-stream",
                        response.status_code, response.headers, body,
                    )
                    data = json.loads(body.decode("utf-8", errors="replace"))

                    # The native Anthropic upstream can return HTTP 200 with a
                    # business-error envelope {"code": <n>, "msg": "..."} (e.g.
                    # 1005 "exceed quota limit") instead of a real Messages
                    # object. Detect it here so a 200 business error is routed
                    # into the failover path, not returned as an empty message.
                    biz_err = detect_200_business_error(data)
                    if biz_err is not None:
                        bmsg, bcode, breason = biz_err
                        last_msg = bmsg
                        last_status = 502
                        err_type = classify_business_error(breason, bcode)
                        quota_hit = is_business_quota_error(breason, bcode)
                        overload = is_transient_overload(bcode, breason)
                        await manager.report_failure(
                            account.id, err_type, last_status, breason,
                            quota_exhausted=quota_hit, model=request_data.model,
                            transient=overload,
                        )
                        if err_type == ErrorType.FATAL:
                            logger.warning(
                                f"FATAL anthropic business error code={bcode}: "
                                f"{bmsg[:120]}"
                            )
                            return JSONResponse(
                                status_code=400,
                                content={"type": "error", "error": {
                                    "type": "api_error",
                                    "message": bmsg, "code": bcode or 400}},
                            )
                        if len(all_ids) == 1:
                            break
                        logger.info(
                            f"Recoverable anthropic business error code={bcode} "
                            f"on {account.id}, trying next"
                        )
                        continue

                    await manager.report_success(account.id)
                    return JSONResponse(content=data)

                # Error path.
                message, reason = await _read_error(response)
                owner = getattr(response, "_zai_owner_client", None)
                if owner is not None:
                    try:
                        await owner.aclose()
                    except Exception:
                        pass

                # Aliyun WAF block: the zcode-plan upstream sits behind Aliyun
                # WAF, which answers a transiently-flagged IP with an HTML
                # interstitial (observed as HTTP 405 + "<!doctype html ...>" /
                # "errors.aliyun.com" / "potential threats to the server"). Never
                # forward that raw HTML page to the client; return a short, clean
                # JSON error instead. Presentation fix only -- classification /
                # failover below is unchanged.
                if is_waf_block(response.status_code, message):
                    logger.warning(
                        f"Aliyun WAF block on {account.id} "
                        f"(HTTP {response.status_code}); returning clean error"
                    )
                    # Open the global generation cooldown so subsequent requests
                    # back off instead of re-tripping the blocked IP.
                    manager.mark_waf_block()
                    await manager.report_failure(
                        account.id, ErrorType.FATAL, response.status_code,
                        "aliyun waf block", model=request_data.model,
                    )
                    return _waf_blocked_response()

                last_msg, last_status = message, response.status_code
                err_type = classify_error(response.status_code, reason)
                quota_hit = is_quota_error(response.status_code, reason)
                overload = is_transient_overload(0, reason)
                await manager.report_failure(
                    account.id, err_type, response.status_code, reason,
                    quota_exhausted=quota_hit, model=request_data.model,
                    transient=overload,
                )
                if err_type == ErrorType.FATAL:
                    return JSONResponse(
                        status_code=response.status_code,
                        content={"type": "error", "error": {
                            "type": "api_error", "message": message}},
                    )
                if len(all_ids) == 1:
                    break
                continue

            # ---- Vision path: OpenAI General API + conversion ----
            payload = build_zai_payload_from_anthropic(request_data, decision.model)
            # Force non-streaming upstream; we synthesize Anthropic stream if needed.
            payload["stream"] = False
            client = ZAIClient(account.api_key, shared_client=shared_client)
            result = await client.chat_completion(
                decision.base_url, payload, stream=False
            )

            if result.response is None:
                await client.close()
                last_msg, last_status = result.network_error, 502
                await manager.report_failure(
                    account.id, ErrorType.RECOVERABLE, 502, result.network_error
                )
                if len(all_ids) == 1:
                    break
                continue

            response = result.response
            if response.status_code == 200:
                await manager.report_success(account.id)
                body = await response.aread()
                await client.close()
                # [DIAGNOSTIC — temporary] log raw OpenAI upstream body before
                # converting it back to Anthropic (vision path).
                _diag_log_upstream(
                    "anthropic-vision non-stream",
                    response.status_code, response.headers, body,
                )
                openai_data = json.loads(body.decode("utf-8", errors="replace"))
                anthropic_msg = openai_response_to_anthropic(
                    openai_data, request_data.model
                )
                if request_data.stream:
                    return StreamingResponse(
                        _anthropic_stream_from_message(anthropic_msg),
                        media_type="text/event-stream",
                    )
                return JSONResponse(content=anthropic_msg)

            message, reason = await _read_error(response)
            await client.close()

            # Aliyun WAF block (see native-Anthropic path above): return a clean
            # JSON error instead of forwarding the raw HTML interstitial.
            if is_waf_block(response.status_code, message):
                logger.warning(
                    f"Aliyun WAF block on {account.id} "
                    f"(HTTP {response.status_code}); returning clean error"
                )
                # Open the global generation cooldown so subsequent requests
                # back off instead of re-tripping the blocked IP.
                manager.mark_waf_block()
                await manager.report_failure(
                    account.id, ErrorType.FATAL, response.status_code,
                    "aliyun waf block", model=request_data.model,
                )
                return _waf_blocked_response()

            last_msg, last_status = message, response.status_code
            err_type = classify_error(response.status_code, reason)
            quota_hit = is_quota_error(response.status_code, reason)
            overload = is_transient_overload(0, reason)
            await manager.report_failure(
                account.id, err_type, response.status_code, reason,
                quota_exhausted=quota_hit, model=request_data.model,
                transient=overload,
            )
            if err_type == ErrorType.FATAL:
                return JSONResponse(
                    status_code=response.status_code,
                    content={"type": "error", "error": {
                        "type": "api_error", "message": message}},
                )
            if len(all_ids) == 1:
                break
            continue

        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            logger.error(f"Internal error in /v1/messages: {e}")
            # Don't leak exception internals to the client (logged above).
            raise HTTPException(status_code=500, detail="Internal Server Error") from e

    if len(all_ids) == 1 and last_status:
        raise HTTPException(status_code=last_status, detail=last_msg or "Upstream error")
    detail = "All accounts failed."
    if last_msg:
        detail += f" Last error: {last_msg}"
    raise HTTPException(status_code=503, detail=detail)


def _anthropic_native_payload(request_data: MessagesRequest, model: str) -> Dict[str, Any]:
    """
    Build a native Anthropic Messages payload for Z.AI's Anthropic endpoint.

    Since the upstream speaks Anthropic natively, we forward the request mostly
    as-is, overriding the model with the routed one and normalizing message
    content to plain dicts.
    """
    def _msg(m: Any) -> Dict[str, Any]:
        if hasattr(m, "model_dump"):
            return m.model_dump(exclude_none=True)
        return dict(m)

    payload: Dict[str, Any] = {
        "model": model,
        "messages": [_msg(m) for m in request_data.messages],
        "max_tokens": request_data.max_tokens,
        "stream": bool(request_data.stream),
    }
    if request_data.system is not None:
        payload["system"] = request_data.system
    if request_data.temperature is not None:
        payload["temperature"] = request_data.temperature
    if request_data.top_p is not None:
        payload["top_p"] = request_data.top_p
    if request_data.top_k is not None:
        payload["top_k"] = request_data.top_k
    if request_data.stop_sequences:
        payload["stop_sequences"] = request_data.stop_sequences
    if request_data.tools:
        payload["tools"] = [
            t.model_dump(exclude_none=True) if hasattr(t, "model_dump") else t
            for t in request_data.tools
        ]
    if request_data.tool_choice is not None:
        payload["tool_choice"] = request_data.tool_choice
    if request_data.thinking is not None:
        payload["thinking"] = (
            request_data.thinking.model_dump(exclude_none=True)
            if hasattr(request_data.thinking, "model_dump")
            else request_data.thinking
        )
    return payload
