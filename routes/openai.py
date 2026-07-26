# -*- coding: utf-8 -*-

"""
OpenAI-compatible routes for ZAI Gateway.

Endpoints:
- GET  /                      health
- GET  /health                health
- GET  /v1/models             list advertised models
- POST /v1/chat/completions   chat completions (stream + non-stream)

The chat endpoint integrates with AccountManager for sequential, quota-aware
failover across multiple Z.AI accounts, and with the ModelRouter to pick the
correct upstream endpoint (coding for text, general for vision).
"""

import hmac
import json
import re

import httpx
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Security
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader
from loguru import logger

from config import (
    PROXY_API_KEY,
    APP_VERSION,
    ADVERTISED_MODELS,
    context_limit_for,
    ROUTE_GENERATION_VIA_ZCODE_PLAN,
    ROUTE_GENERATION_VIA_ZCODE_BRIDGE,
    ZCODE_BRIDGE_GEN_TIMEOUT,
    MAX_FAILOVER_ATTEMPTS,
)
from models.openai import OpenAIModel, ModelList, ChatCompletionRequest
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
from zai.converters_openai import build_zai_payload
from zai.converters_anthropic import (
    build_anthropic_body_from_openai,
    anthropic_message_to_openai,
    anthropic_sse_line_to_openai,
)
from zai.model_router import route
from zai.zcode_generation import generate_via_zcode_plan, _safe_close


api_key_header = APIKeyHeader(name="Authorization", auto_error=False)


def _waf_blocked_response(*, cooling_down: bool = False) -> JSONResponse:
    """Build the clean 429 ``upstream_blocked`` error returned on an Aliyun WAF
    block (and during the post-block generation cooldown).

    The response SHAPE is identical in both cases (type ``upstream_blocked``);
    only the human-readable hint differs so an operator can tell a live block
    from a back-off. Never leaks the raw WAF HTML page.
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
        content={"error": {"message": message, "type": "upstream_blocked"}},
    )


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


def _try_parse_business_error(buffer: str) -> "Optional[str]":
    """
    Try to parse an accumulated upstream byte buffer as a single JSON object and
    return a human-readable business-error string if it is a 200 business-error
    envelope, else None. Used by the zcode-plan streaming path to detect an
    upstream that returns an error JSON body (not an SSE stream) on HTTP 200.

    Only returns a non-None result when the buffer is a complete JSON object that
    is a business-error envelope (has a business ``code`` + ``msg``/``message``
    and is not a typed Anthropic message). Partial / non-JSON buffers -> None.
    """
    s = buffer.strip()
    if not s or s[0] != "{":
        return None
    try:
        parsed = json.loads(s)
    except (ValueError, TypeError):
        return None
    biz = detect_200_business_error(parsed)
    if biz is None:
        return None
    msg, _code, _reason = biz
    return msg


def _try_parse_business_error_full(buffer: str):
    """Like ``_try_parse_business_error`` but return the full
    ``(message, code_int, reason)`` tuple (or None) so the streaming pre-flight
    can classify + fail over, not just surface a message."""
    s = buffer.strip()
    if not s or s[0] != "{":
        return None
    try:
        parsed = json.loads(s)
    except (ValueError, TypeError):
        return None
    return detect_200_business_error(parsed)


def _coerce_int_code(code) -> int:
    """Best-effort coerce an upstream business/error code to int (0 if N/A)."""
    try:
        return int(code)
    except (TypeError, ValueError):
        return 0


def _parse_sse_block(block: str):
    """Parse one SSE event block into ``(event, data_dict_or_None)``."""
    event = None
    data_str = None
    for line in block.splitlines():
        if line.startswith("event:"):
            event = line[len("event:"):].strip()
        elif line.startswith("data:"):
            data_str = line[len("data:"):].strip()
    data = None
    if data_str:
        try:
            data = json.loads(data_str)
        except (ValueError, TypeError):
            data = None
    if event is None and isinstance(data, dict):
        event = data.get("type")
    return event, data


def _extract_error_event(data) -> "tuple[str, int, str]":
    """Extract ``(message, code_int, reason)`` from an Anthropic ``error`` event
    payload, e.g. {"type":"error","error":{"code":"1305","message":"..."}}."""
    err = (
        data.get("error")
        if isinstance(data, dict) and isinstance(data.get("error"), dict)
        else {}
    )
    msg = (
        (err.get("message") if err else None)
        or (data.get("message") if isinstance(data, dict) else None)
        or "upstream error"
    )
    raw_code = err.get("code") if err else None
    if raw_code is None and isinstance(data, dict):
        raw_code = data.get("code")
    reason = str(raw_code) if raw_code is not None else ""
    return (msg, _coerce_int_code(raw_code), reason)


# Events that prove a healthy Anthropic stream has actually begun producing a
# turn. Seeing any of these BEFORE an ``error`` event means real content is on
# the way, so we commit the stream to the client. (``ping`` / unknown keepalive
# events are deliberately excluded: they prove liveness but not content, so we
# keep peeking past them in case an error follows.)
_HEALTHY_START_EVENTS = frozenset({
    "message_start",
    "content_block_start",
    "content_block_delta",
    "content_block_stop",
    "message_delta",
    "message_stop",
})


def _scan_sse_prefix(text: str):
    """Classify the head of a 200 zcode-plan stream body.

    Returns one of:
      * ``"healthy"`` -> the stream opened with a real content/start event,
      * ``(message, code_int, reason)`` -> the stream opened with an Anthropic
        ``error`` event or a business-error JSON envelope BEFORE any content,
      * ``None`` -> undetermined yet (need more bytes).

    Only the FIRST semantically meaningful event decides the verdict, so a
    transient pre-content overload (1305) is caught while a normal stream that
    later hits a mid-turn error is NOT pre-empted (that case is surfaced by the
    transform generator with the partial content intact).
    """
    stripped = text.lstrip()
    # Non-SSE 200 body: a bare JSON business-error envelope.
    if stripped[:1] == "{":
        biz = _try_parse_business_error_full(text)
        if biz is not None:
            return biz
        return None  # partial / not yet a complete JSON object
    # SSE: inspect complete "\n\n"-delimited event blocks in order.
    rest = text
    while "\n\n" in rest:
        block, rest = rest.split("\n\n", 1)
        event, data = _parse_sse_block(block)
        if event is None:
            continue
        if event == "error" and isinstance(data, dict):
            return _extract_error_event(data)
        if event in _HEALTHY_START_EVENTS:
            return "healthy"
        # ping / comment / unknown keepalive -> keep scanning for a real event.
        continue
    return None


# Max bytes to read while peeking a 200 SSE stream for an immediate (pre-content)
# upstream error before committing to a StreamingResponse. A healthy stream opens
# with ``event: message_start`` and an overload/quota stream with a single
# ``event: error`` / JSON envelope, both well within the first network packet.
_STREAM_PEEK_MAX_BYTES = 65536


async def _peek_stream_for_immediate_error(byte_iter):
    """Read leading chunks from an upstream Anthropic SSE byte iterator until the
    start is classifiable (healthy vs. an immediate error) or the peek budget is
    spent / the stream ends.

    Returns ``(prefix_bytes, err)`` where ``err`` is ``(message, code, reason)``
    if the stream opened with an error BEFORE any content, else ``None``. The
    returned ``prefix_bytes`` is whatever was consumed and MUST be re-emitted
    ahead of the remaining iterator so no content is lost.
    """
    prefix = b""
    text = ""
    async for chunk in byte_iter:
        prefix += chunk
        text = prefix.decode("utf-8", errors="replace").replace("\r\n", "\n")
        verdict = _scan_sse_prefix(text)
        if verdict == "healthy":
            return prefix, None
        if isinstance(verdict, tuple):
            return prefix, verdict
        if len(prefix) >= _STREAM_PEEK_MAX_BYTES:
            return prefix, None
    # EOF during peek: make a final attempt on a residual block that was not
    # terminated by a blank line (short error-only streams).
    if text:
        biz = _try_parse_business_error_full(text)
        if biz is not None:
            return prefix, biz
        event, data = _parse_sse_block(text)
        if event == "error" and isinstance(data, dict):
            return prefix, _extract_error_event(data)
    return prefix, None


async def _drain_after_prefix(prefix: bytes, byte_iter):
    """Yield an already-consumed ``prefix`` then continue the upstream iterator,
    so peeking the stream head does not drop those bytes from the client."""
    if prefix:
        yield prefix
    async for chunk in byte_iter:
        yield chunk


async def verify_api_key(auth_header: str = Security(api_key_header)) -> bool:
    """Validate the client Authorization header against PROXY_API_KEY."""
    expected = f"Bearer {PROXY_API_KEY}"
    if not auth_header or not hmac.compare_digest(auth_header, expected):
        logger.warning("Rejected request with invalid API key")
        raise HTTPException(status_code=401, detail="Invalid or missing API Key")
    return True


router = APIRouter()


@router.get("/")
async def root():
    """Basic liveness response."""
    return {"status": "ok", "message": "ZAI Gateway is running", "version": APP_VERSION}


@router.get("/health")
async def health():
    """Detailed health response."""
    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "version": APP_VERSION,
    }


@router.get("/v1/models", response_model=ModelList, dependencies=[Depends(verify_api_key)])
async def get_models():
    """
    Return the configured list of advertised models.

    Each entry carries the model's context window (context_length /
    context_window / max_tokens) so clients can size requests accordingly.
    """
    models = []
    for m in ADVERTISED_MODELS:
        ctx = context_limit_for(m)
        models.append(
            OpenAIModel(
                id=m,
                owned_by="z.ai",
                description="GLM model via Z.AI",
                context_length=ctx,
                context_window=ctx,
                max_tokens=ctx,
            )
        )
    return ModelList(data=models)


async def _read_error(response) -> tuple[str, str]:
    """
    Read and parse an error response body.

    Returns:
        (message, reason) where message is human-readable and reason is the
        upstream error code/reason string used for classification.
    """
    try:
        raw = await response.aread()
        text = raw.decode("utf-8", errors="replace")
    except Exception:
        return "Unknown error", ""

    message = text
    reason = ""
    try:
        data = json.loads(text)
        err = data.get("error", data) if isinstance(data, dict) else {}
        if isinstance(err, dict):
            message = err.get("message", text)
            reason = str(err.get("code", "")) or str(err.get("type", ""))
        # Z.AI sometimes uses top-level "code"/"message".
        if isinstance(data, dict) and not reason:
            reason = str(data.get("code", ""))
    except (json.JSONDecodeError, AttributeError):
        pass
    return message, reason


async def _proxy_stream(response, client, account_id: str):
    """
    Async generator: proxy an upstream SSE byte stream to the client, then close
    the per-request response + client in a finally block.

    ``response`` and ``client`` are passed as explicit arguments (not captured
    from a loop closure) so each streaming request binds to its own pair — this
    fixes the B023 late-binding bug where a generator defined inside the failover
    loop would resolve ``response``/``client`` to the last iteration's values.
    """
    try:
        async for chunk in response.aiter_bytes():
            yield chunk
    except Exception as e:  # noqa: BLE001
        logger.error(f"Streaming error on {account_id}: {e}")
    finally:
        try:
            await response.aclose()
        except Exception:  # noqa: BLE001
            pass
        await client.close()
        logger.info(f"Streaming completed for {account_id}")


def _openai_sse_from_anthropic_stream(
    response, owner_client, model: str, msg_id: str, source=None
):
    """
    Async generator: transform an upstream Anthropic SSE stream (zcode-plan)
    into OpenAI chat.completion.chunk SSE for OpenCode, terminated by [DONE].

    ``source`` is the async byte iterator to read from. When the caller has
    already peeked the stream head (to fail over on an immediate pre-content
    upstream error), it passes a combined prefix+remainder iterator here so no
    bytes are lost; when omitted, the raw ``response.aiter_bytes()`` is used.
    """
    async def gen():
        buffer = ""
        # The zcode-plan upstream can return HTTP 200 with a single JSON
        # business-error envelope ({"code": 1005, "msg": "exceed quota limit"})
        # instead of an SSE stream. Detect that case: if the buffered bytes parse
        # as a business error and contain no SSE framing, emit a terminal chunk
        # carrying the error message so the client sees a real failure rather
        # than a silently empty stream.
        business_error_logged = False
        # Whether a terminal finish_reason chunk has already been emitted (via
        # the normal message_delta path, the business-error path, or the except
        # path). Used to avoid a missing terminator on clean EOF and to avoid a
        # duplicate terminator when the normal path already sent one (defect 4).
        finished = False
        # Per-stream map of Anthropic content-block index -> 0-based OpenAI
        # tool_calls index. Threaded through every event so a tool_use block
        # appearing after a text/image block still gets OpenAI index 0 (not the
        # Anthropic block index).
        tool_index_map: dict[int, int] = {}

        def _encode_chunk(chunk):
            return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8")

        async def _process_block(block):
            """Parse one SSE event block and yield OpenAI chunk bytes.

            Sets ``finished`` when a chunk carrying a finish_reason is emitted so
            the read-loop tail can avoid double-terminating the stream.
            """
            nonlocal finished
            event = None
            data_str = None
            for line in block.splitlines():
                if line.startswith("event:"):
                    event = line[len("event:"):].strip()
                elif line.startswith("data:"):
                    data_str = line[len("data:"):].strip()
            if not data_str:
                return
            try:
                data = json.loads(data_str)
            except (ValueError, TypeError):
                return
            if event is None:
                event = data.get("type") if isinstance(data, dict) else None
            if not event:
                return
            for chunk in anthropic_sse_line_to_openai(
                event, data, msg_id=msg_id, model=model,
                tool_index_map=tool_index_map,
            ):
                try:
                    if chunk["choices"][0].get("finish_reason") is not None:
                        finished = True
                except (KeyError, IndexError, TypeError):
                    pass
                yield _encode_chunk(chunk)

        byte_iter = source if source is not None else response.aiter_bytes()
        try:
            async for raw in byte_iter:
                buffer += raw.decode("utf-8", errors="replace")
                # Normalize CRLF -> LF so CRLF-delimited ("\r\n\r\n") SSE events
                # still flush; the splitter below only matches "\n\n" (defect 3).
                buffer = buffer.replace("\r\n", "\n")
                # Business-error-on-200 detection (stream variant). Detect a JSON
                # envelope STRUCTURALLY: a real Anthropic SSE stream always begins
                # with event:/data: lines, never a bare "{". A substring check for
                # "data:"/"event:" misfires when the error msg itself contains
                # those tokens, silently dropping the failover (defect 7).
                if not business_error_logged and buffer.lstrip()[:1] == "{":
                    biz = _try_parse_business_error(buffer)
                    if biz is not None:
                        business_error_logged = True
                        logger.warning(
                            f"zcode-plan stream returned 200 business error: {biz}"
                        )
                        err_chunk = {
                            "id": msg_id,
                            "object": "chat.completion.chunk",
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "delta": {"content": f"[upstream error] {biz}"},
                                "finish_reason": None,
                            }],
                        }
                        yield _encode_chunk(err_chunk)
                        fin_chunk = {
                            "id": msg_id,
                            "object": "chat.completion.chunk",
                            "model": model,
                            "choices": [{"index": 0, "delta": {},
                                         "finish_reason": "stop"}],
                        }
                        finished = True
                        yield _encode_chunk(fin_chunk)
                        break
                while "\n\n" in buffer:
                    block, buffer = buffer.split("\n\n", 1)
                    async for piece in _process_block(block):
                        yield piece
            else:
                # Read loop drained normally (no business-error break). Parse any
                # residual final event that was not terminated by "\n\n" (defect
                # 4b), then, if no terminal finish_reason chunk has been emitted
                # (e.g. a clean EOF without an upstream message_delta), emit a
                # synthetic stop chunk so the client sees a clean end-of-turn
                # (defect 4a). Never double-emit when the normal path already
                # sent finish_reason (defect 4c).
                if buffer.strip():
                    async for piece in _process_block(buffer):
                        yield piece
                    buffer = ""
                if not finished:
                    stop_chunk = {
                        "id": msg_id,
                        "object": "chat.completion.chunk",
                        "model": model,
                        "choices": [{"index": 0, "delta": {},
                                     "finish_reason": "stop"}],
                    }
                    finished = True
                    yield _encode_chunk(stop_chunk)
        except Exception as e:  # noqa: BLE001
            # Defect F: a mid-stream upstream error must NOT leave the client with
            # a truncated stream and no terminator (OpenCode would hang). Surface
            # a VISIBLE error marker (not a silent empty stop, which would mask a
            # network truncation as a clean complete turn -- the "writes a couple
            # lines then drops" symptom), then a terminal finish chunk, then fall
            # through to the finally which always sends [DONE].
            logger.error(f"zcode-plan stream transform error: {e}")
            try:
                if not finished:
                    note_chunk = {
                        "id": msg_id,
                        "object": "chat.completion.chunk",
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {"content": "\n[upstream error] stream interrupted"},
                            "finish_reason": None,
                        }],
                    }
                    yield _encode_chunk(note_chunk)
                err_chunk = {
                    "id": msg_id,
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                finished = True
                yield _encode_chunk(err_chunk)
            except Exception:  # noqa: BLE001
                pass
        finally:
            # Always terminate the SSE stream with [DONE], even on error, so the
            # client never hangs waiting for a terminator (defect F).
            try:
                yield b"data: [DONE]\n\n"
            except Exception:  # noqa: BLE001
                pass
            try:
                await response.aclose()
            except Exception:
                pass
            if owner_client is not None:
                try:
                    await owner_client.aclose()
                except Exception:
                    pass
            logger.info("zcode-plan streaming completed")

    return gen()


async def _chat_completions_via_zcode_bridge(
    request: Request, request_data: ChatCompletionRequest
):
    """
    Route chat generation through the ZCode desktop app's UI via CDP bridge.

    This bypasses the raw /zcode-plan/ POST path (which returns 405/3012 for
    free Start Plan accounts). Instead it drives the running ZCode Electron
    app through Chrome DevTools Protocol: types the prompt into the chat UI,
    clicks send, and captures the upstream response.

    MVP limitations:
    - Non-streaming only (stream=true returns 400).
    - Single pinned desktop account (whoever is logged into ZCode).
    - One generation at a time (serialized by asyncio.Lock in the bridge).
    - Prompt is flattened to the last user message text.
    """
    if request_data.stream:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": "Streaming is not yet supported via the ZCode bridge path. Set stream=false.",
                    "type": "invalid_request_error",
                }
            },
        )

    bridge = getattr(request.app.state, "zcode_bridge", None)
    if bridge is None:
        raise HTTPException(status_code=503, detail="ZCode bridge not initialized")

    # Extract the last user message as the prompt (MVP: flat text).
    prompt = ""
    for msg in reversed(request_data.messages):
        if msg.role == "user":
            if isinstance(msg.content, str):
                prompt = msg.content
            elif isinstance(msg.content, list):
                # Extract text from content blocks
                parts = []
                for block in msg.content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(block.get("text", ""))
                    elif isinstance(block, str):
                        parts.append(block)
                prompt = "\n".join(parts)
            break
    if not prompt:
        raise HTTPException(status_code=400, detail="No user message found in request")

    # Map model id to ZCode wire id (e.g. glm-5-turbo -> GLM-5-Turbo).
    from zai.zcode_plan import map_model_id
    wire_model = map_model_id(request_data.model)

    import uuid as _uuid
    import time as _time

    result = await bridge.generate(
        model=wire_model,
        prompt=prompt,
        timeout=ZCODE_BRIDGE_GEN_TIMEOUT,
    )

    if result.error:
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "message": f"ZCode bridge error: {result.error}",
                    "type": "upstream_error",
                }
            },
        )

    # Try to parse the captured body as Anthropic Messages JSON and convert
    # to OpenAI format. If parsing fails, wrap raw text as a simple completion.
    body_text = result.body or ""
    try:
        import json as _json
        anthropic_data = _json.loads(body_text)
        # Check for business errors first
        biz_err = detect_200_business_error(anthropic_data)
        if biz_err is not None:
            err_type, err_msg = biz_err
            return JSONResponse(
                status_code=429,
                content={
                    "error": {
                        "message": err_msg,
                        "type": "upstream_error",
                    }
                },
            )
        # Convert to OpenAI format
        openai_resp = anthropic_message_to_openai(anthropic_data, request_data.model)
        return JSONResponse(status_code=200, content=openai_resp)
    except (ValueError, TypeError, KeyError):
        # Body is not JSON — wrap as a simple text completion
        completion_id = f"chatcmpl-{_uuid.uuid4().hex[:24]}"
        return JSONResponse(
            status_code=200,
            content={
                "id": completion_id,
                "object": "chat.completion",
                "created": int(_time.time()),
                "model": request_data.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": body_text[:8000]},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            },
        )

async def _chat_completions_via_zcode_plan(
    request: Request, request_data: ChatCompletionRequest
):
    """
    Route chat generation through the zcode-plan Anthropic endpoint.

    Converts the OpenAI request to an Anthropic body, attaches a solved captcha
    token, retries once on 403/3007, and converts the Anthropic response back to
    the OpenAI shape OpenCode expects. Preserves sequential, quota-aware
    failover across accounts (same loop shape as the default path).
    """
    manager = request.app.state.account_manager
    shared_client = request.app.state.http_client
    solver = request.app.state.captcha_solver

    # Anti-WAF pacing: if a recent Aliyun WAF block opened the global cooldown,
    # fail fast with the clean upstream_blocked 429 WITHOUT solving a captcha or
    # POSTing upstream, so we stop hammering a blocked IP and give the WAF time
    # to clear. Auto-expires (time-based); generation resumes after the window.
    if manager.is_waf_cooldown_active():
        logger.info("zcode-plan generation skipped: WAF cooldown active")
        return _waf_blocked_response(cooling_down=True)

    decision = route(request_data.model, request_data.messages, anthropic=True)
    anthropic_body = build_anthropic_body_from_openai(request_data, decision.model)

    # Per-chat sticky key (X-Session-Id / x-session-affinity); None -> legacy.
    session_key = (
        request.headers.get("x-session-id")
        or request.headers.get("x-session-affinity")
    )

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
            result = await generate_via_zcode_plan(
                zcode_jwt=account.api_key,
                anthropic_body=anthropic_body,
                solver=solver,
                shared_client=shared_client,
                stream=request_data.stream,
                account_user_id=getattr(account, "user_id", "") or "",
            )
        except Exception as e:  # noqa: BLE001
            logger.error(f"zcode-plan internal error: {e}")
            # Never echo exception text to the client: it can include file
            # paths, attribute names, or fragments referencing the account JWT.
            # The details are already logged server-side above.
            raise HTTPException(status_code=500, detail="Internal Server Error") from e

        if result.captcha_error is not None:
            raise HTTPException(status_code=503, detail=result.captcha_error)

        if result.response is None:
            last_msg, last_status = result.network_error, 502
            await manager.report_failure(
                account.id, ErrorType.RECOVERABLE, 502, result.network_error
            )
            if len(all_ids) == 1:
                break
            continue

        response = result.response
        owner = result.owner_client

        if response.status_code == 200:
            if request_data.stream:
                # A 200 here only means the upstream ACCEPTED the request; it may
                # still open the SSE stream with a pre-content Anthropic ``error``
                # event (e.g. overload/rate-limit code 1305 "model traffic too
                # high") or a business-error JSON envelope, with ZERO content.
                # Previously we committed to StreamingResponse + report_success
                # immediately, so such a stream surfaced "[upstream error]" on the
                # FIRST account with no failover -- unlike the non-streaming path,
                # which rotates across accounts. Peek the stream head first: if it
                # opens with an immediate error, classify + report_failure + try
                # the next account (matching non-streaming behavior); only commit
                # the stream once real content/start events are seen.
                byte_iter = response.aiter_bytes()
                try:
                    prefix, immediate_err = (
                        await _peek_stream_for_immediate_error(byte_iter)
                    )
                except (httpx.TimeoutException, httpx.RequestError) as e:
                    # The upstream socket dropped while we were peeking the SSE
                    # head (before any content reached the client). Treat it as a
                    # recoverable network failure and fail over to the next
                    # account -- same as a pre-stream network error -- instead of
                    # surfacing an unhandled 500.
                    await _safe_close(response, owner)
                    last_msg, last_status = f"{type(e).__name__}: {e}", 502
                    await manager.report_failure(
                        account.id, ErrorType.RECOVERABLE, 502, "stream peek error"
                    )
                    if len(all_ids) == 1:
                        break
                    continue
                if immediate_err is not None:
                    emsg, ecode, ereason = immediate_err
                    await _safe_close(response, owner)
                    last_msg, last_status = emsg, 502
                    err_type = classify_business_error(ereason, ecode)
                    quota_hit = is_business_quota_error(ereason, ecode)
                    overload = is_transient_overload(ecode, ereason)
                    await manager.report_failure(
                        account.id, err_type, last_status, ereason,
                        quota_exhausted=quota_hit, model=request_data.model,
                        transient=overload,
                    )
                    if err_type == ErrorType.FATAL:
                        logger.warning(
                            f"FATAL zcode-plan stream error code={ecode}: "
                            f"{emsg[:120]}"
                        )
                        return JSONResponse(
                            status_code=400,
                            content={"error": {
                                "message": emsg, "type": "zai_api_error",
                                "code": ecode or 400,
                            }},
                        )
                    if len(all_ids) == 1:
                        break
                    logger.info(
                        f"Immediate zcode-plan stream error code={ecode} on "
                        f"{account.id}, trying next account"
                    )
                    continue
                # Healthy stream head (or peek budget spent on keepalives): commit
                # it. Re-emit the peeked prefix ahead of the remaining bytes so no
                # content is lost.
                await manager.report_success(account.id)
                msg_id = f"chatcmpl-{account.id}"
                return StreamingResponse(
                    _openai_sse_from_anthropic_stream(
                        response, owner, request_data.model, msg_id,
                        source=_drain_after_prefix(prefix, byte_iter),
                    ),
                    media_type="text/event-stream",
                )
            try:
                body = await response.aread()
                anthropic_data = json.loads(body.decode("utf-8", errors="replace"))
            finally:
                if owner is not None:
                    try:
                        await owner.aclose()
                    except Exception:
                        pass

            # The zcode-plan upstream returns HTTP 200 with a business-error
            # envelope {"code": 1005, "msg": "exceed quota limit"} for
            # account-level failures, instead of a real Anthropic Messages
            # object. Treat such a body as an upstream error (classify + rotate),
            # NOT as a successful empty message, so the client gets a real error
            # instead of a synthetic {content: null, usage: 0}.
            biz_err = detect_200_business_error(anthropic_data)
            if biz_err is not None:
                bmsg, bcode, breason = biz_err
                last_msg = bmsg
                # Surface as a 502 (bad gateway): the upstream returned a
                # non-message body on a 200, which is an upstream contract fault.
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
                        f"FATAL zcode-plan business error code={bcode}: {bmsg[:120]}"
                    )
                    return JSONResponse(
                        status_code=400,
                        content={"error": {
                            "message": bmsg, "type": "zai_api_error",
                            "code": bcode or 400,
                        }},
                    )
                if len(all_ids) == 1:
                    break
                logger.info(
                    f"Recoverable zcode-plan business error code={bcode} on "
                    f"{account.id}, trying next"
                )
                continue

            openai_data = anthropic_message_to_openai(anthropic_data, request_data.model)
            # Count success only after we've confirmed the 200 body is a real
            # message (not a business-error envelope). The business-error arm
            # above calls report_failure + continues, so we never double-count.
            await manager.report_success(account.id)
            return JSONResponse(content=openai_data)

        message, reason = await _read_error(response)
        if owner is not None:
            try:
                await owner.aclose()
            except Exception:
                pass

        # Aliyun WAF block: the zcode-plan upstream sits behind Aliyun WAF, which
        # answers a transiently-flagged IP with an HTML interstitial (observed as
        # HTTP 405 + "<!doctype html ...>" / "errors.aliyun.com" / "potential
        # threats to the server"). Never forward that raw Chinese HTML page to the
        # OpenCode client; return a short, clean JSON error instead. This is a
        # presentation fix only -- classification/failover below is unchanged.
        if is_waf_block(response.status_code, message):
            logger.warning(
                f"Aliyun WAF block on {account.id} "
                f"(HTTP {response.status_code}); returning clean error to client"
            )
            # Open the global generation cooldown so subsequent requests back
            # off (fail fast, no captcha) instead of re-tripping the blocked IP.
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
            logger.warning(
                f"FATAL zcode-plan error {response.status_code}: {message[:120]}"
            )
            return JSONResponse(
                status_code=response.status_code,
                content={"error": {
                    "message": message, "type": "zai_api_error",
                    "code": response.status_code,
                }},
            )
        if len(all_ids) == 1:
            break
        logger.info(f"Recoverable zcode-plan error on {account.id}, trying next")
        continue

    if len(all_ids) == 1 and last_status:
        raise HTTPException(status_code=last_status, detail=last_msg or "Upstream error")
    detail = "All accounts failed."
    if last_msg:
        detail += f" Last error: {last_msg}"
    raise HTTPException(status_code=503, detail=detail)


@router.post("/v1/chat/completions", dependencies=[Depends(verify_api_key)])
async def chat_completions(request: Request, request_data: ChatCompletionRequest):
    """
    OpenAI-compatible chat completion with multi-account failover.

    Streaming responses are proxied as Server-Sent Events. The first upstream
    response is awaited before returning, so a 200 means Z.AI accepted the
    request and is producing output.
    """
    logger.info(
        f"/v1/chat/completions model={request_data.model} "
        f"stream={request_data.stream}"
    )
    # Per-chat sticky key: OpenCode sends a stable id per chat (X-Session-Id,
    # mirrored by x-session-affinity). None if absent -> legacy global rotation.
    session_key = (
        request.headers.get("x-session-id")
        or request.headers.get("x-session-affinity")
    )

    # zcode-plan generation path (flag-gated). The captured working desktop
    # request shows the zcode-plan Anthropic endpoint accepts text AND image
    # inputs (image base64/url blocks), so vision models (glm-5v-turbo) are
    # routed here too. The OpenAI->Anthropic converter in
    # build_anthropic_body_from_openai already maps image_url content blocks.
    if ROUTE_GENERATION_VIA_ZCODE_BRIDGE:
        return await _chat_completions_via_zcode_bridge(request, request_data)

    if ROUTE_GENERATION_VIA_ZCODE_PLAN:
        return await _chat_completions_via_zcode_plan(request, request_data)

    manager = request.app.state.account_manager
    shared_client = request.app.state.http_client

    # Decide upstream model + endpoint once (does not depend on account).
    decision = route(request_data.model, request_data.messages, anthropic=False)
    payload = build_zai_payload(request_data, decision.model)

    all_ids = list(manager.accounts.keys())
    if not all_ids:
        raise HTTPException(status_code=503, detail="No accounts configured")
    # A request must be able to try EVERY account once (full quota/1305 sweep),
    # while the *2 retry inflation stays bounded. See config.MAX_FAILOVER_ATTEMPTS
    # and the matching comment on the zcode-plan loop above.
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

        # Streaming uses a per-request client; non-streaming reuses the shared one.
        if request_data.stream:
            client = ZAIClient(account.api_key, shared_client=None)
        else:
            client = ZAIClient(account.api_key, shared_client=shared_client)

        try:
            result = await client.chat_completion(
                decision.base_url, payload, stream=request_data.stream
            )

            # Pure network failure -> recoverable, try next account.
            if result.response is None:
                await client.close()
                last_msg = result.network_error
                last_status = 502
                await manager.report_failure(
                    account.id, ErrorType.RECOVERABLE, 502, result.network_error
                )
                if len(all_ids) == 1:
                    break
                continue

            response = result.response

            if response.status_code == 200:
                await manager.report_success(account.id)

                if request_data.stream:
                    return StreamingResponse(
                        _proxy_stream(response, client, account.id),
                        media_type="text/event-stream",
                    )

                # Non-streaming: buffer and return JSON.
                try:
                    body = await response.aread()
                    data = json.loads(body.decode("utf-8", errors="replace"))
                finally:
                    await client.close()
                return JSONResponse(content=data)

            # Non-200 -> classify.
            message, reason = await _read_error(response)
            await client.close()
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
                logger.warning(
                    f"FATAL upstream error {response.status_code}: {message[:120]}"
                )
                return JSONResponse(
                    status_code=response.status_code,
                    content={
                        "error": {
                            "message": message,
                            "type": "zai_api_error",
                            "code": response.status_code,
                        }
                    },
                )

            # RECOVERABLE -> next account.
            if len(all_ids) == 1:
                break
            logger.info(f"Recoverable error on {account.id}, trying next account")
            continue

        except HTTPException:
            await client.close()
            raise
        except Exception as e:  # noqa: BLE001
            await client.close()
            logger.error(f"Internal error: {e}")
            # Don't leak exception internals to the client (logged above).
            raise HTTPException(status_code=500, detail="Internal Server Error") from e

    # Exhausted all attempts.
    if len(all_ids) == 1 and last_status:
        raise HTTPException(status_code=last_status, detail=last_msg or "Upstream error")
    detail = "All accounts failed."
    if last_msg:
        detail += f" Last error: {last_msg}"
    raise HTTPException(status_code=503, detail=detail)