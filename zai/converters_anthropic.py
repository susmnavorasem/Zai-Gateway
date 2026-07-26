# -*- coding: utf-8 -*-

"""
Anthropic <-> Z.AI converters.

The gateway exposes an Anthropic-compatible /v1/messages endpoint. Upstream we
send requests to Z.AI's OpenAI-compatible chat completions API (coding or, for
vision, general). This module:

- Converts an Anthropic MessagesRequest into a Z.AI OpenAI-style payload.
- Converts a Z.AI OpenAI chat completion response back into an Anthropic
  Messages response.

Vision: Anthropic image blocks are converted to OpenAI `image_url` blocks
(base64 data URLs), which Z.AI accepts natively.
"""

import json
import time
import uuid
from typing import Any, Dict, List, Optional

from loguru import logger

from zai.converters_core import (
    anthropic_image_to_openai,
    anthropic_tool_to_openai,
    coerce_arguments_to_str,
    extract_text_content,
)


# ==================================================================================================
# Request: Anthropic -> Z.AI (OpenAI shape)
# ==================================================================================================

def _system_to_text(system: Any) -> str:
    """Flatten an Anthropic `system` field (str or block list) to text."""
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts: List[str] = []
        for blk in system:
            if isinstance(blk, dict) and blk.get("type") == "text":
                parts.append(blk.get("text", ""))
            elif isinstance(blk, str):
                parts.append(blk)
        return "\n".join(parts)
    return str(system)


def _convert_user_content(content: Any) -> Any:
    """
    Convert Anthropic user content to OpenAI content.

    - str -> str
    - list of blocks: text -> text block, image -> image_url block,
      tool_result -> emitted separately by the caller (handled in
      _convert_messages); here we only handle text/image.
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)

    out: List[Dict[str, Any]] = []
    for item in content:
        if hasattr(item, "model_dump"):
            item = item.model_dump(exclude_none=True)
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "text":
            out.append({"type": "text", "text": item.get("text", "")})
        elif itype == "image":
            block = anthropic_image_to_openai(item)
            if block:
                out.append(block)
    # Collapse to a plain string when only a single text block exists.
    if len(out) == 1 and out[0].get("type") == "text":
        return out[0]["text"]
    return out if out else ""


def _convert_messages(messages: List[Any]) -> List[Dict[str, Any]]:
    """
    Convert Anthropic messages to OpenAI messages.

    Handles:
    - user/assistant text and images
    - assistant tool_use blocks  -> assistant.tool_calls
    - user tool_result blocks    -> separate role="tool" messages
    """
    out: List[Dict[str, Any]] = []

    for msg in messages:
        if hasattr(msg, "model_dump"):
            data = msg.model_dump(exclude_none=True)
        elif isinstance(msg, dict):
            data = dict(msg)
        else:
            continue

        role = data.get("role", "user")
        content = data.get("content")

        # Simple string content.
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue

        if not isinstance(content, list):
            out.append({"role": role, "content": str(content) if content else ""})
            continue

        # Block list: separate text/image, tool_use, tool_result.
        text_image_blocks: List[Any] = []
        tool_calls: List[Dict[str, Any]] = []
        tool_results: List[Dict[str, Any]] = []

        for item in content:
            if hasattr(item, "model_dump"):
                item = item.model_dump(exclude_none=True)
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype in ("text", "image"):
                text_image_blocks.append(item)
            elif itype == "tool_use":
                tool_calls.append({
                    "id": item.get("id", f"call_{uuid.uuid4().hex[:24]}"),
                    "type": "function",
                    "function": {
                        "name": item.get("name", ""),
                        "arguments": coerce_arguments_to_str(item.get("input", {})),
                    },
                })
            elif itype == "tool_result":
                tool_results.append({
                    "role": "tool",
                    "tool_call_id": item.get("tool_use_id", ""),
                    "content": extract_text_content(item.get("content", "")) or "(empty result)",
                })

        # Emit the main message (text/image) and/or tool_calls.
        converted_content = _convert_user_content(text_image_blocks) if text_image_blocks else None

        if role == "assistant" and tool_calls:
            out.append({
                "role": "assistant",
                "content": converted_content,
                "tool_calls": tool_calls,
            })
        elif converted_content is not None and converted_content != "":
            out.append({"role": role, "content": converted_content})

        # Tool results become standalone tool messages (after the user turn).
        for tr in tool_results:
            out.append(tr)

    return out


def _map_thinking(thinking: Any) -> Optional[Dict[str, str]]:
    """Map Anthropic thinking config to Z.AI's thinking object."""
    if thinking is None:
        return None
    ttype = getattr(thinking, "type", None) if not isinstance(thinking, dict) else thinking.get("type")
    if ttype == "enabled":
        return {"type": "enabled"}
    if ttype == "disabled":
        return {"type": "disabled"}
    return None


def build_zai_payload_from_anthropic(
    request_data: Any,
    model_override: str,
) -> Dict[str, Any]:
    """
    Build a Z.AI OpenAI-style payload from an Anthropic MessagesRequest.

    Args:
        request_data: MessagesRequest (pydantic) or equivalent.
        model_override: Final model id chosen by the router.

    Returns:
        Dict payload for {base}/chat/completions.
    """
    messages: List[Dict[str, Any]] = []

    system_text = _system_to_text(getattr(request_data, "system", None))
    if system_text:
        messages.append({"role": "system", "content": system_text})

    messages.extend(_convert_messages(request_data.messages))

    payload: Dict[str, Any] = {
        "model": model_override,
        "messages": messages,
        "stream": bool(getattr(request_data, "stream", False)),
        "max_tokens": getattr(request_data, "max_tokens", 4096),
    }

    temperature = getattr(request_data, "temperature", None)
    if temperature is not None:
        payload["temperature"] = temperature

    top_p = getattr(request_data, "top_p", None)
    if top_p is not None:
        payload["top_p"] = top_p

    stop_sequences = getattr(request_data, "stop_sequences", None)
    if stop_sequences:
        payload["stop"] = stop_sequences

    tools = getattr(request_data, "tools", None)
    if tools:
        converted = [t for t in (anthropic_tool_to_openai(x) for x in tools) if t]
        if converted:
            payload["tools"] = converted
            tool_choice = getattr(request_data, "tool_choice", None)
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice

    thinking = _map_thinking(getattr(request_data, "thinking", None))
    if thinking is not None:
        payload["thinking"] = thinking

    logger.debug(
        f"Built Z.AI payload from Anthropic: model={model_override}, "
        f"messages={len(messages)}, stream={payload['stream']}"
    )
    return payload


# ==================================================================================================
# Request: OpenAI -> Anthropic Messages (for the zcode-plan generation path)
# ==================================================================================================

def _openai_content_to_anthropic_blocks(content: Any) -> Any:
    """
    Convert OpenAI message content to Anthropic content.

    - str -> str
    - list of blocks: text -> text block, image_url -> image block.
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content) if content is not None else ""

    blocks: List[Dict[str, Any]] = []
    for item in content:
        if hasattr(item, "model_dump"):
            item = item.model_dump(exclude_none=True)
        if isinstance(item, str):
            blocks.append({"type": "text", "text": item})
            continue
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "text":
            blocks.append({"type": "text", "text": item.get("text", "")})
        elif itype == "image_url":
            iu = item.get("image_url")
            url = iu.get("url", "") if isinstance(iu, dict) else (iu or "")
            if isinstance(url, str) and url.startswith("data:"):
                # data:<media_type>;base64,<data> -> Anthropic base64 source.
                try:
                    header, b64 = url.split(",", 1)
                    media_type = header.split(":", 1)[1].split(";", 1)[0]
                except (ValueError, IndexError):
                    media_type, b64 = "image/jpeg", ""
                if b64:
                    blocks.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": b64,
                        },
                    })
            elif isinstance(url, str) and url:
                blocks.append({
                    "type": "image",
                    "source": {"type": "url", "url": url},
                })
    # Collapse a single text block back to a plain string.
    if len(blocks) == 1 and blocks[0].get("type") == "text":
        return blocks[0]["text"]
    return blocks


def openai_messages_to_anthropic(messages: List[Any]) -> tuple[Any, List[Dict[str, Any]]]:
    """
    Convert OpenAI-format messages to (system, anthropic_messages).

    - role="system" messages are concatenated into the Anthropic `system` field.
    - assistant.tool_calls -> tool_use blocks.
    - role="tool" messages -> user message carrying a tool_result block.
    - consecutive same-role merging is left to the upstream; we emit 1:1 where
      possible, folding tool results into a user turn.

    Returns:
        (system_text_or_none, list_of_anthropic_message_dicts)
    """
    system_parts: List[str] = []
    out: List[Dict[str, Any]] = []

    for msg in messages:
        if hasattr(msg, "model_dump"):
            data = msg.model_dump(exclude_none=True)
        elif isinstance(msg, dict):
            data = dict(msg)
        else:
            continue

        role = data.get("role", "user")
        content = data.get("content")

        if role == "system":
            text = extract_text_content(content)
            if text:
                system_parts.append(text)
            continue

        if role == "tool":
            # OpenAI tool result -> Anthropic user message with tool_result block.
            out.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": data.get("tool_call_id", ""),
                    "content": extract_text_content(content) or "(empty result)",
                }],
            })
            continue

        if role == "assistant" and data.get("tool_calls"):
            blocks: List[Dict[str, Any]] = []
            text = extract_text_content(content)
            if text:
                blocks.append({"type": "text", "text": text})
            for tc in data["tool_calls"]:
                if hasattr(tc, "model_dump"):
                    tc = tc.model_dump(exclude_none=True)
                if not isinstance(tc, dict):
                    continue
                func = tc.get("function", {}) if isinstance(tc, dict) else {}
                args_str = func.get("arguments", "{}")
                try:
                    args = json.loads(args_str) if isinstance(args_str, str) else (args_str or {})
                except (ValueError, TypeError):
                    args = {}
                blocks.append({
                    "type": "tool_use",
                    "id": tc.get("id", f"toolu_{uuid.uuid4().hex[:24]}"),
                    "name": func.get("name", ""),
                    "input": args,
                })
            out.append({"role": "assistant", "content": blocks})
            continue

        converted = _openai_content_to_anthropic_blocks(content)
        if converted == "" or converted == []:
            continue
        out.append({"role": role, "content": converted})

    system = "\n".join(system_parts) if system_parts else None
    return system, out


def build_anthropic_body_from_openai(
    request_data: Any,
    model_override: str,
) -> Dict[str, Any]:
    """
    Build an Anthropic Messages body from an OpenAI ChatCompletionRequest.

    Used by the zcode-plan generation path, whose ONLY working handler is the
    Anthropic Messages endpoint. Maps OpenAI generation params to their
    Anthropic equivalents (max_tokens, temperature, top_p, stop_sequences,
    tools, reasoning_effort -> thinking).
    """
    system, messages = openai_messages_to_anthropic(request_data.messages)

    max_tokens = getattr(request_data, "max_tokens", None)
    if max_tokens is None:
        max_tokens = getattr(request_data, "max_completion_tokens", None)
    if max_tokens is None:
        max_tokens = 4096

    body: Dict[str, Any] = {
        "model": model_override,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": bool(getattr(request_data, "stream", False)),
    }
    if system:
        body["system"] = system

    temperature = getattr(request_data, "temperature", None)
    if temperature is not None:
        body["temperature"] = temperature
    top_p = getattr(request_data, "top_p", None)
    if top_p is not None:
        body["top_p"] = top_p

    stop = getattr(request_data, "stop", None)
    if stop is not None:
        body["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)

    tools = getattr(request_data, "tools", None)
    if tools:
        converted: List[Dict[str, Any]] = []
        for t in tools:
            td = t.model_dump(exclude_none=True) if hasattr(t, "model_dump") else t
            if not isinstance(td, dict):
                continue
            func = td.get("function") if isinstance(td.get("function"), dict) else None
            name = (func or {}).get("name") or td.get("name")
            if not name:
                continue
            converted.append({
                "name": name,
                "description": (func or {}).get("description") or td.get("description") or "",
                "input_schema": (
                    (func or {}).get("parameters")
                    or td.get("input_schema")
                    or {"type": "object", "properties": {}}
                ),
            })
        if converted:
            body["tools"] = converted
            tool_choice = getattr(request_data, "tool_choice", None)
            if tool_choice is not None:
                body["tool_choice"] = (
                    tool_choice if isinstance(tool_choice, dict)
                    else {"type": "auto"}
                )

    effort = getattr(request_data, "reasoning_effort", None)
    if effort is not None:
        body["thinking"] = (
            {"type": "disabled"} if effort in ("none", "minimal")
            else {"type": "enabled"}
        )

    logger.debug(
        f"Built Anthropic body from OpenAI for zcode-plan: model={model_override}, "
        f"messages={len(messages)}, stream={body['stream']}"
    )
    return body


# ==================================================================================================
# Response: Z.AI (OpenAI) -> Anthropic Messages
# ==================================================================================================

_FINISH_REASON_MAP = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "content_filter": "end_turn",
}


def openai_response_to_anthropic(
    openai_response: Dict[str, Any],
    model: str,
) -> Dict[str, Any]:
    """
    Convert a non-streaming Z.AI OpenAI chat completion into an Anthropic
    Messages response.

    Args:
        openai_response: Parsed OpenAI-format response dict from Z.AI.
        model: Client-facing model id to echo back.

    Returns:
        Anthropic Messages response dict.
    """
    choices = openai_response.get("choices", [])
    choice = choices[0] if choices else {}
    message = choice.get("message", {}) if isinstance(choice, dict) else {}

    content_blocks: List[Dict[str, Any]] = []

    text = message.get("content")
    if isinstance(text, list):
        text = extract_text_content(text)
    if text:
        content_blocks.append({"type": "text", "text": text})

    # Tool calls -> tool_use blocks.
    for tc in message.get("tool_calls", []) or []:
        func = tc.get("function", {}) if isinstance(tc, dict) else {}
        args_str = func.get("arguments", "{}")
        try:
            args_obj = json.loads(args_str) if isinstance(args_str, str) else (args_str or {})
        except (ValueError, TypeError):
            args_obj = {}
        content_blocks.append({
            "type": "tool_use",
            "id": tc.get("id", f"toolu_{uuid.uuid4().hex[:24]}"),
            "name": func.get("name", ""),
            "input": args_obj,
        })

    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    finish = choice.get("finish_reason") if isinstance(choice, dict) else None
    stop_reason = _FINISH_REASON_MAP.get(finish, "end_turn")

    usage = openai_response.get("usage", {}) or {}

    return {
        "id": openai_response.get("id", f"msg_{uuid.uuid4().hex[:24]}"),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


# ==================================================================================================
# Response: Anthropic Messages -> OpenAI (for the zcode-plan generation path)
# ==================================================================================================
#
# The zcode-plan backend speaks ONLY the Anthropic protocol, but OpenCode talks
# to the gateway's OpenAI-compatible /v1/chat/completions surface. So when
# generation is routed via zcode-plan, an Anthropic response must be converted
# back to the OpenAI shape the client expects.

_ANTHROPIC_STOP_MAP = {
    "end_turn": "stop",
    "max_tokens": "length",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
}


def anthropic_message_to_openai(
    anthropic_msg: Dict[str, Any],
    model: str,
) -> Dict[str, Any]:
    """
    Convert a non-streaming Anthropic Messages response into an OpenAI
    chat.completion response.

    Args:
        anthropic_msg: Parsed Anthropic Messages response dict.
        model: Client-facing model id to echo back.

    Returns:
        OpenAI chat.completion response dict.
    """
    blocks = anthropic_msg.get("content", []) or []
    text_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []
    for blk in blocks:
        if not isinstance(blk, dict):
            continue
        btype = blk.get("type")
        if btype == "text":
            text_parts.append(blk.get("text", ""))
        elif btype == "tool_use":
            try:
                args_str = json.dumps(blk.get("input", {}), ensure_ascii=False)
            except (TypeError, ValueError):
                args_str = "{}"
            tool_calls.append({
                "id": blk.get("id", f"call_{uuid.uuid4().hex[:24]}"),
                "type": "function",
                "function": {
                    "name": blk.get("name", ""),
                    "arguments": args_str,
                },
            })

    message: Dict[str, Any] = {"role": "assistant"}
    message["content"] = "".join(text_parts) if text_parts else None
    if tool_calls:
        message["tool_calls"] = tool_calls

    stop_reason = anthropic_msg.get("stop_reason")
    finish_reason = _ANTHROPIC_STOP_MAP.get(stop_reason, "stop")

    usage = anthropic_msg.get("usage", {}) or {}
    prompt_tokens = usage.get("input_tokens", 0)
    completion_tokens = usage.get("output_tokens", 0)

    msg_id = anthropic_msg.get("id", f"chatcmpl-{uuid.uuid4().hex[:24]}")
    return {
        "id": msg_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def anthropic_sse_line_to_openai(
    event: str,
    data: Dict[str, Any],
    *,
    msg_id: str,
    model: str,
    tool_index_map: Optional[Dict[int, int]] = None,
) -> List[Dict[str, Any]]:
    """
    Translate a single Anthropic SSE event into zero or more OpenAI
    chat.completion.chunk dicts.

    Anthropic stream events:
      message_start, content_block_start, content_block_delta (text_delta /
      input_json_delta), content_block_stop, message_delta (carries
      stop_reason), message_stop.

    OpenAI stream chunks carry incremental ``delta`` objects. This maps:
      - text_delta              -> {"content": "..."}
      - input_json_delta        -> tool_calls[n].function.arguments fragment
      - content_block_start(tool_use) -> tool_calls[n] name/id opener
      - message_delta.stop_reason -> a final chunk with finish_reason

    Anthropic numbers content blocks across ALL types (text, image, tool_use);
    OpenAI numbers only ``tool_calls`` (0-based contiguous). When a turn emits
    text followed by a tool_use, the two schemes diverge: Anthropic's tool_use
    block index would be e.g. 1 while OpenAI clients expect 0. Pass a
    per-stream ``tool_index_map`` (owned by the caller, threading the same dict
    to every event in that stream) so each tool_use block gets a stable,
    0-based OpenAI index. If omitted, the block index is used as-is (correct
    only when the stream contains no preceding non-tool blocks).
    """
    base = {
        "id": msg_id,
        "object": "chat.completion.chunk",
        "model": model,
    }
    out: List[Dict[str, Any]] = []

    if event == "content_block_start":
        block = data.get("content_block", {}) or {}
        if block.get("type") == "tool_use":
            block_index = data.get("index", 0)
            if tool_index_map is not None:
                # Allocate the next 0-based OpenAI tool index for this block.
                tool_index = tool_index_map.setdefault(
                    block_index, len(tool_index_map)
                )
            else:
                tool_index = block_index
            out.append({
                **base,
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "index": tool_index,
                            "id": block.get("id", ""),
                            "type": "function",
                            "function": {"name": block.get("name", ""), "arguments": ""},
                        }]
                    },
                    "finish_reason": None,
                }],
            })
    elif event == "content_block_delta":
        delta = data.get("delta", {}) or {}
        dtype = delta.get("type")
        if dtype == "text_delta":
            out.append({
                **base,
                "choices": [{
                    "index": 0,
                    "delta": {"content": delta.get("text", "")},
                    "finish_reason": None,
                }],
            })
        elif dtype == "input_json_delta":
            block_index = data.get("index", 0)
            if tool_index_map is not None:
                tool_index = tool_index_map.get(block_index, block_index)
            else:
                tool_index = block_index
            out.append({
                **base,
                "choices": [{
                    "index": 0,
                    "delta": {
                        "tool_calls": [{
                            "index": tool_index,
                            "function": {"arguments": delta.get("partial_json", "")},
                        }]
                    },
                    "finish_reason": None,
                }],
            })
    elif event == "message_delta":
        delta = data.get("delta", {}) or {}
        stop_reason = delta.get("stop_reason")
        if stop_reason:
            out.append({
                **base,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": _ANTHROPIC_STOP_MAP.get(stop_reason, "stop"),
                }],
            })
    elif event == "error":
        # Upstream signals a mid-stream / start-of-stream failure with an
        # Anthropic ``error`` event delivered on a 200 SSE stream, e.g. an
        # overload / rate limit: {"type":"error","error":{"type":
        # "overloaded_error","code":"1305","message":"..."}}. Without a handler
        # this event is silently discarded and the stream translator then emits
        # a synthetic clean ``finish_reason:"stop"`` with no content -- the
        # client sees a normal-looking but empty/truncated turn (the "writes a
        # couple lines then drops" symptom). Surface the error to the client as
        # a visible content chunk followed by a terminal finish chunk so the
        # failure is actionable instead of masked as a clean completion.
        err = data.get("error") if isinstance(data.get("error"), dict) else {}
        message = (
            (err.get("message") if err else None)
            or data.get("message")
            or "upstream error"
        )
        out.append({
            **base,
            "choices": [{
                "index": 0,
                "delta": {"content": f"[upstream error] {message}"},
                "finish_reason": None,
            }],
        })
        out.append({
            **base,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "stop",
            }],
        })

    return out
