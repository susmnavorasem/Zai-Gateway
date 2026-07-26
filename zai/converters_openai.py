# -*- coding: utf-8 -*-

"""
OpenAI -> Z.AI request converter.

Z.AI's chat completion API is natively OpenAI-compatible, including vision via
the standard `image_url` content block. Therefore this converter is largely a
normalization/passthrough layer:

- Messages (text + image_url) pass through unchanged after light normalization.
- Tools are normalized to the standard {"type": "function", "function": {...}}.
- The target `model` is overridden by the router's decision.
- Generation parameters are forwarded where present.
- `reasoning_effort` is mapped to Z.AI's `thinking` object.
"""

from typing import Any, Dict, List, Optional

from loguru import logger

from zai.converters_core import (
    normalize_image_url_block,
    openai_tool_to_dict,
)


def _normalize_content(content: Any) -> Any:
    """
    Normalize message content for Z.AI.

    Strings pass through. Lists of blocks are normalized: text blocks kept
    as-is, image_url blocks validated. Unknown blocks are preserved.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return content

    normalized: List[Any] = []
    for item in content:
        # Pydantic-like -> dict.
        if hasattr(item, "model_dump"):
            item = item.model_dump(exclude_none=True)
        if not isinstance(item, dict):
            if isinstance(item, str):
                normalized.append({"type": "text", "text": item})
            continue

        itype = item.get("type")
        if itype == "image_url":
            block = normalize_image_url_block(item)
            if block:
                normalized.append(block)
        else:
            normalized.append(item)
    return normalized


def _normalize_message(msg: Any) -> Dict[str, Any]:
    """Convert a single ChatMessage (pydantic or dict) to a Z.AI message dict."""
    if hasattr(msg, "model_dump"):
        data = msg.model_dump(exclude_none=True)
    elif isinstance(msg, dict):
        data = dict(msg)
    else:
        data = {"role": "user", "content": str(msg)}

    out: Dict[str, Any] = {"role": data.get("role", "user")}

    # Content (may be None for pure tool-call assistant messages).
    if "content" in data and data["content"] is not None:
        out["content"] = _normalize_content(data["content"])

    # Tool calls (assistant) - pass through OpenAI shape.
    if data.get("tool_calls"):
        out["tool_calls"] = data["tool_calls"]
        # OpenAI allows null content alongside tool_calls.
        if "content" not in out:
            out["content"] = None

    # Tool result linkage.
    if data.get("tool_call_id"):
        out["tool_call_id"] = data["tool_call_id"]
    if data.get("name"):
        out["name"] = data["name"]

    return out


def _map_reasoning_effort(effort: Optional[str]) -> Optional[Dict[str, str]]:
    """
    Map OpenAI reasoning_effort to Z.AI's `thinking` object.

    - "none"/"minimal" -> disabled
    - anything else     -> enabled
    Returns None if effort is not provided (leave upstream default).
    """
    if effort is None:
        return None
    if effort in ("none", "minimal"):
        return {"type": "disabled"}
    return {"type": "enabled"}


def build_zai_payload(
    request_data: Any,
    model_override: str,
) -> Dict[str, Any]:
    """
    Build a Z.AI chat-completions payload from an OpenAI request.

    Args:
        request_data: ChatCompletionRequest (pydantic) or equivalent object.
        model_override: Final model id chosen by the router.

    Returns:
        Dict payload ready to POST to {base}/chat/completions.
    """
    messages = [_normalize_message(m) for m in request_data.messages]

    payload: Dict[str, Any] = {
        "model": model_override,
        "messages": messages,
        "stream": bool(getattr(request_data, "stream", False)),
    }

    # Generation parameters (forward only when set).
    temperature = getattr(request_data, "temperature", None)
    if temperature is not None:
        payload["temperature"] = temperature

    top_p = getattr(request_data, "top_p", None)
    if top_p is not None:
        payload["top_p"] = top_p

    # max_tokens / max_completion_tokens.
    max_tokens = getattr(request_data, "max_tokens", None)
    if max_tokens is None:
        max_tokens = getattr(request_data, "max_completion_tokens", None)
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    stop = getattr(request_data, "stop", None)
    if stop is not None:
        payload["stop"] = stop

    # Tools.
    tools = getattr(request_data, "tools", None)
    if tools:
        converted: List[Dict[str, Any]] = []
        for tool in tools:
            t = openai_tool_to_dict(tool)
            if t:
                converted.append(t)
        if converted:
            payload["tools"] = converted
            tool_choice = getattr(request_data, "tool_choice", None)
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice

    # Reasoning / thinking.
    thinking = _map_reasoning_effort(getattr(request_data, "reasoning_effort", None))
    if thinking is not None:
        payload["thinking"] = thinking

    logger.debug(
        f"Built Z.AI payload: model={model_override}, "
        f"messages={len(messages)}, stream={payload['stream']}, "
        f"tools={len(payload.get('tools', []))}"
    )
    return payload
