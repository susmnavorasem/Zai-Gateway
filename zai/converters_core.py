# -*- coding: utf-8 -*-

"""
Core conversion helpers shared by the OpenAI and Anthropic adapters.

Z.AI's chat API is natively OpenAI-compatible, including vision via the
standard `image_url` content block (base64 data URLs or http(s) URLs). This
means:

- For OpenAI text + vision: NO content conversion is needed; messages pass
  through after light sanitization/normalization.
- For Anthropic: messages and tools are converted to the OpenAI shape that
  Z.AI's coding endpoint understands.

This module provides the building blocks; the api-specific adapters
(converters_openai / converters_anthropic) orchestrate them.
"""

import json
from typing import Any, Dict, List, Optional

from loguru import logger


# ==================================================================================================
# Text extraction
# ==================================================================================================

def extract_text_content(content: Any) -> str:
    """
    Extract plain text from string or list-of-blocks content.

    Skips image and tool blocks. Returns an empty string for None.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                itype = item.get("type")
                if itype in ("image", "image_url", "tool_use", "tool_result"):
                    continue
                if itype == "text":
                    parts.append(item.get("text") or "")
                elif "text" in item:
                    # item["text"] may be None (malformed block from some SDK
                    # serializations); coerce to "" so the join below can't
                    # raise TypeError on a NoneType item.
                    parts.append(item.get("text") or "")
            elif hasattr(item, "text"):
                parts.append(getattr(item, "text", "") or "")
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content)


# ==================================================================================================
# Image handling (Z.AI native OpenAI image_url format)
# ==================================================================================================

def normalize_image_url_block(block: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Normalize an OpenAI-style image_url block for Z.AI.

    Z.AI accepts the standard OpenAI shape:
        {"type": "image_url", "image_url": {"url": "data:...|https://..."}}

    No transformation of the base64/URL payload is required; this just ensures
    the block is well-formed and the url is a string. Returns None if invalid.
    """
    image_url = block.get("image_url")
    if isinstance(image_url, str):
        url = image_url
        image_url = {"url": url}
    elif isinstance(image_url, dict):
        url = image_url.get("url", "")
    elif hasattr(image_url, "url"):
        url = getattr(image_url, "url", "")
        image_url = {"url": url}
    else:
        return None

    if not url:
        logger.warning("Skipping image_url block with empty url")
        return None

    out: Dict[str, Any] = {"type": "image_url", "image_url": {"url": url}}
    # Preserve optional detail hint if present.
    if isinstance(block.get("image_url"), dict):
        detail = block["image_url"].get("detail")
        if detail:
            out["image_url"]["detail"] = detail
    return out


def anthropic_image_to_openai(block: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Convert an Anthropic image block to an OpenAI image_url block.

    Anthropic:
        {"type": "image", "source": {"type": "base64",
         "media_type": "image/png", "data": "<b64>"}}
        {"type": "image", "source": {"type": "url", "url": "https://..."}}

    OpenAI / Z.AI:
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<b64>"}}
        {"type": "image_url", "image_url": {"url": "https://..."}}
    """
    source = block.get("source")
    if source is None:
        return None
    if not isinstance(source, dict):
        # Pydantic-like object.
        stype = getattr(source, "type", None)
        if stype == "base64":
            media_type = getattr(source, "media_type", "image/jpeg")
            data = getattr(source, "data", "")
            if not data:
                return None
            return {
                "type": "image_url",
                "image_url": {"url": f"data:{media_type};base64,{data}"},
            }
        if stype == "url":
            url = getattr(source, "url", "")
            if not url:
                return None
            return {"type": "image_url", "image_url": {"url": url}}
        return None

    stype = source.get("type")
    if stype == "base64":
        media_type = source.get("media_type", "image/jpeg")
        data = source.get("data", "")
        if not data:
            return None
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{media_type};base64,{data}"},
        }
    if stype == "url":
        url = source.get("url", "")
        if not url:
            return None
        return {"type": "image_url", "image_url": {"url": url}}
    return None


# ==================================================================================================
# JSON schema sanitization for tool parameters
# ==================================================================================================

def sanitize_json_schema(schema: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Lightly sanitize a JSON Schema for tool parameters.

    Drops empty `required: []` arrays which some upstreams reject, while
    preserving everything else (Z.AI is permissive with standard JSON Schema).
    """
    if not schema:
        return {}

    result: Dict[str, Any] = {}
    for key, value in schema.items():
        if key == "required" and isinstance(value, list) and len(value) == 0:
            continue
        if key == "properties" and isinstance(value, dict):
            result[key] = {
                pk: (sanitize_json_schema(pv) if isinstance(pv, dict) else pv)
                for pk, pv in value.items()
            }
        elif isinstance(value, dict):
            result[key] = sanitize_json_schema(value)
        elif isinstance(value, list):
            result[key] = [
                sanitize_json_schema(it) if isinstance(it, dict) else it
                for it in value
            ]
        else:
            result[key] = value
    return result


# ==================================================================================================
# Tool conversion
# ==================================================================================================

def openai_tool_to_dict(tool: Any) -> Optional[Dict[str, Any]]:
    """
    Normalize an OpenAI tool (standard or flat shape) to the standard
    {"type": "function", "function": {...}} dict Z.AI expects.

    Returns None if the tool has no usable name.
    """
    # Pydantic model -> dict.
    if hasattr(tool, "model_dump"):
        tool = tool.model_dump(exclude_none=True)
    if not isinstance(tool, dict):
        return None

    func = tool.get("function")
    if isinstance(func, dict) and func.get("name"):
        return {
            "type": "function",
            "function": {
                "name": func["name"],
                "description": func.get("description") or "",
                "parameters": sanitize_json_schema(func.get("parameters")),
            },
        }

    # Flat (Cursor-style) shape.
    name = tool.get("name")
    if name:
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": tool.get("description") or "",
                "parameters": sanitize_json_schema(
                    tool.get("input_schema") or tool.get("parameters")
                ),
            },
        }
    return None


def anthropic_tool_to_openai(tool: Any) -> Optional[Dict[str, Any]]:
    """Convert an Anthropic tool definition to the OpenAI tool dict."""
    if hasattr(tool, "model_dump"):
        tool = tool.model_dump(exclude_none=True)
    if not isinstance(tool, dict):
        return None
    name = tool.get("name")
    if not name:
        return None
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": tool.get("description") or "",
            "parameters": sanitize_json_schema(tool.get("input_schema")),
        },
    }


# ==================================================================================================
# Misc
# ==================================================================================================

def coerce_arguments_to_str(arguments: Any) -> str:
    """
    Ensure tool-call arguments are a JSON string (OpenAI wire format).

    Accepts dicts (serialized) or strings (passed through). Returns "{}" for
    empty/None.
    """
    if arguments is None:
        return "{}"
    if isinstance(arguments, str):
        return arguments or "{}"
    try:
        return json.dumps(arguments, ensure_ascii=False)
    except (TypeError, ValueError):
        return "{}"
