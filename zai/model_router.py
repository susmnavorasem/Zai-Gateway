# -*- coding: utf-8 -*-

"""
Model router for ZAI Gateway.

Decides which upstream Z.AI endpoint and model to use for a request:

- Text-only requests  -> text model on the Coding API (/coding/paas/v4).
- Requests with images -> vision model on the General API (/paas/v4).

Vision models are NOT available on the Coding endpoint, so any request that
contains image content must be routed to the General API. An explicit vision
model id likewise forces the General API.

The client may override the model explicitly; routing then honours that model
but still selects the correct endpoint based on whether the model is a vision
model and/or whether images are present.
"""

from dataclasses import dataclass
from typing import Any, List

from loguru import logger

from config import (
    ZAI_CODING_BASE_URL,
    ZAI_GENERAL_BASE_URL,
    ZAI_ANTHROPIC_BASE_URL,
    DEFAULT_TEXT_MODEL,
    DEFAULT_VISION_MODEL,
    MODEL_ALIASES,
    is_vision_model,
)


@dataclass
class RouteDecision:
    """
    Result of routing a request.

    Attributes:
        model: Final upstream model id to send to Z.AI.
        base_url: Base URL of the chosen upstream API (no trailing /).
        is_vision: Whether this route targets a vision model on the General API.
        api: Human-readable API name ("coding" | "general" | "anthropic").
        reason: Short explanation for logging/diagnostics.
    """
    model: str
    base_url: str
    is_vision: bool
    api: str
    reason: str


def _content_has_image(content: Any) -> bool:
    """
    Detect whether a single message's content contains image blocks.

    Supports OpenAI (image_url) and Anthropic (image) content block types,
    for both dict and pydantic-like objects.
    """
    if not isinstance(content, list):
        return False

    for item in content:
        if isinstance(item, dict):
            item_type = item.get("type")
        elif hasattr(item, "type"):
            item_type = getattr(item, "type")
        else:
            continue
        if item_type in ("image_url", "image"):
            return True
    return False


def messages_have_images(messages: List[Any]) -> bool:
    """
    Return True if any message in the list contains image content.

    Args:
        messages: List of message objects/dicts with a `content` attribute/key.
    """
    for msg in messages:
        if isinstance(msg, dict):
            content = msg.get("content")
        else:
            content = getattr(msg, "content", None)
        if _content_has_image(content):
            return True
    return False


def resolve_model_alias(model: str) -> str:
    """Resolve a client-facing model name through MODEL_ALIASES."""
    if not model:
        return model
    return MODEL_ALIASES.get(model, model)


def route(
    requested_model: str,
    messages: List[Any],
    *,
    anthropic: bool = False,
) -> RouteDecision:
    """
    Route a request to the correct Z.AI endpoint and model.

    Routing rules (in order):
    1. Resolve any model alias.
    2. If the resolved model is a vision model OR the messages contain images,
       route to the General API with a vision model.
       - If a vision model was explicitly requested, keep it.
       - Otherwise (images present but a text model requested), upgrade to the
         configured DEFAULT_VISION_MODEL.
    3. Otherwise route to the Coding API with the requested (or default) text
       model. For Anthropic-protocol requests, use the Anthropic coding base.

    Args:
        requested_model: Model id from the client request.
        messages: Request messages (used to detect images).
        anthropic: If True, text routing uses the Anthropic coding endpoint.

    Returns:
        RouteDecision describing model, base_url, and target API.
    """
    model = resolve_model_alias(requested_model) or DEFAULT_TEXT_MODEL
    has_images = messages_have_images(messages)
    explicit_vision = is_vision_model(model)

    if has_images or explicit_vision:
        # Vision path -> General API.
        if explicit_vision:
            vision_model = model
            reason = "explicit vision model" + (" + images" if has_images else "")
        else:
            vision_model = DEFAULT_VISION_MODEL
            reason = "images detected, upgraded text model to vision"
        decision = RouteDecision(
            model=vision_model,
            base_url=ZAI_GENERAL_BASE_URL.rstrip("/"),
            is_vision=True,
            api="general",
            reason=reason,
        )
        logger.debug(
            f"Routing model='{requested_model}' -> '{decision.model}' "
            f"[general/vision] ({decision.reason})"
        )
        return decision

    # Text path -> Coding API (OpenAI or Anthropic protocol base).
    base = ZAI_ANTHROPIC_BASE_URL if anthropic else ZAI_CODING_BASE_URL
    decision = RouteDecision(
        model=model,
        base_url=base.rstrip("/"),
        is_vision=False,
        api="anthropic" if anthropic else "coding",
        reason="text-only request",
    )
    logger.debug(
        f"Routing model='{requested_model}' -> '{decision.model}' "
        f"[{decision.api}] ({decision.reason})"
    )
    return decision
