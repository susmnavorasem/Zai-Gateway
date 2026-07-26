# -*- coding: utf-8 -*-

"""
Pydantic models for the OpenAI-compatible API surface.

Defines request/response schemas for /v1/chat/completions and /v1/models.
Schemas are intentionally permissive (extra="allow") so unknown fields from
diverse clients pass through without validation failures.
"""

import time
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field
from typing_extensions import Annotated


# ==================================================================================================
# /v1/models
# ==================================================================================================

class OpenAIModel(BaseModel):
    """A single model entry for the /v1/models response."""
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "z.ai"
    description: Optional[str] = None
    # Context window (input + output tokens) so clients (e.g. OpenCode) can size
    # requests / max_tokens. Exposed under several common field names for
    # broad client compatibility.
    context_length: Optional[int] = None
    context_window: Optional[int] = None
    max_tokens: Optional[int] = None


class ModelList(BaseModel):
    """Container for the /v1/models response."""
    object: str = "list"
    data: List[OpenAIModel]


# ==================================================================================================
# /v1/chat/completions request
# ==================================================================================================

class ChatMessage(BaseModel):
    """
    Chat message in OpenAI format.

    Content may be a string or a list of content blocks (text + image_url).
    """
    role: str
    content: Optional[Union[str, List[Any], Any]] = None
    name: Optional[str] = None
    tool_calls: Optional[List[Any]] = None
    tool_call_id: Optional[str] = None

    model_config = {"extra": "allow"}


class ToolFunction(BaseModel):
    """Function definition inside a tool."""
    name: str
    description: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None


class Tool(BaseModel):
    """
    Tool definition in OpenAI format.

    Supports both standard ({"type": "function", "function": {...}}) and
    flat ({"name", "description", "input_schema"}) shapes.
    """
    type: str = "function"
    function: Optional[ToolFunction] = None

    # Flat (Cursor-style) fields.
    name: Optional[str] = None
    description: Optional[str] = None
    input_schema: Optional[Dict[str, Any]] = None

    model_config = {"extra": "allow"}


class ChatCompletionRequest(BaseModel):
    """OpenAI Chat Completions request."""
    model: str
    messages: Annotated[List[ChatMessage], Field(min_length=1)]
    stream: bool = False

    # Generation parameters (passed through to Z.AI where supported).
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    n: Optional[int] = 1
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    stop: Optional[Union[str, List[str]]] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None

    # Reasoning / thinking toggle (Z.AI supports a "thinking" object upstream).
    # Accept ANY string, not a narrow Literal: OpenAI-compatible clients (the
    # OpenCode editor / Vercel AI SDK) declare reasoningEffort as a free-form
    # `string().optional()` and forward it verbatim as `reasoning_effort`, so a
    # value outside a fixed enum (e.g. "default") must NOT 422 the request. The
    # downstream mapper (_map_reasoning_effort / build_anthropic_body_from_openai)
    # already treats none/minimal as disabled and any other value as enabled.
    reasoning_effort: Optional[str] = None

    # Tools (function calling).
    tools: Optional[List[Tool]] = None
    tool_choice: Optional[Union[str, Dict]] = None

    # Compatibility fields (accepted, mostly forwarded).
    stream_options: Optional[Dict[str, Any]] = None
    logit_bias: Optional[Dict[str, float]] = None
    logprobs: Optional[bool] = None
    top_logprobs: Optional[int] = None
    user: Optional[str] = None
    seed: Optional[int] = None
    parallel_tool_calls: Optional[bool] = None

    model_config = {"extra": "allow"}
