# -*- coding: utf-8 -*-

"""
Pydantic models for the Anthropic-compatible API surface (/v1/messages).

Schemas are permissive (extra="allow") so unknown fields pass through.
"""

from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field
from typing_extensions import Annotated


class AnthropicMessage(BaseModel):
    """
    Anthropic message.

    content may be a string or a list of content blocks
    (text, image, tool_use, tool_result).
    """
    role: str
    content: Union[str, List[Any], Any]

    model_config = {"extra": "allow"}


class AnthropicTool(BaseModel):
    """Anthropic tool definition."""
    name: str
    description: Optional[str] = None
    input_schema: Optional[Dict[str, Any]] = None

    model_config = {"extra": "allow"}


class AnthropicThinkingConfig(BaseModel):
    """Anthropic extended-thinking configuration."""
    type: Optional[str] = None
    budget_tokens: Optional[int] = None

    model_config = {"extra": "allow"}


class MessagesRequest(BaseModel):
    """Anthropic /v1/messages request."""
    model: str
    messages: Annotated[List[AnthropicMessage], Field(min_length=1)]
    max_tokens: int = 4096
    stream: bool = False

    system: Optional[Union[str, List[Any]]] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    stop_sequences: Optional[List[str]] = None

    tools: Optional[List[AnthropicTool]] = None
    tool_choice: Optional[Union[str, Dict]] = None
    thinking: Optional[AnthropicThinkingConfig] = None

    metadata: Optional[Dict[str, Any]] = None

    model_config = {"extra": "allow"}
