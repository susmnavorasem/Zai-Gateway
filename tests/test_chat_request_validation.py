# -*- coding: utf-8 -*-

"""
Regression tests for the ChatCompletionRequest schema accepting REAL
OpenAI/OpenCode-shaped payloads.

Root cause of a prior HTTP 422 ("Unprocessable Content") on
POST /v1/chat/completions: ``reasoning_effort`` was pinned to a narrow
``Literal[...]``. The OpenCode editor / Vercel AI SDK declares reasoningEffort as
a free-form ``string().optional()`` and forwards it verbatim as
``reasoning_effort``, so any value outside the fixed enum (e.g. "default") failed
Pydantic validation BEFORE the request reached Z.AI.

These tests pin that:
  * a free-form ``reasoning_effort`` string validates (no enum restriction),
  * a full OpenCode-shaped body (tools + tool_choice + array content + an
    assistant ``tool_calls`` message + a ``tool`` role message + stream_options
    + generation params) validates,
  * unknown/future OpenAI fields are accepted (extra="allow").
"""

import os

os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

from models.openai import ChatCompletionRequest


def test_reasoning_effort_accepts_arbitrary_string():
    # "default" is NOT in the old Literal enum; it must still validate now.
    req = ChatCompletionRequest(
        model="glm-4.6",
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort="default",
    )
    assert req.reasoning_effort == "default"


def test_reasoning_effort_known_values_still_validate():
    for val in ("none", "minimal", "low", "medium", "high", "xhigh"):
        req = ChatCompletionRequest(
            model="glm-4.6",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort=val,
        )
        assert req.reasoning_effort == val


def test_full_opencode_shaped_payload_validates():
    """The exact shape OpenCode sends: tools, tool_choice, system message, a user
    message with content as an ARRAY of typed parts, an assistant message with
    tool_calls, and a tool-role message, plus generation + stream params."""
    body = {
        "model": "glm-4.6",
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.7,
        "top_p": 0.95,
        "max_tokens": 1024,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "reasoning_effort": "default",
        "tool_choice": "auto",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": [{"type": "text", "text": "read a.txt"}],
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": "{\"path\": \"a.txt\"}",
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "read_file",
                "content": "file contents",
            },
        ],
    }
    req = ChatCompletionRequest(**body)
    assert req.stream is True
    assert req.tool_choice == "auto"
    assert req.tools and req.tools[0].function.name == "read_file"
    # array content preserved on the user message
    assert isinstance(req.messages[1].content, list)
    # assistant tool_calls + tool-role message round-trip
    assert req.messages[2].tool_calls[0]["id"] == "call_1"
    assert req.messages[3].role == "tool"
    assert req.messages[3].tool_call_id == "call_1"


def test_unknown_future_fields_are_accepted():
    # extra="allow": an unknown/future OpenAI field must not 422.
    req = ChatCompletionRequest(
        model="glm-4.6",
        messages=[{"role": "user", "content": "hi"}],
        some_future_openai_field={"nested": 1},
    )
    assert req.model == "glm-4.6"
