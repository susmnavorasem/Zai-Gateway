# -*- coding: utf-8 -*-

"""
Round 12 regression: tool-call argument JSON (de)serialization in
zai.converters_anthropic.

Round 10 NIT-2 flagged three inline ``import json as _json`` statements inside
``openai_messages_to_anthropic``, ``openai_response_to_anthropic`` and
``anthropic_message_to_openai``. Round 12 hoisted the import to module level
(``import json``). These tests pin that the argument (de)serialization the
inline imports backed is unchanged after the hoist, covering:

  1. OpenAI assistant tool_calls -> Anthropic tool_use ``input`` (parsed dict).
  2. Z.AI OpenAI tool_calls -> Anthropic tool_use ``input`` (parsed dict).
  3. Anthropic tool_use ``input`` -> OpenAI ``arguments`` (JSON string).

Each exercises the happy path, a non-JSON arguments string (graceful ``{}``),
and an already-parsed dict value (passthrough).
"""

import os

os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

from zai.converters_anthropic import (
    anthropic_message_to_openai,
    openai_messages_to_anthropic,
    openai_response_to_anthropic,
)


# --------------------------------------------------------------------------- #
# 1. openai_messages_to_anthropic: assistant tool_calls -> tool_use.input
# --------------------------------------------------------------------------- #

def test_openai_assistant_tool_calls_parse_json_arguments():
    """A JSON-string ``arguments`` is parsed into a tool_use ``input`` dict."""
    messages = [{
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "search", "arguments": '{"q": "glm", "n": 3}'},
        }],
    }]
    _system, out = openai_messages_to_anthropic(messages)
    block = out[0]["content"][0]
    assert block["type"] == "tool_use"
    assert block["input"] == {"q": "glm", "n": 3}


def test_openai_assistant_tool_calls_invalid_json_falls_back_to_empty():
    """A malformed ``arguments`` string coerces to ``{}``, never raises."""
    messages = [{
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "search", "arguments": "not-json{"},
        }],
    }]
    _system, out = openai_messages_to_anthropic(messages)
    block = out[0]["content"][0]
    assert block["input"] == {}


def test_openai_assistant_tool_calls_dict_arguments_passthrough():
    """A pre-parsed dict ``arguments`` is used as-is (no double-encode)."""
    messages = [{
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "search", "arguments": {"q": "x"}},
        }],
    }]
    _system, out = openai_messages_to_anthropic(messages)
    block = out[0]["content"][0]
    assert block["input"] == {"q": "x"}


# --------------------------------------------------------------------------- #
# 2. openai_response_to_anthropic: Z.AI tool_calls -> tool_use.input
# --------------------------------------------------------------------------- #

def test_openai_response_to_anthropic_parses_json_arguments():
    """Z.AI-style tool_calls arguments string is parsed into input dict."""
    resp = {
        "id": "r1",
        "choices": [{
            "message": {
                "content": None,
                "tool_calls": [{
                    "id": "call_2",
                    "function": {"name": "run", "arguments": '{"cmd": "ls"}'},
                }],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
    }
    out = openai_response_to_anthropic(resp, model="glm-5.2")
    tool_block = next(b for b in out["content"] if b["type"] == "tool_use")
    assert tool_block["input"] == {"cmd": "ls"}


def test_openai_response_to_anthropic_invalid_json_falls_back_to_empty():
    """A malformed arguments string on the response path coerces to ``{}``."""
    resp = {
        "id": "r1",
        "choices": [{
            "message": {
                "content": None,
                "tool_calls": [{
                    "id": "call_2",
                    "function": {"name": "run", "arguments": "<<<bad"},
                }],
            },
            "finish_reason": "tool_calls",
        }],
    }
    out = openai_response_to_anthropic(resp, model="glm-5.2")
    tool_block = next(b for b in out["content"] if b["type"] == "tool_use")
    assert tool_block["input"] == {}


# --------------------------------------------------------------------------- #
# 3. anthropic_message_to_openai: tool_use.input -> arguments JSON string
# --------------------------------------------------------------------------- #

def test_anthropic_message_to_openai_serializes_input_to_arguments():
    """A tool_use ``input`` dict is serialized to a JSON ``arguments`` string."""
    msg = {
        "id": "m1",
        "content": [{
            "type": "tool_use",
            "id": "toolu_1",
            "name": "search",
            "input": {"q": "glm", "n": 1},
        }],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 3, "output_tokens": 2},
    }
    out = anthropic_message_to_openai(msg, model="glm-5.2")
    tc = out["choices"][0]["message"]["tool_calls"][0]
    assert tc["function"]["name"] == "search"
    # arguments is a JSON string round-tripping the input dict.
    import json
    assert json.loads(tc["function"]["arguments"]) == {"q": "glm", "n": 1}


def test_anthropic_message_to_openai_non_serializable_input_falls_back():
    """A non-JSON-serializable input (e.g. a set) coerces to ``{}``."""
    msg = {
        "id": "m1",
        "content": [{
            "type": "tool_use",
            "id": "toolu_1",
            "name": "search",
            "input": {"bad": {1, 2, 3}},  # set is not JSON-serializable
        }],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 3, "output_tokens": 2},
    }
    out = anthropic_message_to_openai(msg, model="glm-5.2")
    tc = out["choices"][0]["message"]["tool_calls"][0]
    assert tc["function"]["arguments"] == "{}"
