# -*- coding: utf-8 -*-

"""
Unit tests for zai.converters_core.extract_text_content.

Focus: the None-text regression (Round 11 MEDIUM). A content block shaped like
``{"type": "text", "text": null}`` (or any dict whose ``text`` value is null)
previously appended None into the joined parts, raising ``TypeError`` during
``"".join(parts)``. The fix coerces null/missing text to "".
"""

import os

os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

from zai.converters_core import extract_text_content


def test_extract_text_content_plain_string():
    assert extract_text_content("hello") == "hello"


def test_extract_text_content_none():
    assert extract_text_content(None) == ""


def test_extract_text_content_list_of_text_blocks():
    blocks = [
        {"type": "text", "text": "a"},
        {"type": "text", "text": "b"},
    ]
    assert extract_text_content(blocks) == "ab"


def test_extract_text_content_skips_non_text_blocks():
    # image / image_url / tool_use / tool_result blocks are skipped entirely.
    blocks = [
        {"type": "text", "text": "keep"},
        {"type": "image", "source": {"data": "..."}},
        {"type": "image_url", "image_url": {"url": "data:..."}},
        {"type": "tool_use", "id": "x", "name": "fn", "input": {}},
        {"type": "tool_result", "tool_use_id": "x", "content": "r"},
    ]
    assert extract_text_content(blocks) == "keep"


def test_extract_text_content_dict_with_null_text_type_text():
    """Regression (Round 11): ``{"type":"text","text":null}`` must not crash."""
    assert extract_text_content([{"type": "text", "text": None}]) == ""


def test_extract_text_content_dict_with_null_text_generic_key():
    """A dict that carries a ``text`` key whose value is null (no explicit
    type, or a non-text type) must also coerce to "" instead of raising."""
    assert extract_text_content([{"text": None}]) == ""
    assert extract_text_content([{"type": "other", "text": None}]) == ""


def test_extract_text_content_missing_text_key():
    """A text-typed block with no ``text`` key yields ""."""
    assert extract_text_content([{"type": "text"}]) == ""


def test_extract_text_content_mixed_null_and_real_text():
    blocks = [
        {"type": "text", "text": None},
        {"type": "text", "text": "real"},
        {"text": None},
    ]
    assert extract_text_content(blocks) == "real"


def test_extract_text_content_object_with_text_attr():
    class _Obj:
        text = "from-attr"

    assert extract_text_content([_Obj()]) == "from-attr"


def test_extract_text_content_object_with_none_text_attr():
    class _Obj:
        text = None

    assert extract_text_content([_Obj()]) == ""


def test_extract_text_content_bare_strings_in_list():
    assert extract_text_content(["x", "y"]) == "xy"


def test_extract_text_content_non_list_non_str():
    assert extract_text_content(123) == "123"
