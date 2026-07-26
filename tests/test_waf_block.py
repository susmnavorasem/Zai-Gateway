# -*- coding: utf-8 -*-

"""
Unit tests for Aliyun WAF block-page detection (is_waf_block).

Root cause being guarded against: the zcode-plan generation upstream sits
behind Aliyun WAF. When the gateway IP is transiently flagged (e.g. after a
request burst), the WAF answers the generation POST with an HTML interstitial
-- observed as HTTP 405 with a ``<!doctype html ...>`` body containing
"errors.aliyun.com" / "potential threats to the server" / a traceid. The route
handler used to forward that raw Chinese HTML page straight to the OpenCode
client (ugly, leaks a WAF page). ``is_waf_block`` lets the handler detect the
block and substitute a short, clean JSON error instead.

These tests pin:
  (1) The observed 405 + Aliyun HTML block page is detected.
  (2) A normal JSON API error (even a bare 405) is NOT misread as a WAF block.
  (3) Success statuses are never treated as a WAF block.
  (4) Empty / None bodies are safe (no false positive).
"""

import os

os.environ.setdefault("PROXY_API_KEY", "test-proxy-key-for-ci-only")

from zai.account_errors import is_waf_block  # noqa: E402


# The exact shape observed in zai_stream_err.log (truncated mid-page).
WAF_HTML_405 = (
    '<!doctype html><html lang="zh-cn"><meta charset="utf-8">'
    '<meta http-equiv="X-UA-Compatible" content="IE=edge,chrome=1">'
    "<title>405</title><body>your request has been blocked as it may cause "
    "potential threats to the server's security. "
    "errors.aliyun.com traceid: abc123def</body></html>"
)


def test_observed_aliyun_405_block_detected():
    assert is_waf_block(405, WAF_HTML_405) is True


def test_block_detected_on_other_error_statuses():
    # WAF may surface on 403 too; body signature is what matters.
    assert is_waf_block(403, WAF_HTML_405) is True


def test_bare_json_405_is_not_waf_block():
    # A normal JSON API error on 405 must not be misread as a WAF page.
    body = '{"error": {"code": 405, "message": "Method Not Allowed"}}'
    assert is_waf_block(405, body) is False


def test_normal_json_error_not_block():
    body = '{"code": 1305, "msg": "model traffic too high"}'
    assert is_waf_block(502, body) is False


def test_success_status_never_block():
    assert is_waf_block(200, WAF_HTML_405) is False


def test_empty_and_none_body_safe():
    assert is_waf_block(405, "") is False
    assert is_waf_block(405, None) is False


def test_potential_threat_marker_without_doctype():
    # Some WAF variants omit a doctype but keep the threat wording.
    body = "your request may cause potential threats to the server's security"
    assert is_waf_block(405, body) is True
