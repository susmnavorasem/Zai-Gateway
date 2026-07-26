# -*- coding: utf-8 -*-

"""
ZCode-Plan generation request builder.

Reverse-engineered from the ZCode desktop bundle (`zcode.cjs`) and verified
live against the real imported Coding-Plan account (2026-06).

WHY THIS MODULE EXISTS
----------------------
The imported account `api_key` is a *zcode-plan* JWT (`zcodejwttoken`). That
token is ONLY accepted on the zcode.z.ai `zcode-plan` backend:

    POST https://zcode.z.ai/api/v1/zcode-plan/anthropic/v1/messages
        Authorization: Bearer {zcode_jwt}
        anthropic-version: 2023-06-01
        + ZCode desktop identity headers (User-Agent: ZCode/{ver}, ...)

The same token is rejected with HTTP 401 "token expired or incorrect" on the
api.z.ai coding/anthropic hosts the gateway used originally. The zcode-plan
backend exposes ONLY the Anthropic Messages path; the OpenAI-style
`.../zcode-plan/chat/completions` path returns 404.

UPSTREAM CAPTCHA GATE (NOT solved in pure Python)
-------------------------------------------------
The zcode-plan generation endpoint is protected by an Aliyun captcha. Each
request must carry a freshly minted, single-use `x-aliyun-captcha-verify-param`
header (plus `x-aliyun-captcha-verify-region`). Without it the upstream
returns HTTP 403 {"code":3007,"msg":"captcha verify failed"}. The verify_param
can only be produced by executing the Aliyun Captcha JS SDK in a browser/jsdom
(see scripts/zcode_captcha_solve.js). Minting it is therefore NOT a pure-Python
operation; this module accepts the solved param via `CaptchaToken` rather than
solving it itself.

This module is intentionally side-effect free and import-safe: it builds the
URL, headers and (mutated) body. It performs no network I/O.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from config import (
    ZCODE_PLAN_ANTHROPIC_BASE_URL,
    ZCODE_APP_VERSION,
    ZCODE_IDENTITY_SOURCE_TITLE,
    ZCODE_IDENTITY_REFERER,
)

ANTHROPIC_VERSION = "2023-06-01"

# Exact ZCode identity system blocks the desktop client prepends to `system`
# (verbatim from bundle functions `L2e` "CLI Prefix" + `MUr` "Agent Identity";
# the em dash is U+2014). The start-plan gateway inspects these blocks.
ZCODE_SYSTEM_BLOCKS: List[Dict[str, Any]] = [
    {
        "type": "text",
        "text": "You are ZCode, an interactive coding agent",
        "cache_control": {"type": "ephemeral"},
    },
    {
        "type": "text",
        "text": (
            "\nYou are an interactive ZCode agent that helps users with "
            "software engineering tasks.\n\nIMPORTANT: Assist with authorized "
            "security testing, defensive security, CTF challenges, and "
            "educational contexts. Refuse requests for destructive techniques, "
            "DoS attacks, mass targeting, supply chain compromise, or detection "
            "evasion for malicious purposes. Dual-use security tools (C2 "
            "frameworks, credential testing, exploit development) require clear "
            "authorization context: pentesting engagements, CTF competitions, "
            "security research, or defensive use cases.\n\n# Harness\n- Text you "
            "output outside of tool use is displayed to the user as "
            "Github-flavored markdown in a terminal.\n- Tools run behind a "
            "user-selected permission mode; a denied call means the user "
            "declined it \u2014 adjust, don't retry verbatim.\n- "
            "`<system-reminder>` tags in messages and tool results are injected "
            "by the harness, not the user. Hooks may intercept tool calls; "
            "treat hook output as user feedback.\n- Prefer the dedicated "
            "file/search tools over shell commands when one fits. Independent "
            "tool calls can run in parallel in one response.\n- Reference code "
            "as `file_path:line_number` \u2014 it's clickable."
        ),
        "cache_control": {"type": "ephemeral"},
    },
]


@dataclass(frozen=True)
class CaptchaToken:
    """A solved Aliyun captcha token (single-use, ~45s TTL)."""
    verify_param: str
    region: str


# Wire model-id mapping for the zcode-plan backend.
# OpenCode sends lowercase ids (glm-5.2 / glm-5-turbo); the ZCode desktop
# client sends the capability/display id on the wire (GLM-5.2 / GLM-5-Turbo,
# capability "model:GLM-5.2") per the desktop logs + billing entitlements.
# Lowercase is a likely cause of HTTP 400 {"code":3001,"msg":"parameter error"}.
# Unknown ids pass through unchanged.
ZCODE_PLAN_MODEL_MAP: Dict[str, str] = {
    "glm-5.2": "GLM-5.2",
    "glm-5-turbo": "GLM-5-Turbo",
}


def map_model_id(model: str) -> str:
    """Map an OpenCode-facing model id to the zcode-plan wire id."""
    if not model:
        return model
    return ZCODE_PLAN_MODEL_MAP.get(model.strip().lower(), model)


def normalize_message_content(body: Dict[str, Any]) -> Dict[str, Any]:
    """
    Coerce every message's ``content`` to the Anthropic typed-block array form
    the official client always sends (Vercel AI SDK converter never emits a bare
    string ``content``; it always builds ``[{type:"text",...}]``). A bare-string
    ``content`` is a likely trigger of HTTP 400 ``{"code":3001}`` body
    validation. Mutates and returns ``body``.
    """
    messages = body.get("messages")
    if not isinstance(messages, list):
        return body
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            msg["content"] = (
                [{"type": "text", "text": content}] if content else []
            )
    return body


def build_generation_url(base_url: Optional[str] = None) -> str:
    """Return the zcode-plan Anthropic Messages generation URL."""
    base = (base_url or ZCODE_PLAN_ANTHROPIC_BASE_URL).rstrip("/")
    return f"{base}/v1/messages"


# Suffix the Vercel AI SDK appends to the ZCode identity User-Agent (captured
# live from a working desktop request, 2026-06-23). Omitting it is a fingerprint
# delta vs. the real client; keeping it makes the request byte-for-byte closer.
_AI_SDK_UA_SUFFIX = "ai-sdk/provider-utils/4.0.27 runtime/node.js/24"


def build_identity_headers(app_version: Optional[str] = None) -> Dict[str, str]:
    """
    Build the ZCode desktop identity headers (bundle function `Wto`).

    These make the proxy indistinguishable from the official client at the
    fingerprinting layer.
    """
    ver = app_version or ZCODE_APP_VERSION
    return {
        "User-Agent": f"ZCode/{ver} {_AI_SDK_UA_SUFFIX}",
        "X-ZCode-App-Version": ver,
        "X-Title": f"Z Code@{ZCODE_IDENTITY_SOURCE_TITLE}",
        "X-ZCode-Agent": "glm",
        "HTTP-Referer": ZCODE_IDENTITY_REFERER,
    }


def build_headers(
    zcode_jwt: str,
    captcha: Optional[CaptchaToken] = None,
    *,
    app_version: Optional[str] = None,
    include_trace: bool = True,
) -> Dict[str, str]:
    """
    Build the full upstream header set for a zcode-plan generation request.

    Args:
        zcode_jwt: The account's zcode-plan JWT (used as Bearer auth).
        captcha: Solved captcha token. REQUIRED in practice — omitting it
                 yields HTTP 403 code 3007 upstream. Optional here so the
                 builder stays testable without a live solver.
        app_version: Override the ZCode app version (defaults to config).
        include_trace: Emit per-request trace ids (x-request-id, etc.) as the
                       desktop client does.
    """
    headers: Dict[str, str] = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {zcode_jwt}",
        "anthropic-version": ANTHROPIC_VERSION,
    }
    # x-api-key mirrors the desktop client: the same zcode-plan JWT is sent BOTH
    # as the Authorization Bearer token AND as the Anthropic-style x-api-key.
    # Confirmed by a live capture of a working 200 request (2026-06-23): the
    # desktop sends both, and the captured x-api-key decodes to the same HS256
    # JWT (claims user_id + iat, no exp). Omitting x-api-key is the likely root
    # cause of the historical 3012/405 rejections.
    headers["x-api-key"] = zcode_jwt
    headers.update(build_identity_headers(app_version))
    if include_trace:
        # Desktop uses bare UUIDs for all four trace ids (captured live); the
        # previous `query_<uuid>` / hex forms were a fingerprint delta.
        headers["x-request-id"] = str(uuid.uuid4())
        headers["x-zcode-trace-id"] = str(uuid.uuid4())
        headers["x-query-id"] = str(uuid.uuid4())
        headers["x-session-id"] = str(uuid.uuid4())
    if captcha is not None:
        headers["x-aliyun-captcha-verify-param"] = captcha.verify_param
        headers["x-aliyun-captcha-verify-region"] = captcha.region
    return headers


def inject_system_blocks(body: Dict[str, Any]) -> Dict[str, Any]:
    """
    Prepend the ZCode identity system blocks to an Anthropic-format body's
    `system` field, preserving any client-supplied system content after them
    (mirrors bundle `buildStartPlanSystem`). Returns the same dict (mutated).
    """
    official = [dict(b) for b in ZCODE_SYSTEM_BLOCKS]
    existing = body.get("system")
    user_blocks: List[Dict[str, Any]] = []
    if existing is None:
        user_blocks = []
    elif isinstance(existing, str):
        text = existing.strip()
        if text:
            user_blocks = [{"type": "text", "text": text}]
    elif isinstance(existing, list):
        for item in existing:
            if isinstance(item, str):
                if item.strip():
                    user_blocks.append({"type": "text", "text": item})
            elif isinstance(item, dict) and item.get("type") == "text":
                txt = item.get("text")
                if isinstance(txt, str) and txt.strip():
                    block = {"type": "text", "text": txt}
                    cc = item.get("cache_control")
                    if isinstance(cc, dict):
                        block["cache_control"] = cc
                    user_blocks.append(block)
    body["system"] = official + user_blocks
    return body