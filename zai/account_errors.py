# -*- coding: utf-8 -*-

"""
Error classification for ZAI Gateway account failover.

Classifies upstream Z.AI / network errors into two categories:
- FATAL: problem with the request itself -> return to client immediately.
- RECOVERABLE: problem with the account (auth, quota, rate limit, server/network)
               -> try the next account.
"""

from enum import Enum
from typing import Any, Optional, Tuple


class ErrorType(Enum):
    """Failover decision category."""
    FATAL = "fatal"
    RECOVERABLE = "recoverable"


# Reasons that indicate the account is genuinely OUT OF QUOTA (balance/tokens
# exhausted). Hitting one of these marks the account quota-exhausted so the
# manager prefers other accounts. NOTE: rate-limit codes are deliberately NOT
# here (see RATE_LIMIT_REASON_MARKERS) -- a transient rate limit must not flag
# an account as permanently exhausted.
QUOTA_REASON_MARKERS = (
    "quota",
    "insufficient",
    "balance",
    "exceeded",
    "limit reached",
    "exhausted",
    "1113",   # Z.AI: insufficient balance / quota
    "1308",   # Z.AI: quota/credits exhausted
)

# Reasons that indicate a transient RATE LIMIT (concurrency / requests-per-min).
# These are recoverable (try another account / back off) but must NOT set the
# quota_exhausted flag -- the circuit-breaker cooldown handles them instead.
RATE_LIMIT_REASON_MARKERS = (
    "rate limit",
    "rate-limit",
    "too many requests",
    "concurrency",
    "1305",   # Z.AI: rate/concurrency limit
)


def classify_error(status_code: int, reason: Optional[str]) -> ErrorType:
    """
    Classify an upstream error for the failover loop.

    RECOVERABLE (try next account):
    - 401 / 403: token invalid/expired or forbidden for this key.
    - 402: payment/quota.
    - 429: rate limit / quota exhausted.
    - 5xx: upstream server error (another account/region may succeed).
    - 400 whose reason indicates a quota/balance issue.

    FATAL (return to client):
    - 400 (malformed request) without a quota marker.
    - 404 / 422: not found / validation error in the request.
    - Any other 4xx not listed above.

    Args:
        status_code: HTTP status code from Z.AI.
        reason: Optional error reason/message text from the response.

    Returns:
        ErrorType.RECOVERABLE or ErrorType.FATAL.
    """
    reason_l = (reason or "").lower()

    # Auth problems are account-specific.
    if status_code in (401, 403):
        return ErrorType.RECOVERABLE

    # Payment / quota.
    if status_code == 402:
        return ErrorType.RECOVERABLE

    # Rate limit / quota exhausted.
    if status_code == 429:
        return ErrorType.RECOVERABLE

    # Server errors -> another account or a retry may help.
    if 500 <= status_code < 600:
        return ErrorType.RECOVERABLE

    # 400: depends on reason. Quota-related 400s are recoverable.
    if status_code == 400:
        if any(marker in reason_l for marker in QUOTA_REASON_MARKERS):
            return ErrorType.RECOVERABLE
        return ErrorType.FATAL

    # Validation / not found -> request problem.
    if status_code in (404, 422):
        return ErrorType.FATAL

    # Any other 4xx: if it mentions quota, treat as recoverable, else fatal.
    if 400 <= status_code < 500:
        if any(marker in reason_l for marker in QUOTA_REASON_MARKERS):
            return ErrorType.RECOVERABLE
        return ErrorType.FATAL

    # Default: do not waste retries on unknown errors.
    return ErrorType.FATAL


# Markers identifying an Aliyun WAF interstitial block page. The upstream
# (zcode.z.ai sits behind Aliyun WAF) answers a flagged request with an HTML
# block page -- typically HTTP 405 -- carrying these tokens. We must NEVER
# forward that HTML to the client; we detect it and substitute a clean error.
_WAF_BLOCK_MARKERS = (
    "errors.aliyun.com",
    "aliyun",
    "potential threat",          # "...may cause potential threats to the server"
    "request has been blocked",
    "<!doctype",                 # any HTML interstitial reaching this path
    "<html",
)


def is_waf_block(status_code: int, body: Optional[str]) -> bool:
    """
    Return True if an upstream error response is an Aliyun WAF block page.

    The zcode-plan upstream sits behind Aliyun WAF. When the gateway's IP is
    transiently flagged (e.g. after a request burst), the WAF answers the
    generation POST with an HTML interstitial -- observed as HTTP 405 with a
    ``<!doctype html ...>`` body containing "errors.aliyun.com" / "potential
    threats to the server" / a traceid. This is NOT a JSON API error and its
    raw HTML must never be forwarded to the client.

    Detection is intentionally body-driven (not status-only): a bare 405 with a
    JSON body is a normal API error, while the WAF signature is the HTML block
    page. We additionally require an error-ish status so a legitimate HTML
    payload on a 200 (not expected on this JSON API, but safe) is never
    misread.

    Args:
        status_code: HTTP status from the upstream.
        body: The raw (decoded) response body text.

    Returns:
        True when the response is an Aliyun WAF block page.
    """
    if status_code < 400:
        return False
    body_l = (body or "").lower()
    if not body_l:
        return False
    return any(marker in body_l for marker in _WAF_BLOCK_MARKERS)


def is_rate_limit_error(status_code: int, reason: Optional[str]) -> bool:
    """
    Return True for transient rate-limit / concurrency errors.

    These are recoverable but must NOT mark the account quota-exhausted; the
    circuit-breaker cooldown handles them. A bare HTTP 429 with no quota marker
    is treated as a rate limit (the canonical meaning of 429).
    """
    reason_l = (reason or "").lower()
    if any(marker in reason_l for marker in RATE_LIMIT_REASON_MARKERS):
        return True
    # Bare 429 with no explicit quota wording -> rate limit, not exhaustion.
    if status_code == 429 and not any(
        marker in reason_l for marker in QUOTA_REASON_MARKERS
    ):
        return True
    return False


def is_quota_error(status_code: int, reason: Optional[str]) -> bool:
    """
    Return True only for genuine quota/balance EXHAUSTION (sets quota_exhausted).

    True quota signals: HTTP 402 (payment required), explicit quota/balance
    exhaustion codes/messages (see QUOTA_REASON_MARKERS), and an HTTP 429 whose
    reason explicitly mentions quota/balance. A bare 429 (or 1305 rate limit) is
    NOT a quota error -- use is_rate_limit_error for those (cooldown only).
    """
    reason_l = (reason or "").lower()
    # Transient rate limits are never quota exhaustion.
    if is_rate_limit_error(status_code, reason):
        return False
    if status_code == 402:
        return True
    if status_code == 429:
        # Only when the body explicitly says quota/balance.
        return any(marker in reason_l for marker in QUOTA_REASON_MARKERS)
    if any(marker in reason_l for marker in QUOTA_REASON_MARKERS):
        return True
    return False


# --------------------------------------------------------------------------------------------------
# Business-error envelope delivered on HTTP 200 (zcode-plan upstream quirk)
# --------------------------------------------------------------------------------------------------
#
# The zcode-plan Anthropic backend signals some failures with HTTP 200 and a
# JSON body of the form {"code": <int>, "msg": "<reason>"} (e.g. 1005 "exceed
# quota limit"), instead of a real Anthropic Messages object. Because the route
# handlers branch on status_code == 200 as "success", such a body reaches the
# Anthropic->OpenAI converter, which finds no content/usage/id and emits a
# synthetic {content: null, usage: 0, id: chatcmpl-<uuid>} response -- the exact
# symptom observed. This detects that envelope so a 200 business error is routed
# into the same classify/failover path as a real error, instead of being mistaken
# for a successful (but empty) message.

# Zcode-plan business codes observed/known:
#   1005 = quota/balance exhausted ("exceed quota limit")
#   1305 = rate/concurrency limit
#   1308 = quota/credits exhausted
#   3001 = parameter error (request problem, FATAL)
#   3007 = captcha verify failed (handled separately in zcode_generation)
ZCODE_PLAN_BUSINESS_ERROR_CODES = frozenset({
    "1005", "1305", "1308", "3001", "3007", "3012", "1309", "1113",
})


def detect_200_business_error(
    parsed: Any,
) -> Optional[Tuple[str, int, str]]:
    """
    Detect a zcode-plan business-error envelope carried on an HTTP 200.

    The upstream returns HTTP 200 with a body like
    ``{"code": 1005, "msg": "exceed quota limit"}`` for account-level failures
    instead of a non-200 status. A genuine Anthropic Messages object has
    ``type == "message"`` and a ``content`` array; an error envelope has a
    numeric/string ``code`` (and usually ``msg``) and no ``content``.

    Args:
        parsed: The JSON-decoded upstream body.

    Returns:
        ``(message, code, reason)`` where ``message`` is human-readable,
        ``code`` is the upstream business code (as int), and ``reason`` is the
        classification string (the business code, so ``classify_error`` /
        ``is_quota_error`` can match it against QUOTA_REASON_MARKERS). Returns
        ``None`` if the body is a real Anthropic Messages object (not an error).
    """
    if not isinstance(parsed, dict):
        return None
    # A genuine Anthropic Messages response is typed "message" with content.
    # Content may be [] (empty turn) but type/role are always present.
    if parsed.get("type") == "message":
        return None
    code = parsed.get("code")
    err = parsed.get("error")
    # Shape 1: {"code": <n>, "msg": "..."} (zcode-plan).
    if code is not None and ("msg" in parsed or "message" in parsed):
        code_str = str(code)
        # Only treat well-known business-error codes (and any code with a msg)
        # as an error envelope; never misread a legitimate response.
        msg = parsed.get("msg") or parsed.get("message") or ""
        return (f"{msg} (code {code_str})".strip(), _to_int_code(code), code_str)
    # Shape 2: {"error": {"code": <n>, "message": "..."}} (api.z.ai style).
    if isinstance(err, dict) and (err.get("code") is not None or err.get("message")):
        ecode = err.get("code")
        code_str = str(ecode) if ecode is not None else ""
        emsg = err.get("message") or ""
        return (
            f"{emsg} (code {code_str})".strip(" "),
            _to_int_code(ecode),
            code_str,
        )
    return None


def _to_int_code(code: Any) -> int:
    """Best-effort coerce a business code to int (0 if unparseable)."""
    try:
        return int(code)
    except (TypeError, ValueError):
        return 0


def classify_business_error(reason: str, code: int) -> ErrorType:
    """
    Classify a 200-delivered zcode-plan business error for failover.

    Quota / rate-limit business codes (1005, 1305, 1308, 1113) are RECOVERABLE
    (another account / backoff may succeed); a parameter error (3001) or any
    other request-shape code is FATAL.
    """
    if code in (1005, 1305, 1308, 1113):
        return ErrorType.RECOVERABLE
    reason_l = (reason or "").lower()
    if any(m in reason_l for m in QUOTA_REASON_MARKERS):
        return ErrorType.RECOVERABLE
    if any(m in reason_l for m in RATE_LIMIT_REASON_MARKERS):
        return ErrorType.RECOVERABLE
    return ErrorType.FATAL


def is_business_quota_error(reason: str, code: int) -> bool:
    """True if a 200 business error represents genuine quota exhaustion."""
    if code in (1005, 1308, 1113):
        return True
    reason_l = (reason or "").lower()
    return any(m in reason_l for m in QUOTA_REASON_MARKERS)


def is_transient_overload(code: int, reason: str) -> bool:
    """
    True if a business error is a TRANSIENT upstream OVERLOAD, not an
    account-level failure.

    A transient overload (Z.AI code 1305 "rate/concurrency limit", surfaced
    upstream as "model traffic too high") means the GLOBAL service is briefly
    busy -- NOT that this account is broken, rate-limited per-key, or exhausted.
    Such errors must NOT open the circuit-breaker bench (escalating cooldown)
    nor set quota exhaustion; the account stays immediately reselectable so the
    next request succeeds on the sticky account once the overload clears.

    Codes covered (from RATE_LIMIT_REASON_MARKERS / the zcode-plan code table):
      - 1305 "rate/concurrency limit" -- the only business code the comments
        label as a transient rate/concurrency/overload signal.
    Reason-text markers also matched (mirrors is_business_quota_error style):
      "rate limit", "rate-limit", "too many requests", "concurrency" (the
      RATE_LIMIT_REASON_MARKERS wording).

    Deliberately NOT covered (kept exactly as-is): the genuine quota-exhaustion
    codes 1005 / 1308 / 1113, and other zcode-plan codes (e.g. 1309, 3001, 3007,
    3012) whose comments do NOT label them as rate/concurrency/overload.
    """
    # Genuine quota exhaustion is never a transient overload.
    if code in (1005, 1308, 1113):
        return False
    # The one business code labelled rate/concurrency limit.
    if code == 1305:
        return True
    reason_l = (reason or "").lower()
    # Explicit quota/balance wording wins -> not a transient overload.
    if any(m in reason_l for m in QUOTA_REASON_MARKERS):
        return False
    return any(m in reason_l for m in RATE_LIMIT_REASON_MARKERS)
