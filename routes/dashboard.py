# -*- coding: utf-8 -*-

"""
Dashboard routes for ZAI Gateway.

Serves a single-page HTMX + Chart.js dashboard at /dashboard backed by the
in-process AccountManager. Read views (page, grid, partial, SSE stream) render
server-side from the manager snapshot and therefore do NOT require the admin
Bearer key on the request itself (browsers cannot attach Authorization headers
to top-level navigations or EventSource). Mutating actions are performed by the
client against the existing /admin/* endpoints (and POST /admin/accounts here),
which DO enforce the Bearer key.

SECURITY NOTE: the rendered page embeds PROXY_API_KEY in a JS bootstrap object
so client-side fetch() can authenticate admin writes. Bind the gateway to a
trusted interface (e.g. 127.0.0.1) or place it behind an authenticating proxy.

Endpoints:
- GET  /dashboard                          full page
- GET  /dashboard/grid                     all account cards (HTMX poll target)
- GET  /dashboard/partial/account/{id}     single account card
- GET  /dashboard/stream                   SSE live quota stream
- POST /admin/accounts (new)               add an account (Bearer required)
"""

import asyncio
import hmac
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, Cookie, Depends, HTTPException, Request, Security
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.security import APIKeyHeader
from fastapi.templating import Jinja2Templates
from itsdangerous import BadSignature, URLSafeTimedSerializer
from loguru import logger
from pydantic import BaseModel, Field

import config
from routes.admin import verify_api_key
from config import (
    APP_VERSION,
    SERVER_HOST,
    SERVER_PORT,
    DEFAULT_TEXT_MODEL,
    DEFAULT_VISION_MODEL,
    ACCOUNTS_CONFIG_FILE,
)

# Templates dir is a sibling of the routes package (project root / templates).
_TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))


# ----------------------------------------------------------------------------
# Jinja2 custom filters
# ----------------------------------------------------------------------------

def _status_class(acc: Dict[str, Any]) -> str:
    """CSS/status class for an account snapshot."""
    if not acc.get("enabled", True):
        return "disabled"
    if acc.get("circuit_state") == "open":
        return "circuit_open"
    if acc.get("is_current") and not acc.get("quota_exhausted"):
        return "active"
    return "standby"


def _status_label(acc: Dict[str, Any]) -> str:
    """Emoji + text status badge label."""
    return {
        "active": "ACTIVE",
        "standby": "STANDBY",
        "circuit_open": "CIRCUIT_OPEN",
        "disabled": "DISABLED",
    }.get(_status_class(acc), "STANDBY")


def _status_badge(acc: Dict[str, Any]) -> str:
    cls = _status_class(acc)
    emoji = {"active": "\U0001F7E2", "standby": "\U0001F7E1",
             "circuit_open": "\U0001F534", "disabled": "\u26AA"}.get(cls, "\U0001F7E1")
    return f"{emoji} {_status_label(acc)}"


def _plan_label(plan: Optional[str]) -> str:
    """Normalize plan level to Pro / Standard / Lite / Title-case."""
    if not plan:
        return "-"
    s = str(plan).strip().lower()
    return {"pro": "Pro", "lite": "Lite", "standard": "Standard",
            "std": "Standard", "unknown": "-"}.get(s, plan.capitalize())


def _fmt_num(n: Any) -> str:
    """Compact human number (1.2M, 672.3K)."""
    try:
        n = float(n)
    except (TypeError, ValueError):
        return "-"
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return str(int(n))


def _pct_class(p: Any) -> str:
    """Color class by usage percentage: ok <70, warn 70-90, crit >90."""
    try:
        p = float(p or 0)
    except (TypeError, ValueError):
        p = 0.0
    if p >= 90:
        return "crit"
    if p >= 70:
        return "warn"
    return "ok"


templates.env.filters["status_class"] = _status_class
templates.env.filters["status_label"] = _status_badge
templates.env.filters["plan_label"] = _plan_label
templates.env.filters["fmt_num"] = _fmt_num
templates.env.filters["pct_class"] = _pct_class


# ----------------------------------------------------------------------------
# Router
# ----------------------------------------------------------------------------

# Cookie + header auth for the dashboard.
#
# Browsers cannot attach an Authorization header to top-level navigations, so
# the dashboard authenticates via a signed session cookie set by POST
# /dashboard/login. HTMX/fetch calls additionally send the Bearer header (the
# key is held in sessionStorage on the client and never embedded in the page).
DASHBOARD_COOKIE_NAME = "zai_dashboard_session"
DASHBOARD_SESSION_MAX_AGE = 12 * 3600  # 12 hours

_dash_api_key_header = APIKeyHeader(name="Authorization", auto_error=False)


def _serializer() -> URLSafeTimedSerializer:
    """Signer for the dashboard session cookie (keyed by the live proxy key)."""
    return URLSafeTimedSerializer(
        config.PROXY_API_KEY, salt="zai-dashboard-session"
    )


def _issue_session_cookie() -> str:
    """Create a signed session token bound to the current proxy key."""
    return _serializer().dumps({"ok": True})


def _valid_session_cookie(token: Optional[str]) -> bool:
    """Validate a dashboard session cookie."""
    if not token:
        return False
    try:
        _serializer().loads(token, max_age=DASHBOARD_SESSION_MAX_AGE)
        return True
    except BadSignature:
        return False
    except Exception:  # noqa: BLE001
        return False


async def verify_dashboard_access(
    auth_header: str = Security(_dash_api_key_header),
    session: Optional[str] = Cookie(default=None, alias=DASHBOARD_COOKIE_NAME),
) -> bool:
    """
    Authorize a dashboard request via signed session cookie OR Bearer header.

    Reads config.PROXY_API_KEY live so test harnesses that monkeypatch it work.
    """
    expected = f"Bearer {config.PROXY_API_KEY}"
    # Constant-time comparison: a plain ``==`` short-circuits at the first
    # differing byte, leaking the key to a timing attacker. Every other auth
    # site in this codebase uses compare_digest; this must too.
    if auth_header and expected and hmac.compare_digest(auth_header, expected):
        return True
    if _valid_session_cookie(session):
        return True
    logger.warning("Rejected dashboard request without valid session/key")
    raise HTTPException(status_code=401, detail="Authentication required")


router = APIRouter(
    tags=["dashboard"], dependencies=[Depends(verify_dashboard_access)]
)


def _mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "****"
    return f"{key[:4]}...{key[-4:]}"


def _server_url() -> str:
    host = SERVER_HOST if SERVER_HOST not in ("0.0.0.0", "") else "127.0.0.1"
    return f"http://{host}:{SERVER_PORT}"


def _page_context(request: Request) -> Dict[str, Any]:
    """Build the render context shared by page/grid/partial."""
    manager = request.app.state.account_manager
    return {
        "request": request,
        "app_version": APP_VERSION,
        "server_url": _server_url(),
        "current_account_id": manager.get_current_account_id(),
        "accounts": manager.list_accounts(),
        "defaults": {
            "text_model": DEFAULT_TEXT_MODEL,
            "vision_model": DEFAULT_VISION_MODEL,
        },
        "accounts_file": ACCOUNTS_CONFIG_FILE,
        "now_epoch": time.time(),
        "admin_base": "/admin",
        "stream_url": "/dashboard/stream",
        "partial_url": "/dashboard/partial/account/",
        "grid_url": "/dashboard/grid",
    }


@router.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page(request: Request):
    """Render the full dashboard page with initial account data."""
    return templates.TemplateResponse("dashboard.html", _page_context(request))


@router.get("/dashboard/grid", response_class=HTMLResponse, name="dashboard_grid")
async def dashboard_grid(request: Request):
    """Render just the account cards (HTMX 30s polling fallback target)."""
    return templates.TemplateResponse("_grid.html", _page_context(request))


@router.get("/dashboard/partial/account/{account_id}", response_class=HTMLResponse)
async def dashboard_account_partial(request: Request, account_id: str):
    """Render a single account card for HTMX/JS swap."""
    manager = request.app.state.account_manager
    accounts = manager.list_accounts()
    acc = next((a for a in accounts if a.get("id") == account_id), None)
    if acc is None:
        raise HTTPException(status_code=404, detail=f"Account not found: {account_id}")
    ctx = _page_context(request)
    ctx["acc"] = acc
    return templates.TemplateResponse("_account_card.html", ctx)


@router.get("/dashboard/stream")
async def dashboard_stream(request: Request):
    """
    Server-Sent Events stream of account snapshots.

    Emits an `accounts` event roughly every 5s (and immediately on connect).
    Stops when the client disconnects.
    """
    manager = request.app.state.account_manager

    async def event_gen():
        # Initial retry hint + first frame.
        yield "retry: 5000\n\n"
        while True:
            if await request.is_disconnected():
                break
            payload = {
                "current_account_id": manager.get_current_account_id(),
                "accounts": manager.list_accounts(),
                "ts": time.time(),
            }
            yield f"event: accounts\ndata: {json.dumps(payload)}\n\n"
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                break

    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        "Connection": "keep-alive",
    }
    return StreamingResponse(
        event_gen(), media_type="text/event-stream", headers=headers
    )


# ----------------------------------------------------------------------------
# Add account (mutation; Bearer required)
# ----------------------------------------------------------------------------

class NewAccount(BaseModel):
    """Payload for adding a new account from the dashboard modal."""
    api_key: str = Field(..., min_length=1)
    name: Optional[str] = None
    priority: int = 0
    text_model: Optional[str] = None
    vision_model: Optional[str] = None


@router.post("/admin/accounts", dependencies=[Depends(verify_api_key)])
async def add_account(request: Request, payload: NewAccount):
    """
    Add a new account to rotation and persist it to the credentials file.

    Per-account text/vision models are stored for forward-compatibility but
    routing currently uses the global DEFAULT_TEXT_MODEL / DEFAULT_VISION_MODEL.
    """
    manager = request.app.state.account_manager
    api_key = payload.api_key.strip()
    if not api_key:
        raise HTTPException(status_code=400, detail="api_key is required")

    account_id = (payload.name or "").strip() or None
    try:
        new_id = await manager.add_account(
            api_key=api_key,
            account_id=account_id,
            priority=payload.priority,
            text_model=(payload.text_model or "").strip() or None,
            vision_model=(payload.vision_model or "").strip() or None,
        )
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001
        logger.error(f"Failed to add account: {e}")
        raise HTTPException(status_code=500, detail="Failed to add account") from e

    logger.info(f"Dashboard: added account {new_id}")
    return JSONResponse({"status": "added", "id": new_id})


# ----------------------------------------------------------------------------
# Auth: login / logout (NOT behind verify_dashboard_access)
# ----------------------------------------------------------------------------

auth_router = APIRouter(tags=["dashboard-auth"])


class DashboardLogin(BaseModel):
    """Payload for the dashboard login form."""
    api_key: str = Field(..., min_length=1)


def _cookie_kwargs(request: Request) -> Dict[str, Any]:
    """Cookie flags; Secure only when the request arrived over HTTPS."""
    secure = request.url.scheme == "https"
    return {
        "httponly": True,
        "samesite": "strict",
        "secure": secure,
        "max_age": DASHBOARD_SESSION_MAX_AGE,
        "path": "/dashboard",
    }


@auth_router.post("/dashboard/login")
async def dashboard_login(request: Request, payload: DashboardLogin):
    """
    Validate the proxy key and set a signed session cookie.

    On success the SPA reloads and the cookie authorizes subsequent dashboard
    navigations / SSE; HTMX and fetch calls also carry the Bearer header.
    """
    submitted = (payload.api_key or "").strip()
    expected = (config.PROXY_API_KEY or "").strip()
    if not expected or not hmac.compare_digest(submitted, expected):
        logger.warning("Dashboard login rejected: invalid key")
        raise HTTPException(status_code=401, detail="Invalid API key")

    resp = JSONResponse({"status": "ok"})
    resp.set_cookie(
        DASHBOARD_COOKIE_NAME, _issue_session_cookie(), **_cookie_kwargs(request)
    )
    logger.info("Dashboard login succeeded")
    return resp


@auth_router.post("/dashboard/logout")
async def dashboard_logout(request: Request):
    """Clear the dashboard session cookie."""
    resp = JSONResponse({"status": "ok"})
    resp.delete_cookie(DASHBOARD_COOKIE_NAME, path="/dashboard")
    return resp