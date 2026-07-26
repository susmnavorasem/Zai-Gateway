# -*- coding: utf-8 -*-

"""
ZAI Gateway - OpenAI- and Anthropic-compatible proxy for Z.AI (GLM) Coding Plan.

Wires together the FastAPI app, shared HTTP client, AccountManager, model
router, and route handlers.

Usage:
    python main.py
    python main.py --host 127.0.0.1 --port 9000
    uvicorn main:app --port 8000
"""

import os
import sys

# --- Headless (pythonw.exe) guard -------------------------------------------
# Under pythonw.exe there is NO console: sys.stdout / sys.stderr are None (or
# invalid). The FIRST write to them (loguru's default stderr sink, uvicorn's
# console handlers, or any print) raises and the process dies before binding
# the port. Redirect any missing std stream to os.devnull BEFORE importing
# anything that may write to them (loguru, uvicorn). Under normal python.exe
# both streams exist, so this is a no-op there. Logs are NOT lost: a loguru
# file sink is configured below.
if sys.stdout is None or sys.stderr is None:
    _devnull = open(os.devnull, "w")  # noqa: SIM115 - kept open for process life
    if sys.stdout is None:
        sys.stdout = _devnull
    if sys.stderr is None:
        sys.stderr = _devnull

import argparse
import asyncio
import re
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from config import (
    APP_TITLE,
    APP_DESCRIPTION,
    APP_VERSION,
    LOG_LEVEL,
    LOG_FILE,
    LOG_ROTATION,
    LOG_RETENTION,
    SERVER_HOST,
    SERVER_PORT,
    DEFAULT_SERVER_HOST,
    DEFAULT_SERVER_PORT,
    STREAMING_READ_TIMEOUT,
    CONNECT_TIMEOUT,
    ACCOUNTS_CONFIG_FILE,
    ACCOUNTS_STATE_FILE,
    VPN_PROXY_URL,
    CORS_ORIGINS,
)
import config as _config
from zai.account_manager import AccountManager
from zai.zcode_connect import ZCodeOAuthManager
from routes.openai import router as openai_router
from routes.anthropic import router as anthropic_router
from routes.admin import router as admin_router
from routes.dashboard import router as dashboard_router
from routes.dashboard import auth_router as dashboard_auth_router


# --- Logging ---
# The gateway runs headless under pythonw.exe (no console). Logs go to a
# rotating FILE so nothing is lost; a console sink is added only when a real
# console is attached (sys.stderr is a TTY), so foreground `python main.py`
# keeps its colorized output while pythonw never crashes on a null stream.
logger.remove()

_LOG_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
    "<level>{message}</level>"
)

# File sink (default; the durable record for headless runs).
if LOG_FILE:
    try:
        Path(LOG_FILE).resolve().parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            LOG_FILE,
            level=LOG_LEVEL,
            rotation=LOG_ROTATION,
            retention=LOG_RETENTION,
            encoding="utf-8",
            enqueue=True,
            backtrace=False,
            diagnose=False,
            format=_LOG_FORMAT,
            colorize=False,
        )
    except Exception as _log_e:  # noqa: BLE001 - never let logging setup kill boot
        # Fall back to whatever console exists; do not crash on a bad log path.
        print(f"WARNING: could not open log file {LOG_FILE!r}: {_log_e}")

# Console sink only when an interactive console is actually present. Under
# pythonw the devnull guard above leaves a non-tty stream, so we skip it.
if getattr(sys.stderr, "isatty", lambda: False)():
    logger.add(
        sys.stderr,
        level=LOG_LEVEL,
        colorize=True,
        format=_LOG_FORMAT,
    )


def _configure_stdlib_logging_to_loguru() -> None:
    """Redirect stdlib logging (uvicorn, asyncio) into loguru.

    Uvicorn installs StreamHandlers on sys.stdout/stderr by default; under
    pythonw those are the devnull stream (harmless) but the records would be
    lost. Intercepting them sends uvicorn's startup/access lines to the loguru
    file sink so the headless run is fully diagnosable.
    """
    import logging

    class InterceptHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:  # noqa: D401
            try:
                level = logger.level(record.levelname).name
            except ValueError:
                level = record.levelno
            frame, depth = logging.currentframe(), 2
            while frame and frame.f_code.co_filename == logging.__file__:
                frame = frame.f_back
                depth += 1
            logger.opt(depth=depth, exception=record.exc_info).log(
                level, record.getMessage()
            )

    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)
    for name in (
        "uvicorn",
        "uvicorn.error",
        "uvicorn.access",
        "fastapi",
        "asyncio",
    ):
        lg = logging.getLogger(name)
        lg.handlers = [InterceptHandler()]
        lg.propagate = False


# --- Proxy configuration (httpx picks up env vars) ---
if VPN_PROXY_URL:
    proxy_url = VPN_PROXY_URL if "://" in VPN_PROXY_URL else f"http://{VPN_PROXY_URL}"
    os.environ["HTTP_PROXY"] = proxy_url
    os.environ["HTTPS_PROXY"] = proxy_url
    os.environ["ALL_PROXY"] = proxy_url
    existing = os.environ.get("NO_PROXY", "")
    os.environ["NO_PROXY"] = f"{existing},127.0.0.1,localhost".strip(",")
    logger.info(f"Proxy configured: {proxy_url}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared client and account manager; tear down on shutdown."""
    logger.info("Starting ZAI Gateway...")

    # Fail fast on insecure/missing required config (read live config value so
    # test harnesses that monkeypatch config.PROXY_API_KEY are respected).
    _config.validate_required_config()

    # WARP egress readiness (reboot-safety). Generation egress is routed through
    # a local Cloudflare WARP SOCKS5 proxy; if WARP is not Connected before the
    # gateway serves traffic, ALL generation fails until a manual reconnect. When
    # the proxy is a local WARP socks5 and auto-manage is on, bring WARP up here
    # so an autostart-after-reboot launch self-heals the egress. Best-effort:
    # never crash startup -- balance/admin still work and generation errors
    # cleanly if WARP can't come up.
    if _config.is_warp_managed():
        try:
            from zai.warp_control import warp_ensure_connected

            warp_ok = await warp_ensure_connected()
            if warp_ok:
                logger.info("WARP connected, egress ready")
            else:
                logger.warning(
                    "WARP not available -- generation may fail until WARP is up"
                )
        except Exception as e:  # noqa: BLE001 - never block startup on WARP
            logger.warning(f"WARP readiness check failed: {type(e).__name__}")
    else:
        logger.debug("WARP auto-manage inert (not a local WARP proxy / disabled)")

    limits = httpx.Limits(
        max_connections=100, max_keepalive_connections=20, keepalive_expiry=30.0
    )
    timeout = httpx.Timeout(
        connect=CONNECT_TIMEOUT, read=STREAMING_READ_TIMEOUT,
        write=CONNECT_TIMEOUT, pool=CONNECT_TIMEOUT,
    )
    app.state.http_client = httpx.AsyncClient(
        limits=limits, timeout=timeout, follow_redirects=True
    )

    manager = AccountManager(
        credentials_file=ACCOUNTS_CONFIG_FILE, state_file=ACCOUNTS_STATE_FILE
    )
    manager.set_shared_client(app.state.http_client)
    await manager.load_credentials()
    await manager.load_state()
    app.state.account_manager = manager

    # Aliyun captcha solver for the zcode-plan generation path. Constructed
    # unconditionally (cheap; no subprocess at init). When generation is routed
    # via zcode-plan we log a one-time availability probe so a missing
    # Node/jsdom runtime is visible at startup without blocking boot.
    from zai.captcha import CaptchaSolver

    app.state.captcha_solver = CaptchaSolver(shared_client=app.state.http_client)
    if _config.ROUTE_GENERATION_VIA_ZCODE_PLAN:
        try:
            available, detail = await app.state.captcha_solver.check_availability()
            if available:
                logger.info(f"zcode-plan generation enabled; captcha solver ready ({detail})")
            else:
                logger.warning(
                    f"zcode-plan generation enabled but {detail} "
                    "Generation requests will fail with a clear error until fixed."
                )
        except Exception as e:  # noqa: BLE001 - never block startup on the probe
            logger.warning(f"Captcha solver availability probe failed: {e}")

    # ZCode CDP bridge for generation via the desktop app UI (bypasses 405/3012).
    if _config.ROUTE_GENERATION_VIA_ZCODE_BRIDGE:
        from zai.zcode_bridge import ZCodeBridge
        app.state.zcode_bridge = ZCodeBridge(
            cdp_url=_config.ZCODE_BRIDGE_CDP_URL,
            script_path=_config.ZCODE_BRIDGE_SIDECAR_SCRIPT,
            node_bin=_config.ZCODE_CAPTCHA_NODE_BIN,
            gen_timeout=_config.ZCODE_BRIDGE_GEN_TIMEOUT,
        )
        try:
            available, detail = await app.state.zcode_bridge.check_availability()
            if available:
                logger.info(f"zcode-bridge generation enabled; bridge ready ({detail})")
            else:
                logger.warning(f"zcode-bridge generation enabled but {detail}")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Bridge availability probe failed: {e}")

    # ZCode OAuth "add account" manager. Its persist callback registers the
    # captured account into the same manager (sequential rotation).
    async def _persist_oauth_account(**kwargs):
        return await manager.register_zcode_account(**kwargs)

    app.state.oauth_manager = ZCodeOAuthManager(
        _persist_oauth_account,
        shared_client=app.state.http_client,
        result_ttl=_config.ZCODE_OAUTH_RESULT_TTL,
    )

    if not manager.accounts:
        logger.warning(
            f"No accounts loaded. Create {ACCOUNTS_CONFIG_FILE} with at least "
            f"one {{'api_key': '...'}} entry."
        )

    save_task = asyncio.create_task(manager.save_state_periodically())
    quota_poll_task = asyncio.create_task(manager.poll_quotas_periodically())
    logger.info("ZAI Gateway initialized")

    yield

    logger.info("Shutting down ZAI Gateway...")
    save_task.cancel()
    try:
        await save_task
    except asyncio.CancelledError:
        pass
    quota_poll_task.cancel()
    try:
        await quota_poll_task
    except asyncio.CancelledError:
        pass
    oauth_manager = getattr(app.state, "oauth_manager", None)
    if oauth_manager is not None:
        try:
            await oauth_manager.shutdown()
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Error shutting down OAuth manager: {e}")
    bridge = getattr(app.state, "zcode_bridge", None)
    if bridge is not None:
        try:
            await bridge.shutdown()
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Error shutting down ZCode bridge: {e}")
    await manager._save_state()
    try:
        await app.state.http_client.aclose()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Error closing HTTP client: {e}")


app = FastAPI(
    title=APP_TITLE,
    description=APP_DESCRIPTION,
    version=APP_VERSION,
    lifespan=lifespan,
)

# CORS: disabled by default (empty CORS_ORIGINS). A wildcard "*" is permitted
# for local development only, and forces allow_credentials=False because the
# browser CORS spec forbids credentialed requests against a wildcard origin.
if CORS_ORIGINS:
    _allow_wildcard = "*" in CORS_ORIGINS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if _allow_wildcard else CORS_ORIGINS,
        allow_credentials=False if _allow_wildcard else True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    if _allow_wildcard:
        logger.warning(
            "CORS: wildcard '*' origin enabled (credentials disabled). "
            "Do NOT use this in production."
        )
    else:
        logger.info(f"CORS: enabled for origins {CORS_ORIGINS}")
else:
    logger.info("CORS: disabled (set CORS_ORIGINS to enable cross-origin access)")

# Concise 422 diagnostic for /v1/chat/completions client-compat issues.
# Logs exc.errors() (field loc + type) and the first ~3KB of the raw body with
# Bearer/JWT secrets redacted. The Authorization header is NEVER logged.
_DIAG_SECRET_RE = re.compile(
    r"(?i)(Bearer\s+)([A-Za-z0-9._\-]{12,})|(eyJ[A-Za-z0-9._\-]{12,})"
)


def _diag_redact(text: str) -> str:
    def _sub(m):
        if m.group(1):
            return f"{m.group(1)}<redacted>"
        return "<redacted-jwt>"
    return _DIAG_SECRET_RE.sub(_sub, text)


@app.exception_handler(RequestValidationError)
async def _validation_error_handler(request: Request, exc: RequestValidationError):
    try:
        if request.url.path == "/v1/chat/completions":
            raw = await request.body()
            snippet = _diag_redact(raw[:3000].decode("utf-8", errors="replace"))
            logger.warning(
                f"[422] path={request.url.path} errors={exc.errors()!r} "
                f"body[:3000]={snippet}"
            )
    except Exception as _e:  # noqa: BLE001
        logger.warning(f"[422] failed to capture body: {_e}")
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


app.include_router(openai_router)
app.include_router(anthropic_router)
app.include_router(admin_router)
app.include_router(dashboard_auth_router)
app.include_router(dashboard_router)

# Mount static assets for the dashboard (CSS/JS).
_STATIC_DIR = Path(__file__).resolve().parent / "static"
if _STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")
else:
    logger.warning(f"Static dir not found: {_STATIC_DIR}")


def parse_cli_args() -> argparse.Namespace:
    """Parse host/port CLI arguments."""
    parser = argparse.ArgumentParser(description=f"{APP_TITLE} - {APP_DESCRIPTION}")
    parser.add_argument("-H", "--host", type=str, default=None)
    parser.add_argument("-p", "--port", type=int, default=None)
    parser.add_argument("-v", "--version", action="version", version=f"%(prog)s {APP_VERSION}")
    return parser.parse_args()


if __name__ == "__main__":
    import uvicorn

    _configure_stdlib_logging_to_loguru()

    args = parse_cli_args()
    host = args.host or SERVER_HOST or DEFAULT_SERVER_HOST
    port = args.port or SERVER_PORT or DEFAULT_SERVER_PORT
    logger.info(f"Starting Uvicorn on {host}:{port}")
    uvicorn.run("main:app", host=host, port=port, log_config=None)
