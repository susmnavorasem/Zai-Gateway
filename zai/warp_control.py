# -*- coding: utf-8 -*-

"""
Cloudflare WARP control helper for the self-healing egress-proxy bypass.

WHY THIS MODULE EXISTS
----------------------
Generation egress is routed through a local Cloudflare WARP SOCKS5 proxy
(``VPN_PROXY_URL=socks5://127.0.0.1:40000``). WARP hands the gateway a clean
Cloudflare egress IP that the upstream Aliyun WAF does not (yet) flag. Two
reliability gaps this module closes:

  (a) REBOOT GAP -- on startup the gateway ensures WARP is Connected in proxy
      mode (``warp_ensure_connected``) so a reboot can't leave generation dead.
  (b) BLOCKED-IP GAP -- when an Aliyun WAF block (HTTP 405) is detected, the
      gateway reconnects WARP (``warp_reconnect``) to rotate to a fresh egress
      IP, so a blocked IP self-heals without user action.

DESIGN GUARANTEES (every function honours all three)
----------------------------------------------------
* HIDDEN: every ``warp-cli`` subprocess is spawned with ``CREATE_NO_WINDOW`` on
  Windows (mirrors zai/captcha.py + gui/gateway.py) so no console window flashes
  -- the gateway runs headless under pythonw.exe.
* BOUNDED: every subprocess has a hard timeout; a hung warp-cli is killed and
  reaped, never orphaned and never able to stall the event loop indefinitely.
* NEVER RAISES: all functions are best-effort. On any error (warp-cli missing,
  timeout, unexpected output) they return a safe value ("unavailable" / False)
  and log a "WARP: ..." line. They must never crash startup or the request path.

There are NO secrets here (warp-cli status/connect/disconnect take no
credentials), so logging is plain; we still never log anything sensitive.
"""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import time
from typing import List, Optional

from loguru import logger

from config import WARP_CLI_PATH, WARP_PROXY_PORT

# On Windows, spawning a child via asyncio.create_subprocess_exec briefly flashes
# a console window. CREATE_NO_WINDOW suppresses it; 0 on non-Windows (no-op,
# portable). Mirrors zai/captcha.py:66 and gui/gateway.py.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

# Per-call hard timeout (seconds) for a single warp-cli invocation.
_CLI_TIMEOUT = 8.0
# How long warp_ensure_connected / warp_reconnect poll for the Connected state.
_CONNECT_WAIT = 20.0
# Delay between status polls while waiting for Connected.
_POLL_INTERVAL = 1.0


async def _reap(proc: Optional[asyncio.subprocess.Process]) -> None:
    """Best-effort kill+wait so a hung/errored child is never orphaned."""
    if proc is None:
        return
    try:
        proc.kill()
    except (ProcessLookupError, OSError):
        pass
    try:
        await proc.wait()
    except Exception:  # noqa: BLE001 - reaping is cleanup, never part of contract
        pass


async def _run_warp(*args: str, timeout: float = _CLI_TIMEOUT) -> Optional[str]:
    """
    Run ``warp-cli <args>`` hidden, with a hard timeout. Best-effort.

    Returns the decoded stdout (stripped) on a clean (exit 0) run, or None on
    ANY problem: binary missing, non-zero exit, timeout, spawn error. Never
    raises. A hung process is killed and reaped so it cannot leak or stall the
    loop past ``timeout``.
    """
    argv: List[str] = [WARP_CLI_PATH, *args]
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            creationflags=_NO_WINDOW,
        )
    except (FileNotFoundError, OSError) as e:
        logger.warning(
            f"WARP: cannot launch warp-cli ('{WARP_CLI_PATH}'): {type(e).__name__}"
        )
        return None
    except Exception as e:  # noqa: BLE001 - never raise from a best-effort helper
        logger.warning(f"WARP: warp-cli spawn failed: {type(e).__name__}")
        return None

    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        await _reap(proc)
        logger.warning(f"WARP: warp-cli {' '.join(args)} timed out after {timeout}s")
        return None
    except Exception as e:  # noqa: BLE001
        await _reap(proc)
        logger.warning(f"WARP: warp-cli {' '.join(args)} errored: {type(e).__name__}")
        return None

    if proc.returncode != 0:
        err_txt = (err or b"").decode("utf-8", errors="replace").strip()
        first = err_txt.splitlines()[0] if err_txt else ""
        logger.warning(
            f"WARP: warp-cli {' '.join(args)} exited {proc.returncode}"
            + (f": {first[:200]}" if first else "")
        )
        return None
    return (out or b"").decode("utf-8", errors="replace").strip()


def _parse_status(raw: Optional[str]) -> str:
    """
    Parse ``warp-cli status`` output into a coarse state.

    Real output (verified on the live binary) is multi-line, e.g.::

        Status update: Connected
        Network: healthy

    Returns one of:
      * "Connected"    -- the status line says Connected.
      * "Disconnected" -- the status line says Disconnected/Disconnecting.
      * "unknown"      -- ran but the state could not be classified.
      * "unavailable"  -- warp-cli could not be run at all (raw is None).
    """
    if raw is None:
        return "unavailable"
    low = raw.lower()
    # "Disconnected" contains "connected", so check the negative state FIRST.
    if "disconnected" in low or "disconnecting" in low:
        return "Disconnected"
    if "connected" in low:
        return "Connected"
    return "unknown"


def _port_listening(port: int, host: str = "127.0.0.1", timeout: float = 1.0) -> bool:
    """True if a TCP connect to host:port succeeds (the WARP socks5 is up)."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False
    except Exception:  # noqa: BLE001 - never raise from a best-effort probe
        return False


async def warp_status() -> str:
    """
    Return the current WARP state: "Connected" / "Disconnected" / "unknown" /
    "unavailable". Never raises.
    """
    raw = await _run_warp("status")
    return _parse_status(raw)


async def warp_ensure_connected() -> bool:
    """
    Ensure WARP is Connected in proxy mode, listening on WARP_PROXY_PORT.

    If already Connected (and the proxy port is listening) returns True
    immediately. Otherwise sets proxy mode and connects, then polls status up to
    ~20s for Connected AND confirms 127.0.0.1:<WARP_PROXY_PORT> is accepting
    connections. Best-effort; returns False (never raises) if WARP cannot be
    brought up. Used at startup to close the reboot gap.
    """
    state = await warp_status()
    if state == "Connected" and _port_listening(WARP_PROXY_PORT):
        logger.info("WARP: already Connected, egress ready")
        return True

    if state == "unavailable":
        logger.warning("WARP: warp-cli unavailable; cannot ensure connection")
        return False

    logger.info(f"WARP: state={state}; bringing WARP up (mode proxy + connect)")
    # Set proxy mode (idempotent) then connect. Either may already be in the
    # desired state; _run_warp logs+swallows a non-zero exit, we proceed to poll.
    await _run_warp("mode", "proxy")
    await _run_warp("connect")

    deadline = time.monotonic() + _CONNECT_WAIT
    while time.monotonic() < deadline:
        if await warp_status() == "Connected" and _port_listening(WARP_PROXY_PORT):
            logger.info("WARP: connected, egress ready")
            return True
        await asyncio.sleep(_POLL_INTERVAL)

    logger.warning(
        "WARP: did not reach Connected within "
        f"{_CONNECT_WAIT:.0f}s -- generation may fail until WARP is up"
    )
    return False


async def warp_reconnect() -> bool:
    """
    Reconnect WARP (disconnect then connect) to rotate the egress IP.

    Used by the self-heal path after an Aliyun WAF block to obtain a fresh
    Cloudflare egress IP. Best-effort; polls for Connected up to ~20s and
    confirms the proxy port is listening. Returns True on success, False
    otherwise. Never raises.
    """
    logger.info("WARP: reconnecting to rotate egress IP (disconnect + connect)")
    await _run_warp("disconnect")
    await _run_warp("connect")

    deadline = time.monotonic() + _CONNECT_WAIT
    while time.monotonic() < deadline:
        if await warp_status() == "Connected" and _port_listening(WARP_PROXY_PORT):
            logger.info("WARP: reconnected, fresh egress IP ready")
            return True
        await asyncio.sleep(_POLL_INTERVAL)

    logger.warning(f"WARP: reconnect did not reach Connected within {_CONNECT_WAIT:.0f}s")
    return False
