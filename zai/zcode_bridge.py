# -*- coding: utf-8 -*-
"""
ZCode CDP Bridge — alternate generation backend.

Routes generation through the ZCode desktop app's UI via a long-lived Node
sidecar (scripts/zcode_bridge_sidecar.js) that holds a CDP connection to the
running Electron app. This bypasses the raw /zcode-plan/ POST path which
returns 405/3012 for free Start Plan accounts.

MVP limitations:
- Non-streaming only (stream=true is rejected by the route handler).
- Single pinned desktop account (whoever is logged into ZCode).
- One generation at a time (serialized via asyncio.Lock).
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass
from typing import Optional

from loguru import logger


@dataclass
class BridgeGenResult:
    """Outcome of a single bridge generation request."""
    status: Optional[int] = None
    body: Optional[str] = None
    error: Optional[str] = None


class ZCodeBridge:
    """Manages the Node sidecar subprocess that drives ZCode via CDP.

    Lifecycle mirrors CaptchaSolver: lazy subprocess start, availability
    probe, async lock for serialization, restart-on-death.
    """

    def __init__(
        self,
        *,
        cdp_url: str = "http://127.0.0.1:9222",
        script_path: str = "",
        node_bin: str = "node",
        gen_timeout: int = 90,
    ):
        self._cdp_url = cdp_url
        self._script_path = script_path
        self._node_bin = node_bin
        self._gen_timeout = gen_timeout
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._lock = asyncio.Lock()
        self._available: Optional[tuple[bool, str]] = None
        self._available_at: float = 0.0

    # ------------------------------------------------------------------
    # Availability
    # ------------------------------------------------------------------

    async def check_availability(self) -> tuple[bool, str]:
        """Check node binary exists + sidecar script exists."""
        problems = []
        if not os.path.isfile(self._script_path):
            problems.append(f"sidecar script not found at {self._script_path}")
        # Quick node check
        try:
            proc = await asyncio.create_subprocess_exec(
                self._node_bin, "--version",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await asyncio.wait_for(proc.communicate(), timeout=5.0)
            if proc.returncode != 0:
                problems.append("node --version returned non-zero")
        except Exception as e:
            problems.append(f"node binary '{self._node_bin}' not found: {e}")
        if problems:
            detail = "; ".join(problems)
            self._available = (False, detail)
            self._available_at = time.time()
            return self._available
        detail = f"script={os.path.basename(self._script_path)}, node=ok"
        self._available = (True, detail)
        self._available_at = time.time()
        return self._available

    # ------------------------------------------------------------------
    # Subprocess lifecycle
    # ------------------------------------------------------------------

    async def ensure_started(self) -> bool:
        """Start the sidecar subprocess if not running. Returns True if usable."""
        if self._proc is not None and self._proc.returncode is None:
            # Still running
            return True
        # Need to start (or restart)
        try:
            env = dict(os.environ)
            env["CDP_URL"] = self._cdp_url
            self._proc = await asyncio.create_subprocess_exec(
                self._node_bin, self._script_path,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            logger.info(f"ZCode bridge sidecar started (PID {self._proc.pid})")
            return True
        except Exception as e:
            logger.error(f"Failed to start ZCode bridge sidecar: {e}")
            self._proc = None
            return False

    async def _send_recv(self, msg: dict, timeout: float) -> Optional[dict]:
        """Send a JSON line to sidecar stdin, read one JSON line from stdout."""
        if not await self.ensure_started():
            return None
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            return None
        try:
            line = json.dumps(msg) + "\n"
            proc.stdin.write(line.encode("utf-8"))
            await proc.stdin.drain()
        except Exception as e:
            logger.error(f"Bridge sidecar write failed: {e}")
            self._proc = None
            return None
        try:
            raw = await asyncio.wait_for(proc.stdout.readline(), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning(f"Bridge sidecar response timed out ({timeout}s)")
            return None
        if not raw:
            # Sidecar died (stdout EOF)
            logger.error("Bridge sidecar stdout closed (process died)")
            self._proc = None
            return None
        try:
            return json.loads(raw.decode("utf-8").strip())
        except Exception as e:
            logger.error(f"Bridge sidecar returned malformed JSON: {e}")
            return None

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    async def generate(
        self, model: str, prompt: str, *, timeout: int = None
    ) -> BridgeGenResult:
        """Send a generation request through the bridge sidecar.

        Args:
            model: ZCode wire model id (e.g. "GLM-5-Turbo").
            prompt: User prompt text.
            timeout: Override timeout (seconds). Defaults to gen_timeout.

        Returns:
            BridgeGenResult with status/body or error.
        """
        if timeout is None:
            timeout = self._gen_timeout

        async with self._lock:
            # First ensure sidecar is alive
            if not await self.ensure_started():
                return BridgeGenResult(error="Bridge sidecar not available")

            msg = {
                "cmd": "generate",
                "id": f"gen_{int(time.time()*1000)}",
                "model": model,
                "prompt": prompt,
                "timeout_ms": timeout * 1000,
            }
            resp = await self._send_recv(msg, timeout + 10)
            if resp is None:
                return BridgeGenResult(error="Bridge sidecar returned no response")

            if not resp.get("ok"):
                return BridgeGenResult(error=resp.get("error", "unknown bridge error"))

            return BridgeGenResult(
                status=resp.get("status"),
                body=resp.get("body"),
            )

    # ------------------------------------------------------------------
    # Teardown
    # ------------------------------------------------------------------

    async def shutdown(self) -> None:
        """Kill the sidecar subprocess."""
        proc = self._proc
        self._proc = None
        if proc is not None and proc.returncode is None:
            try:
                # Try graceful shutdown
                if proc.stdin is not None:
                    proc.stdin.write(b'{"cmd":"shutdown"}\n')
                    await proc.stdin.drain()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
            except Exception as e:
                logger.warning(f"Error during bridge sidecar shutdown: {e}")
                try:
                    proc.kill()
                except Exception:
                    pass
            logger.info("ZCode bridge sidecar stopped")
