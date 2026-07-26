# -*- coding: utf-8 -*-

"""
Aliyun captcha solver wrapper for the zcode-plan generation path.

WHY THIS MODULE EXISTS
----------------------
The zcode-plan generation endpoint
(`https://zcode.z.ai/api/v1/zcode-plan/anthropic/v1/messages`) is protected by
an Aliyun captcha. Each request must carry a freshly minted, single-use
`x-aliyun-captcha-verify-param` header (plus `x-aliyun-captcha-verify-region`).
Without it the upstream returns HTTP 403 {"code":3007,"msg":"captcha verify
failed"}. The verify_param can only be produced by executing the Aliyun Captcha
JS SDK in a browser/DOM, so minting it is NOT a pure-Python operation: this
module shells out to a Node script (``scripts/zcode_captcha_solve.js --json``).

RUNTIME REQUIREMENTS (degrade gracefully if absent)
---------------------------------------------------
- Node.js on PATH (config.ZCODE_CAPTCHA_NODE_BIN).
- The npm package ``jsdom`` resolvable from the solver script's directory.
- The Aliyun SDK text alongside the script (``AliyunCaptcha.js``).

If ANY of these is missing, the solver is unavailable: ``solve_captcha`` raises
``CaptchaSolverUnavailable`` with a clear, actionable message. Callers translate
that into a clean per-request failure so quota polling, account import and
rotation keep working and the gateway still starts. Nothing here runs at import
time and nothing crashes the process.

SECURITY
--------
- The minted ``verify_param`` and the account JWT are secrets. They are NEVER
  logged (only lengths / masked forms appear in debug logs).
- The captcha config is passed to the subprocess on stdin as JSON, and the
  subprocess is spawned with an explicit argv list (NOT shell=True), so no
  secret is ever placed on a shell command line.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import httpx
from loguru import logger

from config import (
    ZCODE_CAPTCHA_CONFIG_URL,
    ZCODE_CAPTCHA_SOLVER_SCRIPT,
    ZCODE_CAPTCHA_NODE_BIN,
    ZCODE_CAPTCHA_PLATFORM,
    ZCODE_CAPTCHA_CONFIG_TTL,
    ZCODE_CAPTCHA_AVAILABILITY_NEG_TTL,
    ZCODE_CAPTCHA_SOLVE_TIMEOUT,
    ZCODE_APP_VERSION,
)
from zai.zcode_plan import CaptchaToken

# On Windows, spawning Node via asyncio.create_subprocess_exec briefly flashes a
# console window on every captcha solve. CREATE_NO_WINDOW suppresses it; 0 on
# non-Windows (no-op, portable). Mirrors the pattern in gui/gateway.py:42.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


class CaptchaSolverUnavailable(RuntimeError):
    """Raised when the captcha cannot be solved (missing runtime, bad output)."""


@dataclass
class CaptchaConfig:
    """The Aliyun captcha runtime config from client/configs."""
    scene_id: str
    prefix: str
    region: str
    enabled: bool = True

    def to_solver_input(self) -> Dict[str, Any]:
        """Shape the config the way the Node solver expects on stdin."""
        return {
            "sceneId": self.scene_id,
            "prefix": self.prefix,
            "region": self.region,
            "enabled": self.enabled,
        }


def _mask(value: Optional[str]) -> str:
    """Mask a secret for safe logging (length only, never the value)."""
    if not value:
        return "<empty>"
    return f"<{len(value)} chars>"


async def _reap(proc: Optional[Any]) -> None:
    """Best-effort kill+wait so a child process is never orphaned.

    Used after a probe/solve that errored or timed out: kill() the process and
    await wait() to collect its exit status, preventing zombie/leaked children
    (defects J/K). Never raises; reaping is cleanup, not part of the contract.
    """
    if proc is None:
        return
    try:
        proc.kill()
    except (ProcessLookupError, OSError):
        pass
    try:
        await proc.wait()
    except Exception:  # noqa: BLE001
        pass


class CaptchaSolver:
    """
    Async wrapper around the Node Aliyun captcha solver.

    Responsibilities:
      * fetch + cache the captcha config (client/configs) for a short TTL,
      * mint a verify_param by running the Node solver as a subprocess,
        serializing solving through an asyncio.Lock so concurrent requests
        don't race the solver,
      * degrade gracefully (CaptchaSolverUnavailable) when Node/jsdom/SDK are
        missing or the solver misbehaves.

    There is NO solved-token cache. A verify_param is single-use and is
    consumed by the upstream POST that immediately follows ``solve_captcha()``
    (see zcode_generation); caching it to hand to another caller would give
    that loser a spent param (upstream 3007). Each call therefore mints a
    fresh token on demand.
    """

    def __init__(
        self,
        shared_client: Optional[httpx.AsyncClient] = None,
        *,
        script_path: Optional[str] = None,
        node_bin: Optional[str] = None,
    ):
        self._shared_client = shared_client
        self._script_path = script_path or ZCODE_CAPTCHA_SOLVER_SCRIPT
        self._node_bin = node_bin or ZCODE_CAPTCHA_NODE_BIN
        self._lock = asyncio.Lock()
        self._config: Optional[CaptchaConfig] = None
        self._config_fetched_at: float = 0.0
        # Cache the availability probe result (None = not yet probed). A POSITIVE
        # result is cached for the process lifetime (Node/jsdom/SDK don't vanish);
        # a NEGATIVE result is only cached for a short TTL so a transient startup
        # probe failure does not disable generation forever (defect C).
        self._availability: Optional[tuple[bool, str]] = None
        self._availability_at: float = 0.0

    # ------------------------------------------------------------------
    # Availability
    # ------------------------------------------------------------------

    async def check_availability(self, *, refresh: bool = False) -> tuple[bool, str]:
        """
        Probe whether the solver can run: Node present, jsdom resolvable, SDK
        file present, solver script present.

        Returns (available, detail). ``detail`` is a human-readable string
        describing what is installed vs missing. Result is cached unless
        ``refresh`` is True.
        """
        # Defect C: serve a cached result only while it is still valid. A
        # positive result never expires; a negative one expires after
        # ZCODE_CAPTCHA_AVAILABILITY_NEG_TTL so a transient failure (e.g. a brief
        # PATH/race issue at startup) is re-probed instead of disabling the
        # solver for the whole process life.
        if self._availability is not None and not refresh:
            available_cached, _detail_cached = self._availability
            if available_cached:
                return self._availability
            age = time.time() - self._availability_at
            if age < ZCODE_CAPTCHA_AVAILABILITY_NEG_TTL:
                return self._availability

        problems = []
        node_ver = None

        # 1. Solver script present.
        if not os.path.isfile(self._script_path):
            problems.append(f"solver script not found at {self._script_path}")

        # 2. SDK text present alongside the script.
        sdk_path = os.path.join(os.path.dirname(self._script_path), "AliyunCaptcha.js")
        sdk_present = os.path.isfile(sdk_path)
        if not sdk_present:
            problems.append("Aliyun SDK text 'AliyunCaptcha.js' missing next to solver")

        # 3. Node present (and capture version).
        try:
            proc = await asyncio.create_subprocess_exec(
                self._node_bin, "--version",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                creationflags=_NO_WINDOW,
            )
            try:
                out, _err = await asyncio.wait_for(proc.communicate(), timeout=10.0)
                if proc.returncode == 0:
                    node_ver = out.decode("utf-8", errors="replace").strip()
                else:
                    problems.append("`node --version` returned non-zero")
            except asyncio.TimeoutError:
                # Defect K: a hung probe must be reaped, not orphaned.
                await _reap(proc)
                problems.append("node probe timed out")
        except (FileNotFoundError, OSError):
            problems.append(f"Node.js binary '{self._node_bin}' not found on PATH")
        except Exception as e:  # noqa: BLE001
            problems.append(f"node probe failed: {type(e).__name__}")

        # 4. jsdom resolvable from the solver script's directory.
        jsdom_ok = False
        if node_ver is not None:
            try:
                proc = await asyncio.create_subprocess_exec(
                    self._node_bin, "-e",
                    "require.resolve('jsdom')",
                    cwd=os.path.dirname(self._script_path) or None,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    creationflags=_NO_WINDOW,
                )
                try:
                    _o, _e = await asyncio.wait_for(proc.communicate(), timeout=10.0)
                    jsdom_ok = proc.returncode == 0
                    if not jsdom_ok:
                        problems.append("npm package 'jsdom' not installed/resolvable")
                except asyncio.TimeoutError:
                    # Defect K: reap the hung jsdom probe too.
                    await _reap(proc)
                    problems.append("jsdom probe timed out")
            except Exception as e:  # noqa: BLE001
                problems.append(f"jsdom probe failed: {type(e).__name__}")

        available = not problems
        if available:
            detail = f"Node {node_ver}, jsdom resolvable, SDK present"
        else:
            detail = (
                f"captcha solver unavailable: install Node.js + jsdom "
                f"(npm i jsdom) and place AliyunCaptcha.js next to the solver. "
                f"Details: {'; '.join(problems)}"
                + (f" (Node {node_ver})" if node_ver else "")
            )
        self._availability = (available, detail)
        self._availability_at = time.time()
        return self._availability

    # ------------------------------------------------------------------
    # Config
    # ------------------------------------------------------------------

    async def get_captcha_config(self, *, force: bool = False) -> CaptchaConfig:
        """
        Fetch ``client/configs`` and parse ``data.configs.captcha``, cached for
        ZCODE_CAPTCHA_CONFIG_TTL seconds.

        Raises CaptchaSolverUnavailable if the config cannot be fetched/parsed.
        """
        now = time.time()
        if (
            not force
            and self._config is not None
            and (now - self._config_fetched_at) < ZCODE_CAPTCHA_CONFIG_TTL
        ):
            return self._config

        url = (
            f"{ZCODE_CAPTCHA_CONFIG_URL}"
            f"?app_version={ZCODE_APP_VERSION}&platform={ZCODE_CAPTCHA_PLATFORM}"
        )
        try:
            payload = await self._http_get_json(url)
        except CaptchaSolverUnavailable:
            # Already a clean, classified error (e.g. non-JSON body); re-raise.
            raise
        except httpx.HTTPStatusError as e:
            # Non-2xx config response (defect D): surface as unavailable (503),
            # not an unhandled 500.
            raise CaptchaSolverUnavailable(
                f"captcha config fetch returned HTTP {e.response.status_code}"
            ) from e
        except (httpx.TimeoutException, httpx.RequestError) as e:
            raise CaptchaSolverUnavailable(
                f"captcha config fetch failed: {type(e).__name__}"
            ) from e

        cfg = self._parse_config(payload)
        if cfg is None:
            raise CaptchaSolverUnavailable(
                "captcha config malformed (missing data.configs.captcha.sceneId)"
            )
        self._config = cfg
        self._config_fetched_at = now
        logger.debug(
            f"Captcha config: scene={cfg.scene_id}, region={cfg.region}, "
            f"enabled={cfg.enabled}"
        )
        return cfg

    @staticmethod
    def _parse_config(payload: Any) -> Optional[CaptchaConfig]:
        """Extract data.configs.captcha into a CaptchaConfig (or None)."""
        if not isinstance(payload, dict):
            return None
        data = payload.get("data")
        if not isinstance(data, dict):
            return None
        configs = data.get("configs")
        if not isinstance(configs, dict):
            return None
        captcha = configs.get("captcha")
        if not isinstance(captcha, dict):
            return None
        scene_id = captcha.get("sceneId") or captcha.get("scene_id")
        region = captcha.get("region")
        prefix = captcha.get("prefix")
        if not scene_id or not region:
            return None
        return CaptchaConfig(
            scene_id=str(scene_id),
            prefix=str(prefix or ""),
            region=str(region),
            enabled=bool(captcha.get("enabled", True)),
        )

    async def _http_get_json(self, url: str) -> Any:
        """
        GET JSON using the shared client (or a transient one).

        Defect D: a non-2xx status or a non-JSON body (e.g. an HTML 5xx error
        page from an edge/proxy) previously escaped as a raw ValueError from
        ``resp.json()`` and surfaced to the route as an HTTP 500. Guard both:
        raise_for_status() turns 4xx/5xx into httpx.HTTPStatusError, and a JSON
        decode failure is wrapped ? all converted by the caller into a clean
        CaptchaSolverUnavailable (-> 503), never a 500.
        """
        if self._shared_client is not None:
            resp = await self._shared_client.get(url, timeout=ZCODE_CAPTCHA_SOLVE_TIMEOUT)
        else:
            async with httpx.AsyncClient(timeout=ZCODE_CAPTCHA_SOLVE_TIMEOUT) as c:
                resp = await c.get(url)
        resp.raise_for_status()
        try:
            return resp.json()
        except (ValueError, TypeError) as e:
            raise CaptchaSolverUnavailable(
                f"captcha config response was not valid JSON: {type(e).__name__}"
            ) from e

    # ------------------------------------------------------------------
    # Solving
    # ------------------------------------------------------------------

    def invalidate(self) -> None:
        """No-op hook retained as a stable contract for callers.

        ``zcode_generation`` calls ``invalidate()`` after consuming a token (or
        on a 403/3007). There is no shared solved-token cache to drop: each
        ``solve_captcha()`` mints a fresh single-use verify_param on demand, so
        invalidating is a no-op. The method is kept (and intentionally NOT
        removed) so the caller's lifecycle code does not need a special-case.
        """
        return None

    async def solve_captcha(self, *, force: bool = False) -> CaptchaToken:
        """
        Mint and return a fresh CaptchaToken (single-use verify_param).

        There is NO solved-token cache: a verify_param is consumed by the
        upstream POST that immediately follows this call, so reusing it across
        callers would give a loser a spent param (upstream 3007). Every call
        therefore runs the Node solver. ``force`` is accepted for API
        compatibility but has no effect (there is no cache to bypass). Solving
        is serialized through a lock so concurrent requests don't race the
        subprocess.

        Raises CaptchaSolverUnavailable when the solver cannot run / fails.
        """
        async with self._lock:
            available, detail = await self.check_availability()
            if not available:
                raise CaptchaSolverUnavailable(detail)

            cfg = await self.get_captcha_config()
            token = await self._run_solver(cfg)
            logger.info(
                f"Captcha solved: verify_param={_mask(token.verify_param)}, "
                f"region={token.region}"
            )
            return token

    async def _run_solver(self, cfg: CaptchaConfig) -> CaptchaToken:
        """
        Invoke the Node solver and parse its single-line JSON contract.

        Contract (stdout, one line):
          success: {"ok": true, "verify_param": "...", "region": "..."}
          failure: {"ok": false, "error": "..."}

        Raises CaptchaSolverUnavailable on timeout, non-zero exit with no
        parseable JSON, or an explicit failure result.
        """
        stdin_blob = json.dumps(cfg.to_solver_input()).encode("utf-8")
        try:
            proc = await asyncio.create_subprocess_exec(
                self._node_bin, self._script_path, "--json",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=os.path.dirname(self._script_path) or None,
                creationflags=_NO_WINDOW,
            )
        except (FileNotFoundError, OSError) as e:
            raise CaptchaSolverUnavailable(
                f"captcha solver unavailable: cannot launch Node "
                f"('{self._node_bin}'): {type(e).__name__}"
            ) from e

        # Defect J: communicate() must be wrapped so the child process is
        # ALWAYS reaped. The previous handler only caught asyncio.TimeoutError;
        # a different exception during I/O (e.g. BrokenPipeError when writing
        # stdin to a solver that has already crashed mid-receive) would escape
        # without kill()+wait(), leaking/zombifying the Node child. Catch
        # broadly: on timeout -> unavailable; on any other error -> re-raise
        # the original AFTER best-effort reaping so no child is orphaned.
        try:
            out, err = await asyncio.wait_for(
                proc.communicate(input=stdin_blob),
                timeout=ZCODE_CAPTCHA_SOLVE_TIMEOUT,
            )
        except asyncio.TimeoutError:
            await _reap(proc)
            raise CaptchaSolverUnavailable(
                f"captcha solver timed out after {ZCODE_CAPTCHA_SOLVE_TIMEOUT}s"
            ) from None
        except Exception:
            await _reap(proc)
            raise

        result = self._parse_solver_output(out, proc.returncode)
        if result is None:
            # No parseable JSON: most likely jsdom/SDK missing (module load
            # crash) or another startup failure. Surface stderr's first line
            # (never secrets) to aid debugging.
            err_txt = (err or b"").decode("utf-8", errors="replace").strip()
            first_line = err_txt.splitlines()[0] if err_txt else "no output"
            raise CaptchaSolverUnavailable(
                f"captcha solver unavailable: solver exited "
                f"{proc.returncode} without valid JSON "
                f"(install Node.js + jsdom). stderr: {first_line[:200]}"
            )

        if not result.get("ok"):
            raise CaptchaSolverUnavailable(
                f"captcha solve failed: {result.get('error', 'unknown error')}"
            )

        verify_param = result.get("verify_param")
        region = result.get("region") or cfg.region
        if not isinstance(verify_param, str) or not verify_param:
            raise CaptchaSolverUnavailable(
                "captcha solver returned no verify_param"
            )
        return CaptchaToken(verify_param=verify_param, region=str(region))

    @staticmethod
    def _parse_solver_output(
        out: Optional[bytes], returncode: Optional[int]
    ) -> Optional[Dict[str, Any]]:
        """
        Parse the solver's stdout into the result dict.

        The solver prints exactly one JSON line in --json mode, but be lenient:
        scan lines from the end for the first valid JSON object carrying "ok".
        Returns None if nothing parseable is found.
        """
        if not out:
            return None
        text = out.decode("utf-8", errors="replace")
        for line in reversed(text.splitlines()):
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except (ValueError, TypeError):
                continue
            if isinstance(obj, dict) and "ok" in obj:
                return obj
        return None
