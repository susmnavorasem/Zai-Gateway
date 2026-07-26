# -*- coding: utf-8 -*-

"""
ZCode CLI OAuth "add account" flow (browser login).

Module named ``zcode_connect`` because it backs the POST /admin/accounts/connect
route. Implements the browser-login flow ZCode CLI tools use to obtain a Coding
Plan JWT (with billing-query permission) WITHOUT importing the local credential
store:

    1. start_flow() -> POST {init} {"provider":"zai"} with
       Authorization: Bearer {poll_token} (poll_token = token_hex(32)).
       Returns {flow_id, authorize_url, expires_at, poll_interval_sec}.
    2. The caller opens authorize_url in the user's browser.
    3. Background poll {poll}/{flow_id} with the same Bearer poll_token.
       status: pending | failed | ready. When ready the payload carries the
       zcode JWT (token), user, and zai.access_token.

This module owns only the network exchange + a background poller that drives the
flow to completion and hands the captured credentials to a callback. It never
logs raw tokens.
"""

import asyncio
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, Optional
from urllib.parse import urlparse

import httpx
from loguru import logger

from config import (
    ZCODE_OAUTH_INIT_URL,
    ZCODE_OAUTH_POLL_BASE,
    ZCODE_OAUTH_MAX_WAIT,
    ZCODE_OAUTH_POLL_INTERVAL,
    ZCODE_OAUTH_MAX_ACTIVE_FLOWS,
    ZCODE_OAUTH_ALLOWED_HOSTS,
    QUOTA_REQUEST_TIMEOUT,
)
from zai.zcode_credentials import normalize_user_info


STATUS_PENDING = "pending"
STATUS_READY = "ready"
STATUS_FAILED = "failed"
STATUS_COMPLETED = "completed"
STATUS_EXPIRED = "expired"
STATUS_ERROR = "error"


class OAuthFlowLimitError(RuntimeError):
    """Raised when the concurrent OAuth flow cap is reached."""


def _is_allowed_authorize_url(url: str) -> bool:
    """
    Validate the upstream-supplied authorize_url before handing it to a browser.

    Requires https and a host in ZCODE_OAUTH_ALLOWED_HOSTS (exact host or a
    subdomain thereof). Defends against a compromised init endpoint redirecting
    the user to an attacker-controlled login page.
    """
    try:
        parsed = urlparse(url)
    except (ValueError, TypeError):
        return False
    if parsed.scheme != "https":
        return False
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    return any(
        host == allowed or host.endswith("." + allowed)
        for allowed in ZCODE_OAUTH_ALLOWED_HOSTS
    )


def _json_or_raise(resp: httpx.Response) -> Dict[str, Any]:
    """
    Parse a response body as JSON, raising RuntimeError (NOT json.JSONDecodeError)
    on a non-JSON body.

    Defect L: ``resp.json()`` raises ``json.JSONDecodeError`` (a ``ValueError``,
    NOT an ``httpx.HTTPError``) when the body is not JSON (e.g. an HTML error
    page from an edge/proxy, or an empty body). The callers' ``except
    httpx.HTTPError`` would let that escape uncaught -> an unhandled 500 whose
    traceback can echo the (potentially sensitive) response body. Wrap the parse
    and surface a clean RuntimeError so the route turns it into a 502; the body
    itself is never included in the error message.
    """
    try:
        data = resp.json()
    except (ValueError, TypeError) as e:
        raise RuntimeError(
            f"OAuth endpoint returned a non-JSON response "
            f"(HTTP {resp.status_code}): {type(e).__name__}"
        ) from e
    if not isinstance(data, dict):
        raise RuntimeError(
            f"OAuth endpoint returned a non-object JSON response "
            f"(HTTP {resp.status_code})"
        )
    return data


@dataclass
class OAuthFlow:
    """Server-side record of an in-progress OAuth flow (no raw tokens stored)."""
    flow_id: str
    poll_token: str
    authorize_url: str
    created_at: float = field(default_factory=time.time)
    expires_at: Optional[float] = None
    poll_interval: float = ZCODE_OAUTH_POLL_INTERVAL
    status: str = STATUS_PENDING
    account_id: Optional[str] = None
    email: str = ""
    name: str = ""
    error: Optional[str] = None
    finished_at: Optional[float] = None

    def public_dict(self) -> Dict[str, Any]:
        """Status payload safe to return to the GUI (no tokens)."""
        return {
            "flow_id": self.flow_id,
            "status": self.status,
            "authorize_url": self.authorize_url,
            "account_id": self.account_id,
            "email": self.email,
            "name": self.name,
            "error": self.error,
            "expires_at": self.expires_at,
            "poll_interval_sec": self.poll_interval,
        }


PersistCallback = Callable[..., Awaitable[str]]


class ZCodeOAuthManager:
    """
    Manages ZCode CLI OAuth flows: init, background polling, and status lookup.

    A single instance is held on app.state. Completed/failed flows are retained
    for a TTL so the GUI can poll their final status.
    """

    def __init__(
        self,
        persist_callback: PersistCallback,
        *,
        shared_client: Optional[httpx.AsyncClient] = None,
        result_ttl: float = 600.0,
    ):
        self._persist = persist_callback
        self._shared_client = shared_client
        self._result_ttl = result_ttl
        self._flows: Dict[str, OAuthFlow] = {}
        self._tasks: Dict[str, asyncio.Task] = {}
        self._lock = asyncio.Lock()

    def _active_flow_count(self) -> int:
        """Count truly-active (not yet finished) flows, pruning finished ones."""
        active = 0
        for f in self._flows.values():
            if f.finished_at is None and f.status in (STATUS_PENDING, STATUS_READY):
                active += 1
        return active

    async def start_flow(self) -> OAuthFlow:
        """
        Begin a new OAuth flow: generate a poll token, call init, and start
        background polling. Returns the created OAuthFlow.

        Raises:
            RuntimeError: if the OAuth init request fails or returns incomplete
                / untrusted data.
            OAuthFlowLimitError: if too many flows are already active.
        """
        # Bound concurrent flows so an admin cannot spawn unbounded pollers.
        # Finished flows linger only for status-polling TTL and don't count.
        async with self._lock:
            if self._active_flow_count() >= ZCODE_OAUTH_MAX_ACTIVE_FLOWS:
                raise OAuthFlowLimitError(
                    "Too many active OAuth flows; try again shortly"
                )

        poll_token = secrets.token_hex(32)
        headers = {
            "Authorization": f"Bearer {poll_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        try:
            data = await self._post_json(
                ZCODE_OAUTH_INIT_URL, {"provider": "zai"}, headers
            )
        except httpx.HTTPError as e:
            raise RuntimeError(f"OAuth init request failed: {type(e).__name__}") from e

        payload = data.get("data", data) if isinstance(data, dict) else {}
        flow_id = payload.get("flow_id")
        authorize_url = payload.get("authorize_url")
        if not flow_id or not authorize_url:
            raise RuntimeError("OAuth init returned incomplete data")

        # Validate the upstream-supplied authorize_url before it is returned to
        # the GUI / opened in a browser. Reject anything that is not https on an
        # allowed Z.AI host (defense against a hijacked init endpoint).
        if not _is_allowed_authorize_url(str(authorize_url)):
            logger.error(
                f"OAuth init returned untrusted authorize_url host for flow {flow_id}"
            )
            raise RuntimeError("OAuth init returned an untrusted authorize_url")

        server_poll_token = payload.get("poll_token") or poll_token
        expires_at = self._coerce_epoch(payload.get("expires_at"))
        poll_interval = self._coerce_float(
            payload.get("poll_interval_sec"), ZCODE_OAUTH_POLL_INTERVAL
        )

        flow = OAuthFlow(
            flow_id=str(flow_id),
            poll_token=str(server_poll_token),
            authorize_url=str(authorize_url),
            expires_at=expires_at,
            poll_interval=max(0.5, poll_interval),
        )
        async with self._lock:
            self._flows[flow.flow_id] = flow
            self._tasks[flow.flow_id] = asyncio.create_task(self._poll_loop(flow))
        logger.info(f"Started ZCode OAuth flow {flow.flow_id}")
        return flow

    def get_flow(self, flow_id: str) -> Optional[OAuthFlow]:
        """Return the flow record (for status polling), or None."""
        return self._flows.get(flow_id)

    async def _poll_loop(self, flow: OAuthFlow) -> None:
        """Background task: poll until ready/failed/expired/timeout."""
        headers = {"Authorization": f"Bearer {flow.poll_token}",
                   "Accept": "application/json"}
        url = f"{ZCODE_OAUTH_POLL_BASE.rstrip('/')}/{flow.flow_id}"
        deadline = flow.expires_at or (time.time() + ZCODE_OAUTH_MAX_WAIT)

        try:
            while True:
                if time.time() > deadline:
                    flow.status = STATUS_EXPIRED
                    flow.error = "OAuth flow expired before completion"
                    flow.finished_at = time.time()
                    logger.info(f"ZCode OAuth flow {flow.flow_id} expired")
                    break

                await asyncio.sleep(flow.poll_interval)

                try:
                    data = await self._get_json(url, headers)
                except httpx.HTTPError as e:
                    logger.debug(
                        f"OAuth poll transient error for {flow.flow_id}: "
                        f"{type(e).__name__}"
                    )
                    continue

                payload = data.get("data", data) if isinstance(data, dict) else {}
                status = str(payload.get("status", STATUS_PENDING)).lower()

                if status == STATUS_PENDING:
                    continue
                if status == STATUS_FAILED:
                    flow.status = STATUS_FAILED
                    flow.error = "OAuth login failed or was denied"
                    flow.finished_at = time.time()
                    logger.info(f"ZCode OAuth flow {flow.flow_id} failed")
                    break
                if status == STATUS_READY:
                    await self._handle_ready(flow, payload)
                    break

                logger.debug(f"OAuth poll unknown status '{status}' for {flow.flow_id}")
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            flow.status = STATUS_ERROR
            flow.error = f"{type(e).__name__}"
            flow.finished_at = time.time()
            logger.error(f"ZCode OAuth flow {flow.flow_id} error: {type(e).__name__}")
        finally:
            self._schedule_cleanup(flow.flow_id)

    async def _handle_ready(self, flow: OAuthFlow, payload: Dict[str, Any]) -> None:
        """Capture credentials from a ready payload and persist the account."""
        zcode_jwt = payload.get("token") or ""
        zai = payload.get("zai") or {}
        zai_access_token = (
            zai.get("access_token") if isinstance(zai, dict) else ""
        ) or ""
        user_info = normalize_user_info(payload.get("user") or {})

        if not zcode_jwt:
            flow.status = STATUS_FAILED
            flow.error = "OAuth ready payload missing token"
            flow.finished_at = time.time()
            return

        try:
            account_id = await self._persist(
                zcode_jwt=zcode_jwt,
                email=user_info.get("email", ""),
                name=user_info.get("name", ""),
                user_id=user_info.get("user_id", ""),
                zai_access_token=zai_access_token,
                source="oauth",
            )
        except Exception as e:  # noqa: BLE001
            flow.status = STATUS_ERROR
            flow.error = f"Failed to persist account: {type(e).__name__}"
            flow.finished_at = time.time()
            logger.error(
                f"OAuth flow {flow.flow_id}: persist failed: {type(e).__name__}"
            )
            return

        flow.status = STATUS_COMPLETED
        flow.account_id = account_id
        flow.email = user_info.get("email", "")
        flow.name = user_info.get("name", "")
        flow.finished_at = time.time()
        logger.info(
            f"ZCode OAuth flow {flow.flow_id} completed -> account {account_id}"
        )

    def _schedule_cleanup(self, flow_id: str) -> None:
        """Remove the flow record + task after the result TTL."""
        async def cleanup():
            await asyncio.sleep(self._result_ttl)
            self._flows.pop(flow_id, None)
            self._tasks.pop(flow_id, None)

        try:
            asyncio.create_task(cleanup())
        except RuntimeError:
            self._flows.pop(flow_id, None)
            self._tasks.pop(flow_id, None)

    async def shutdown(self) -> None:
        """Cancel all in-flight poll tasks (called on app shutdown)."""
        tasks = list(self._tasks.values())
        for t in tasks:
            t.cancel()
        for t in tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self._tasks.clear()

    async def _post_json(
        self, url: str, body: Dict[str, Any], headers: Dict[str, str]
    ) -> Dict[str, Any]:
        if self._shared_client is not None:
            resp = await self._shared_client.post(
                url, json=body, headers=headers, timeout=QUOTA_REQUEST_TIMEOUT
            )
            resp.raise_for_status()
            return _json_or_raise(resp)
        async with httpx.AsyncClient(timeout=QUOTA_REQUEST_TIMEOUT) as client:
            resp = await client.post(url, json=body, headers=headers)
            resp.raise_for_status()
            return _json_or_raise(resp)

    async def _get_json(
        self, url: str, headers: Dict[str, str]
    ) -> Dict[str, Any]:
        if self._shared_client is not None:
            resp = await self._shared_client.get(
                url, headers=headers, timeout=QUOTA_REQUEST_TIMEOUT
            )
            resp.raise_for_status()
            return _json_or_raise(resp)
        async with httpx.AsyncClient(timeout=QUOTA_REQUEST_TIMEOUT) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            return _json_or_raise(resp)

    @staticmethod
    def _coerce_epoch(value: Any) -> Optional[float]:
        """Coerce a server expires_at (epoch seconds or ms) to epoch seconds."""
        if value is None:
            return None
        try:
            v = float(value)
        except (TypeError, ValueError):
            return None
        return v / 1000.0 if v > 1e11 else v

    @staticmethod
    def _coerce_float(value: Any, default: float) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default
