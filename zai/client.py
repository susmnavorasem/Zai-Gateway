# -*- coding: utf-8 -*-

"""
HTTP client for the Z.AI chat completions API.

Features:
- Dual-endpoint aware: caller supplies the base_url (coding for text,
  general for vision) via the RouteDecision; this client just POSTs to
  {base_url}/chat/completions.
- Retry logic with error classification (FATAL vs RECOVERABLE) using
  account_errors.classify_error.
- Streaming (SSE) support: returns the raw streaming httpx.Response so the
  caller can iterate Server-Sent Events.
- Configurable timeouts (connect / read / streaming read).

Note: account-level failover (switching accounts on RECOVERABLE errors) is
orchestrated by the route handlers + AccountManager. This client retries
transient/network conditions for a SINGLE account/token and surfaces the
upstream response (including non-200) to the caller for classification.
"""

import asyncio
from dataclasses import dataclass
from typing import Any, Dict, Optional

import httpx
from loguru import logger

from config import (
    MAX_RETRIES,
    BASE_RETRY_DELAY,
    CONNECT_TIMEOUT,
    REQUEST_TIMEOUT,
    STREAMING_READ_TIMEOUT,
)


@dataclass
class ZAIResult:
    """
    Outcome of a Z.AI request attempt.

    Attributes:
        response: The httpx.Response (streaming or buffered) when a response
                  was received (any status code). None on pure network failure.
        network_error: Error message if the request failed at the network level
                       after exhausting retries (treated as RECOVERABLE).
    """
    response: Optional[httpx.Response] = None
    network_error: Optional[str] = None


class ZAIClient:
    """
    Thin async HTTP client for Z.AI chat completions with retry.

    Can use a shared httpx.AsyncClient (recommended for non-streaming) or
    create a per-request client (recommended for streaming to avoid connection
    reuse issues).
    """

    def __init__(
        self,
        api_key: str,
        shared_client: Optional[httpx.AsyncClient] = None,
    ):
        """
        Args:
            api_key: Z.AI API key (raw; "Bearer " is added automatically).
            shared_client: Optional shared client for connection pooling. When
                           provided it is NOT closed by close().
        """
        self._api_key = api_key
        self._shared_client = shared_client
        self._owns_client = shared_client is None
        self._client: Optional[httpx.AsyncClient] = shared_client

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept-Language": "en-US,en",
        }

    async def _get_client(self, stream: bool) -> httpx.AsyncClient:
        if self._shared_client is not None:
            return self._shared_client
        if self._client is None or self._client.is_closed:
            read_timeout = STREAMING_READ_TIMEOUT if stream else REQUEST_TIMEOUT
            timeout = httpx.Timeout(
                connect=CONNECT_TIMEOUT,
                read=read_timeout,
                write=CONNECT_TIMEOUT,
                pool=CONNECT_TIMEOUT,
            )
            self._client = httpx.AsyncClient(timeout=timeout, follow_redirects=True)
        return self._client

    async def close(self) -> None:
        """Close the owned client (no-op for shared clients)."""
        if not self._owns_client:
            return
        if self._client and not self._client.is_closed:
            try:
                await self._client.aclose()
            except Exception as e:  # noqa: BLE001 - cleanup must not raise
                logger.warning(f"Error closing Z.AI HTTP client: {e}")

    async def chat_completion(
        self,
        base_url: str,
        payload: Dict[str, Any],
        stream: bool,
    ) -> ZAIResult:
        """
        POST a chat completion to {base_url}/chat/completions with retry.

        Retry policy (single account):
        - 429 / 5xx: exponential backoff and retry up to MAX_RETRIES.
        - Network/timeout errors: exponential backoff and retry.
        - 2xx / other 4xx: returned immediately to the caller for handling.

        For streaming requests the returned response is an open streaming
        response (caller must consume and close it).

        Args:
            base_url: Upstream base (no trailing slash), e.g. coding/general API.
            payload: OpenAI-style chat completion body.
            stream: Whether to request a streaming SSE response.

        Returns:
            ZAIResult with either a response or a network_error.
        """
        url = f"{base_url.rstrip('/')}/chat/completions"
        client = await self._get_client(stream=stream)
        last_network_error: Optional[str] = None
        # Defect G: on retryable status (429/5xx) we must remember the last
        # response for classification AFTER retries are exhausted. A streaming
        # response is closed before retrying, so keeping the (closed) object
        # would hand the route a StreamClosed error when it reads the error body
        # -> the body is lost and the error is misclassified. Buffer the
        # status/headers/body instead and rebuild a fresh buffered response.
        last_status: Optional[int] = None
        last_headers: Optional[httpx.Headers] = None
        last_content: bytes = b""
        last_request: Optional[httpx.Request] = None

        for attempt in range(MAX_RETRIES):
            try:
                if stream:
                    headers = self._headers()
                    # Avoid stale keep-alive connections on streaming.
                    headers["Connection"] = "close"
                    req = client.build_request(
                        "POST", url, json=payload, headers=headers
                    )
                    response = await client.send(req, stream=True)
                else:
                    response = await client.post(
                        url, json=payload, headers=self._headers()
                    )

                # Success or non-retryable status -> return to caller.
                if response.status_code == 200:
                    return ZAIResult(response=response)

                # 429 / 5xx -> backoff + retry, but buffer the body for the
                # exhausted-retry case (defect G) before closing.
                if response.status_code == 429 or 500 <= response.status_code < 600:
                    last_status = response.status_code
                    last_headers = response.headers
                    last_request = response.request
                    try:
                        last_content = await response.aread()
                    except Exception:  # noqa: BLE001 - body read is best-effort
                        last_content = b""
                    # Drain/close streaming response before retrying or exiting.
                    if stream:
                        try:
                            await response.aclose()
                        except Exception:
                            pass
                    # Only back off when another attempt will follow; on the
                    # final attempt skip the sleep and let the loop end so the
                    # buffered response is rebuilt below.
                    if attempt < MAX_RETRIES - 1:
                        delay = BASE_RETRY_DELAY * (2 ** attempt)
                        logger.warning(
                            f"Z.AI HTTP {response.status_code} (attempt "
                            f"{attempt + 1}/{MAX_RETRIES}), retrying in {delay}s"
                        )
                        await asyncio.sleep(delay)
                    continue

                # Other status (4xx etc.) -> return immediately for classification.
                return ZAIResult(response=response)

            except (httpx.TimeoutException, httpx.RequestError) as e:
                last_network_error = f"{type(e).__name__}: {e}"
                if attempt < MAX_RETRIES - 1:
                    delay = BASE_RETRY_DELAY * (2 ** attempt)
                    logger.warning(
                        f"Z.AI network error: {last_network_error} (attempt "
                        f"{attempt + 1}/{MAX_RETRIES}), retrying in {delay}s"
                    )
                    await asyncio.sleep(delay)
                else:
                    logger.error(
                        f"Z.AI network error: {last_network_error} - "
                        f"no more retries"
                    )

        # Retries exhausted: prefer a buffered response (429/5xx) for
        # classification. Rebuild it so the route can read the error body even
        # when the original streaming response was closed (defect G).
        if last_status is not None:
            rebuilt = httpx.Response(
                status_code=last_status,
                headers=last_headers or {},
                content=last_content,
                request=last_request,
            )
            return ZAIResult(response=rebuilt)
        return ZAIResult(network_error=last_network_error or "Unknown network error")

    async def __aenter__(self) -> "ZAIClient":
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()
