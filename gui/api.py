"""HTTP client for the ZAI Gateway admin API.

Endpoints (per spec):
    GET  /admin/accounts                            -> account list + quotas
    POST /admin/accounts/refresh                    -> force quota refresh
    POST /admin/accounts/import                     -> import local ZCode creds
    POST /admin/accounts/connect                    -> begin OAuth "add account"
    GET  /admin/accounts/connect/{flow_id}/status   -> poll an OAuth flow
    GET  /health  (or /healthz)                     -> liveness probe

The client never raises to callers: every method returns a result object so the
GUI thread can render errors instead of crashing. All network work is intended
to run on a worker thread (see workers.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests

from .models import AccountsSnapshot, Config


@dataclass
class ApiResult:
    ok: bool
    data: Any = None
    error: str | None = None
    status_code: int | None = None


class GatewayApiClient:
    def __init__(self, config: Config, timeout: float = 4.0) -> None:
        self._config = config
        self._timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({"Accept": "application/json"})
        self.apply_auth()

    def apply_auth(self) -> None:
        """(Re)apply the admin Authorization header from the current config.

        The backend admin API requires ``Authorization: Bearer <PROXY_API_KEY>``
        (see ``routes/admin.py``); without it every admin call returns 401.
        Call again after the key is entered via the settings dialog.
        """
        key = (self._config.proxy_api_key or "").strip()
        if key:
            self._session.headers["Authorization"] = f"Bearer {key}"
        else:
            self._session.headers.pop("Authorization", None)

    @property
    def has_auth(self) -> bool:
        return bool((self._config.proxy_api_key or "").strip())

    # -- internal ----------------------------------------------------------- #
    def _url(self, path: str) -> str:
        return f"{self._config.base_url}{path}"

    def _request(self, method: str, path: str, **kwargs: Any) -> ApiResult:
        kwargs.setdefault("timeout", self._timeout)
        try:
            resp = self._session.request(method, self._url(path), **kwargs)
        except requests.exceptions.ConnectionError:
            return ApiResult(ok=False, error="connection refused (gateway not reachable)")
        except requests.exceptions.Timeout:
            return ApiResult(ok=False, error="request timed out")
        except requests.exceptions.RequestException as exc:
            return ApiResult(ok=False, error=str(exc))

        # Parse the body once; FastAPI error responses carry {"detail": "..."}.
        try:
            data = resp.json()
        except ValueError:
            data = resp.text

        if resp.status_code >= 400:
            detail = None
            if isinstance(data, dict):
                detail = data.get("detail") or data.get("error") or data.get("message")
            error = f"HTTP {resp.status_code}"
            if detail:
                error = f"{error}: {detail}"
            return ApiResult(
                ok=False,
                data=data,
                error=error,
                status_code=resp.status_code,
            )
        return ApiResult(ok=True, data=data, status_code=resp.status_code)

    # -- public ------------------------------------------------------------- #
    def health(self) -> ApiResult:
        """Try the common liveness paths in order; first reachable wins."""
        last: ApiResult | None = None
        for path in ("/health", "/healthz", "/admin/health", "/"):
            result = self._request("GET", path)
            if result.ok or result.status_code is not None:
                # status_code present => server answered (even a 404 means "up")
                return ApiResult(ok=True, data=result.data, status_code=result.status_code)
            last = result
        return last or ApiResult(ok=False, error="unreachable")

    def get_accounts(self) -> ApiResult:
        result = self._request("GET", "/admin/accounts")
        if not result.ok:
            return result
        snapshot = AccountsSnapshot.from_payload(result.data, source="api")
        return ApiResult(ok=True, data=snapshot, status_code=result.status_code)

    def refresh_quotas(self) -> ApiResult:
        return self._request("POST", "/admin/accounts/refresh")

    # -- account acquisition ----------------------------------------------- #
    def import_account(self) -> ApiResult:
        """Import the locally logged-in ZCode account.

        Backend returns 200 {"status":"imported","id","account":{...}} on
        success; 404 (not logged into ZCode desktop), 422 (no JWT found), or
        500 (decrypt failure) otherwise. An empty body is accepted.
        """
        return self._request("POST", "/admin/accounts/import", json={})

    def connect_start(self) -> ApiResult:
        """Begin a ZCode OAuth flow.

        Returns 200 {"flow_id","status","authorize_url","expires_at",
        "poll_interval_sec",...}. Errors: 502/503.
        """
        return self._request("POST", "/admin/accounts/connect")

    def connect_status(self, flow_id: str) -> ApiResult:
        """Poll the status of an in-progress OAuth flow.

        Returns {"flow_id","status","account_id","email","name","error",...}
        where status in pending|ready|completed|failed|expired|error.
        """
        return self._request("GET", f"/admin/accounts/connect/{flow_id}/status")

    def close(self) -> None:
        try:
            self._session.close()
        except Exception:
            pass
