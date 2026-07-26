# -*- coding: utf-8 -*-

"""
Admin routes for ZAI Gateway.

Endpoints (all require the proxy API key):
- GET  /admin/accounts                       list accounts with quota/status/circuit
- POST /admin/accounts/refresh               force-refresh quota for all accounts
- POST /admin/accounts/reset-circuit         clear circuit-breaker state (un-stick)
- POST /admin/accounts/{account_id}/refresh  force-refresh one account's quota
- POST /admin/accounts/{account_id}/switch   force the sticky account
- POST /admin/accounts/import                import the local ZCode credentials
- POST /admin/accounts/connect               begin a ZCode OAuth "add account" flow
- GET  /admin/accounts/connect/{flow_id}/status  poll an OAuth flow's status
"""

import hmac
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Security
from fastapi.security import APIKeyHeader
from loguru import logger
from pydantic import BaseModel

from config import PROXY_API_KEY, ZCODE_CREDENTIALS_PATH
from zai.zcode_connect import OAuthFlowLimitError
from zai.zcode_credentials import (
    read_zcode_credentials,
    extract_account_from_credentials,
)


api_key_header = APIKeyHeader(name="Authorization", auto_error=False)


async def verify_api_key(auth_header: str = Security(api_key_header)) -> bool:
    """Validate the admin Authorization header against PROXY_API_KEY."""
    if not auth_header or not hmac.compare_digest(auth_header, f"Bearer {PROXY_API_KEY}"):
        logger.warning("Rejected admin request with invalid API key")
        raise HTTPException(status_code=401, detail="Invalid or missing API Key")
    return True


router = APIRouter(prefix="/admin", dependencies=[Depends(verify_api_key)])


@router.get("/accounts")
async def list_accounts(request: Request):
    """
    List all accounts with quota, status, and circuit-breaker state.

    Secrets (API keys) are masked.
    """
    manager = request.app.state.account_manager
    accounts = manager.list_accounts()
    return {
        "current_account_id": manager.get_current_account_id(),
        "count": len(accounts),
        "accounts": accounts,
    }


@router.post("/accounts/refresh")
async def refresh_quota(request: Request):
    """Force a quota refresh for every account, then return the new snapshot."""
    manager = request.app.state.account_manager
    await manager.refresh_all_quotas()
    logger.info("Admin: forced quota refresh for all accounts")
    return {
        "status": "refreshed",
        "current_account_id": manager.get_current_account_id(),
        "accounts": manager.list_accounts(),
    }


@router.post("/accounts/reset-circuit")
async def reset_circuit(request: Request):
    """
    Clear the circuit-breaker state (failures + cooldown) for ALL accounts.

    Operator un-stick: closes any open/half-open circuit by resetting
    ``failures`` -> 0 and ``last_failure_time`` -> 0 on every account. Quota
    state (per-model / per-account exhaustion + the balance snapshot) is left
    untouched, so a genuinely quota-spent model stays skipped while accounts
    benched only by a bogus cooldown become immediately selectable again.

    Local state edit only -- no upstream calls, no quota spent. Returns a
    summary plus the fresh account snapshot.
    """
    manager = request.app.state.account_manager
    summary = await manager.reset_circuit_breakers()
    logger.info(
        f"Admin: reset circuit breakers "
        f"({summary['accounts_cleared']}/{summary['accounts_total']} cleared)"
    )
    return {
        "status": "circuit-reset",
        "summary": summary,
        "current_account_id": manager.get_current_account_id(),
        "accounts": manager.list_accounts(),
    }


@router.post("/accounts/{account_id}/refresh")
async def refresh_account_quota(request: Request, account_id: str):
    """Force a quota refresh for a single account, returning its new snapshot."""
    manager = request.app.state.account_manager
    snapshot = await manager.refresh_one(account_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail=f"Account not found: {account_id}")
    logger.info(f"Admin: forced quota refresh for {account_id}")
    return {
        "status": "refreshed",
        "current_account_id": manager.get_current_account_id(),
        "account": snapshot,
    }


@router.post("/accounts/{account_id}/switch")
async def switch_account(request: Request, account_id: str):
    """
    Force the sticky account.

    Pass "next" as the id to advance to the next account in priority order.
    """
    manager = request.app.state.account_manager
    target = None if account_id == "next" else account_id

    if target is not None and target not in manager.accounts:
        raise HTTPException(status_code=404, detail=f"Account not found: {account_id}")

    new_current = await manager.force_switch(target)
    if new_current is None:
        raise HTTPException(status_code=503, detail="No accounts configured")

    logger.info(f"Admin: forced switch -> {new_current}")
    return {"status": "switched", "current_account_id": new_current}


# ----------------------------------------------------------------------------
# ZCode account acquisition: import (local creds) + OAuth (browser login)
# ----------------------------------------------------------------------------

class ImportAccount(BaseModel):
    """Optional overrides for importing the local ZCode credentials."""
    path: Optional[str] = None        # override credentials.json path
    account_id: Optional[str] = None  # explicit account id
    priority: Optional[int] = None    # rotation priority


@router.post("/accounts/import")
async def import_zcode_account(request: Request, payload: ImportAccount = None):
    """
    Import the locally logged-in ZCode account from the encrypted credential
    store and register it for rotation.

    Reads the configured ZCode credentials.json (or an overridden path),
    decrypts it, extracts the ZCode JWT + Z.AI access token + user info, and
    adds/updates the account. Raw tokens are never returned.
    """
    payload = payload or ImportAccount()
    manager = request.app.state.account_manager
    cred_path = (payload.path or "").strip() or ZCODE_CREDENTIALS_PATH

    try:
        decrypted = read_zcode_credentials(cred_path)
        acct = extract_account_from_credentials(decrypted)
    except FileNotFoundError:
        # Fixed message: never echo the (possibly attacker-supplied) path, so the
        # endpoint cannot be used as a filesystem-probing oracle.
        raise HTTPException(status_code=404, detail="ZCode credentials not found") from None
    except ValueError:
        # Fixed message: never echo str(e). A JSONDecodeError (ValueError subclass)
        # would otherwise leak the parse position / file contents.
        raise HTTPException(
            status_code=422, detail="Invalid or unreadable ZCode credentials"
        ) from None
    except Exception as e:  # noqa: BLE001
        logger.error(f"ZCode import failed: {type(e).__name__}")
        raise HTTPException(status_code=500, detail="Failed to import ZCode credentials") from e

    user_info = acct["user_info"]
    new_id = await manager.register_zcode_account(
        zcode_jwt=acct["zcode_jwt"],
        account_id=payload.account_id,
        priority=payload.priority,
        email=user_info.get("email", ""),
        name=user_info.get("name", ""),
        user_id=user_info.get("user_id", ""),
        zai_access_token=acct["zai_access_token"],
        source="import",
    )
    logger.info(f"Admin: imported ZCode account {new_id}")
    snapshot = manager.list_accounts()
    account = next((a for a in snapshot if a.get("id") == new_id), None)
    return {"status": "imported", "id": new_id, "account": account}


@router.post("/accounts/connect")
async def connect_zcode_account(request: Request):
    """
    Begin a ZCode OAuth "add account" flow.

    Generates a poll token, calls the ZCode cli/init endpoint, and starts a
    background poller. Returns the ``authorize_url`` for the caller (GUI) to
    open in the user's browser, plus a ``flow_id`` to poll for completion via
    GET /admin/accounts/connect/{flow_id}/status.
    """
    oauth = getattr(request.app.state, "oauth_manager", None)
    if oauth is None:
        raise HTTPException(status_code=503, detail="OAuth manager unavailable")
    try:
        flow = await oauth.start_flow()
    except OAuthFlowLimitError:
        # Too many concurrent flows: ask the caller to retry shortly. Generic
        # message; subclass of RuntimeError so it MUST be caught first.
        logger.warning("OAuth connect rejected: active flow cap reached")
        raise HTTPException(
            status_code=429, detail="Too many active OAuth flows; try again shortly"
        ) from None
    except RuntimeError as e:
        logger.error(f"OAuth connect failed: {e}")
        # Don't reflect the (possibly upstream-derived) error text to the
        # client; the import handler follows the same fixed-message pattern.
        raise HTTPException(status_code=502, detail="OAuth flow failed to start") from e
    # Spread first, then set "started" so the literal is not overwritten by the
    # flow's own ("pending") status key from public_dict().
    return {**flow.public_dict(), "status": "started"}


@router.get("/accounts/connect/{flow_id}/status")
async def connect_status(request: Request, flow_id: str):
    """
    Poll the status of an in-progress ZCode OAuth flow.

    status values: pending | ready | completed | failed | expired | error.
    On ``completed`` the new account id is included.
    """
    oauth = getattr(request.app.state, "oauth_manager", None)
    if oauth is None:
        raise HTTPException(status_code=503, detail="OAuth manager unavailable")
    flow = oauth.get_flow(flow_id)
    if flow is None:
        # Don't echo the attacker-supplied path segment back to the client.
        raise HTTPException(status_code=404, detail="Unknown flow")
    return flow.public_dict()
