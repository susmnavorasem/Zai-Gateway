# -*- coding: utf-8 -*-

"""
ZCode local credential store (enc:v1 / AES-256-GCM) reader.

ZCode ("Coding Plan") stores its active login state on disk in an encrypted
``credentials.json``. This module decrypts that store so the gateway can import
the currently logged-in ZCode account (its ``zcodejwttoken`` + Z.AI access token
+ user info) into rotation.

Encryption scheme (confirmed against the live ZCode client):
    algorithm : AES-256-GCM
    key       : sha256(secret)
    secret    : env ``ZCODE_CREDENTIAL_SECRET`` if set, otherwise the canonical
                fallback ``"zcode-credential-fallback:{platform}:{homedir}:{username}"``
    format    : ``"enc:v1:" + base64url(iv12) + "." + base64url(tag16) +
                "." + base64url(ciphertext)``  (base64url, no padding)

Plaintext (decrypted) fields of interest:
    zcodejwttoken            -> ZCode JWT used for coding completions + quota
    oauth:zai:access_token   -> Z.AI OAuth access token (JWT)
    oauth:zai:user_info      -> JSON: {user_id, email, name, ...}
    oauth:active_provider    -> e.g. "zai"

SECURITY: this module never logs decrypted token values. Callers must likewise
avoid echoing raw tokens.
"""

import base64
import getpass
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

# Field names inside credentials.json (bound to the active account).
FIELD_JWT = "zcodejwttoken"
FIELD_ACCESS_TOKEN = "oauth:zai:access_token"
FIELD_USER_INFO = "oauth:zai:user_info"
FIELD_ACTIVE_PROVIDER = "oauth:active_provider"

_ENC_PREFIX = "enc:v1:"
_IV_LEN = 12
_TAG_LEN = 16


def _b64url_decode(value: str) -> bytes:
    """Decode an unpadded base64url string."""
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(value + padding)


def _candidate_secrets(env: Optional[Dict[str, str]] = None) -> List[str]:
    """
    Build the ordered list of candidate secrets to try.

    If ``ZCODE_CREDENTIAL_SECRET`` (env or config) is set it is tried first.
    The canonical fallback is ``zcode-credential-fallback:{platform}:{homedir}:
    {username}``. A few username spellings are also tried defensively because
    ``os.getlogin``/``getpass`` can disagree on casing in some contexts.
    """
    env = env if env is not None else dict(os.environ)
    secrets: List[str] = []

    explicit = env.get("ZCODE_CREDENTIAL_SECRET")
    if explicit:
        secrets.append(explicit)

    platform = sys.platform  # e.g. "win32"
    home = os.path.expanduser("~")
    try:
        username = getpass.getuser()
    except Exception:  # noqa: BLE001 - getpass can fail without a tty/env
        username = env.get("USERNAME") or env.get("USER") or "unknown"

    candidates_user = [username]
    if username.lower() != username:
        candidates_user.append(username.lower())

    for user in candidates_user:
        secrets.append(f"zcode-credential-fallback:{platform}:{home}:{user}")

    # De-duplicate, preserving order.
    seen = set()
    ordered: List[str] = []
    for s in secrets:
        if s not in seen:
            seen.add(s)
            ordered.append(s)
    return ordered


def _decrypt_value(value: str, secret: str) -> str:
    """
    Decrypt a single ``enc:v1:`` value with the given secret.

    Non-encrypted plain strings are returned unchanged. Raises on a genuine
    decryption failure (wrong key / corrupt data).
    """
    if not isinstance(value, str) or not value.startswith(_ENC_PREFIX):
        return value
    parts = value[len(_ENC_PREFIX):].split(".")
    if len(parts) != 3:
        raise ValueError("malformed enc:v1 value (expected iv.tag.ciphertext)")
    iv = _b64url_decode(parts[0])
    tag = _b64url_decode(parts[1])
    ciphertext = _b64url_decode(parts[2])
    if len(iv) != _IV_LEN:
        raise ValueError("invalid IV length")
    if len(tag) != _TAG_LEN:
        raise ValueError("invalid auth tag length")
    key = hashlib.sha256(secret.encode("utf-8")).digest()
    aesgcm = AESGCM(key)
    # AESGCM.decrypt expects ciphertext||tag as the data argument.
    return aesgcm.decrypt(iv, ciphertext + tag, None).decode("utf-8")


def decrypt_credentials(
    raw: Dict[str, Any],
    *,
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """
    Decrypt a raw credentials.json mapping into plaintext field -> value.

    Tries each candidate secret until at least one encrypted field decrypts
    cleanly, then decrypts the whole mapping with that secret. Fields that are
    not encrypted are passed through verbatim.

    Args:
        raw: The parsed credentials.json object (field -> enc:v1 string).
        env: Optional environment override (mainly for testing).

    Returns:
        Mapping of field name -> decrypted plaintext.

    Raises:
        ValueError: if no candidate secret can decrypt any encrypted field.
    """
    encrypted_fields = [
        (k, v) for k, v in raw.items()
        if isinstance(v, str) and v.startswith(_ENC_PREFIX)
    ]

    # No encryption at all -> return as-is (everything plaintext).
    if not encrypted_fields:
        return {k: v for k, v in raw.items() if isinstance(v, str)}

    chosen_secret: Optional[str] = None
    for secret in _candidate_secrets(env):
        for _, value in encrypted_fields:
            try:
                _decrypt_value(value, secret)
                chosen_secret = secret
                break
            except Exception:  # noqa: BLE001 - try the next secret/field
                continue
        if chosen_secret is not None:
            break

    if chosen_secret is None:
        raise ValueError(
            "Could not decrypt ZCode credentials with any known secret. "
            "Set ZCODE_CREDENTIAL_SECRET if you use a custom secret."
        )

    out: Dict[str, str] = {}
    for k, v in raw.items():
        if isinstance(v, str):
            try:
                out[k] = _decrypt_value(v, chosen_secret)
            except Exception:  # noqa: BLE001 - keep partial results
                out[k] = v
    return out


def read_zcode_credentials(
    path: str,
    *,
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """
    Read and decrypt the local ZCode credentials.json at ``path``.

    Args:
        path: Path to the credentials.json file.
        env: Optional environment override (mainly for testing).

    Returns:
        Mapping of decrypted field name -> plaintext value.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if decryption fails.
    """
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"ZCode credentials not found: {path}")
    with open(p, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise ValueError("ZCode credentials.json is not a JSON object")
    return decrypt_credentials(raw, env=env)


def parse_user_info(raw_user_info: Optional[str]) -> Dict[str, str]:
    """
    Normalize the decrypted ``oauth:zai:user_info`` JSON into a flat dict.

    Returns a dict with ``user_id``, ``email``, ``name`` (best effort; missing
    values become empty strings). Tolerates a non-JSON / empty input.
    """
    if not raw_user_info:
        return {"user_id": "", "email": "", "name": ""}
    try:
        data = json.loads(raw_user_info)
    except (json.JSONDecodeError, TypeError):
        return {"user_id": "", "email": "", "name": ""}
    if not isinstance(data, dict):
        return {"user_id": "", "email": "", "name": ""}
    return normalize_user_info(data)


def normalize_user_info(user: Dict[str, Any]) -> Dict[str, str]:
    """Map a raw user object (varied key spellings) into {user_id, email, name}."""
    u = user or {}

    def first(*keys: str) -> str:
        for k in keys:
            val = u.get(k)
            if val:
                return str(val)
        return ""

    return {
        "user_id": first("user_id", "userId", "id", "customerNumber", "sub"),
        "email": first("email", "mail"),
        "name": first("name", "username", "nickName", "displayName"),
    }


def extract_account_from_credentials(
    decrypted: Dict[str, str],
) -> Dict[str, Any]:
    """
    Extract the ZCode account credentials from a decrypted credentials mapping.

    Args:
        decrypted: Output of :func:`decrypt_credentials`.

    Returns:
        Dict with keys: ``zcode_jwt`` (required), ``zai_access_token``,
        ``user_info`` (normalized dict), ``active_provider``.

    Raises:
        ValueError: if no ZCode JWT is present.
    """
    zcode_jwt = decrypted.get(FIELD_JWT) or ""
    if not zcode_jwt:
        raise ValueError("No ZCode JWT (zcodejwttoken) found in credentials")
    return {
        "zcode_jwt": zcode_jwt,
        "zai_access_token": decrypted.get(FIELD_ACCESS_TOKEN) or "",
        "user_info": parse_user_info(decrypted.get(FIELD_USER_INFO)),
        "active_provider": decrypted.get(FIELD_ACTIVE_PROVIDER) or "zai",
    }
