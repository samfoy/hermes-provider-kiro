"""Kiro credential discovery, refresh and profile resolution.

Kiro (AWS CodeWhisperer / Q) authenticates with an OIDC **bearer** access token,
not SigV4. The token lives in one of two stores that other Kiro clients keep up
to date:

1. ``~/.local/share/kiro-cli/data.sqlite3``, table ``auth_kv``, key
   ``kirocli:odic:token`` — written by ``kiro-cli``. This is the primary source,
   because the CLI refreshes it in place.
2. ``~/.aws/sso/cache/kiro-auth-token.json`` — written by the Kiro IDE.

Both hold a ``refresh_token``, so an expired access token is recoverable without
any interactive login: POST ``grant_type=refresh_token`` to the standard AWS
OIDC endpoint with the device registration's ``client_id`` / ``client_secret``.

The refreshed token is written **back** to the kiro-cli store, so Hermes and
kiro-cli never fight over a stale token. This mirrors what pi-provider-kiro
does, and it is why a Hermes turn does not invalidate a running kiro-cli session.

Verified live 2026-08-11 against ``us-east-1``: the on-disk token had expired one
hour earlier, the refresh below produced a working token, and
``ListAvailableProfiles`` then returned a usable profile ARN.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ── Endpoints ───────────────────────────────────────────────────────────────
# Kiro serves only two API regions; every SSO region maps onto one of them.
# Mirrors src/endpoints.ts in pi-provider-kiro.
_API_REGION_MAP = {
    "us-west-1": "us-east-1",
    "us-west-2": "us-east-1",
    "us-east-2": "us-east-1",
    "ap-southeast-1": "us-east-1",
    "ap-southeast-2": "us-east-1",
    "ap-northeast-1": "us-east-1",
    "ap-south-1": "us-east-1",
    "eu-west-1": "eu-central-1",
    "eu-west-2": "eu-central-1",
    "eu-west-3": "eu-central-1",
    "eu-north-1": "eu-central-1",
    "eu-south-1": "eu-central-1",
    "eu-south-2": "eu-central-1",
    "eu-central-2": "eu-central-1",
}

DEFAULT_REGION = "us-east-1"

# Refresh this far ahead of the stated expiry, so a long turn cannot start with a
# token that expires mid-stream.
_EXPIRY_SKEW_SECONDS = 5 * 60

_KIRO_CLI_DB = Path.home() / ".local" / "share" / "kiro-cli" / "data.sqlite3"
_SSO_CACHE_DIR = Path.home() / ".aws" / "sso" / "cache"
_IDE_TOKEN_PATH = _SSO_CACHE_DIR / "kiro-auth-token.json"

_TOKEN_KEY = "kirocli:odic:token"
_REGISTRATION_KEY = "kirocli:odic:device-registration"


def resolve_api_region(sso_region: str | None) -> str:
    if not sso_region:
        return DEFAULT_REGION
    return _API_REGION_MAP.get(sso_region, sso_region)


def management_endpoint(region: str) -> str:
    return f"https://management.{region}.kiro.dev"


def runtime_endpoint(region: str) -> str:
    return f"https://runtime.{region}.kiro.dev"


class KiroAuthError(RuntimeError):
    """No usable Kiro credential could be found or refreshed."""


class KiroHttpError(RuntimeError):
    def __init__(self, message: str, status: int, body: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.body = body


@dataclass
class KiroCredentials:
    access_token: str
    refresh_token: str
    expires_at: float  # epoch seconds
    region: str
    client_id: str = ""
    client_secret: str = ""
    profile_arn: str | None = None
    source: str = "kiro-cli"

    @property
    def expired(self) -> bool:
        return time.time() >= self.expires_at - _EXPIRY_SKEW_SECONDS

    @property
    def api_region(self) -> str:
        return resolve_api_region(self.region)


def _parse_expiry(value: Any) -> float:
    """Parse an RFC3339 timestamp. Kiro emits nanosecond precision, which
    ``datetime.fromisoformat`` rejects before Python 3.11, so trim to micros."""
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str) or not value:
        return 0.0
    text = value.strip().replace("Z", "+00:00")
    if "." in text:
        head, _, tail = text.partition(".")
        digits = ""
        rest = ""
        for i, ch in enumerate(tail):
            if ch.isdigit():
                digits += ch
            else:
                rest = tail[i:]
                break
        text = f"{head}.{digits[:6]}{rest}"
    try:
        return datetime.fromisoformat(text).replace(
            tzinfo=datetime.fromisoformat(text).tzinfo or timezone.utc
        ).timestamp()
    except ValueError:
        logger.debug("kiro: unparseable expiry %r", value)
        return 0.0


# ── Store readers ───────────────────────────────────────────────────────────
def _read_kiro_cli_store() -> tuple[dict | None, dict | None]:
    """Return ``(token_row, registration_row)`` from the kiro-cli SQLite store.

    Opened read-only through a URI so a concurrently running kiro-cli is never
    blocked, and so this cannot corrupt the CLI's database.
    """
    if not _KIRO_CLI_DB.exists():
        return None, None
    try:
        conn = sqlite3.connect(f"file:{_KIRO_CLI_DB}?mode=ro", uri=True, timeout=5)
    except sqlite3.Error as exc:
        logger.debug("kiro: cannot open kiro-cli db: %s", exc)
        return None, None
    try:
        out: dict[str, dict | None] = {_TOKEN_KEY: None, _REGISTRATION_KEY: None}
        for key in out:
            row = conn.execute(
                "SELECT value FROM auth_kv WHERE key = ?", (key,)
            ).fetchone()
            if row and row[0]:
                try:
                    out[key] = json.loads(row[0])
                except (TypeError, ValueError):
                    pass
        return out[_TOKEN_KEY], out[_REGISTRATION_KEY]
    except sqlite3.Error as exc:
        logger.debug("kiro: kiro-cli db query failed: %s", exc)
        return None, None
    finally:
        conn.close()


def _from_kiro_cli() -> KiroCredentials | None:
    token, registration = _read_kiro_cli_store()
    if not token or not token.get("access_token"):
        return None
    registration = registration or {}
    return KiroCredentials(
        access_token=token["access_token"],
        refresh_token=token.get("refresh_token", ""),
        expires_at=_parse_expiry(token.get("expires_at")),
        region=token.get("region") or DEFAULT_REGION,
        client_id=registration.get("client_id", ""),
        client_secret=registration.get("client_secret", ""),
        source="kiro-cli",
    )


def _from_kiro_ide() -> KiroCredentials | None:
    """Read the Kiro IDE token, plus the companion OIDC client registration."""
    if not _IDE_TOKEN_PATH.exists():
        return None
    try:
        data = json.loads(_IDE_TOKEN_PATH.read_text())
    except (OSError, ValueError):
        return None
    if not data.get("accessToken"):
        return None

    client_id = client_secret = ""
    client_hash = data.get("clientIdHash")
    if client_hash:
        reg_path = _SSO_CACHE_DIR / f"{client_hash}.json"
        if reg_path.exists():
            try:
                reg = json.loads(reg_path.read_text())
                client_id = reg.get("clientId", "")
                client_secret = reg.get("clientSecret", "")
            except (OSError, ValueError):
                pass

    return KiroCredentials(
        access_token=data["accessToken"],
        refresh_token=data.get("refreshToken", ""),
        expires_at=_parse_expiry(data.get("expiresAt")),
        region=data.get("region") or DEFAULT_REGION,
        client_id=client_id,
        client_secret=client_secret,
        source="kiro-ide",
    )


def _write_back_kiro_cli(creds: KiroCredentials) -> None:
    """Persist a refreshed token into the kiro-cli store.

    Merges into the EXISTING row rather than rewriting it. The row carries
    identity fields that belong to the user's own login — ``start_url``,
    ``oauth_flow``, ``scopes`` — and they differ per account (an AWS Builder ID
    login and an IAM Identity Center login have different start URLs). Rewriting
    the row from a template would overwrite another user's SSO configuration with
    whatever this file hardcoded, so only the token fields are touched.

    Best-effort: a failure here costs only an extra refresh next time, so it must
    never propagate.
    """
    if creds.source != "kiro-cli" or not _KIRO_CLI_DB.exists():
        return

    existing, _ = _read_kiro_cli_store()
    payload = dict(existing) if isinstance(existing, dict) else {}
    payload.update(
        {
            "access_token": creds.access_token,
            "refresh_token": creds.refresh_token,
            "expires_at": datetime.fromtimestamp(creds.expires_at, timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            "region": creds.region,
        }
    )
    try:
        conn = sqlite3.connect(str(_KIRO_CLI_DB), timeout=5)
        try:
            with conn:
                conn.execute(
                    "UPDATE auth_kv SET value = ? WHERE key = ?",
                    (json.dumps(payload), _TOKEN_KEY),
                )
        finally:
            conn.close()
    except sqlite3.Error as exc:
        logger.debug("kiro: token write-back skipped: %s", exc)


# ── Refresh ─────────────────────────────────────────────────────────────────
def _refresh(creds: KiroCredentials) -> KiroCredentials:
    """Exchange the refresh token for a new access token via AWS OIDC."""
    if not (creds.refresh_token and creds.client_id and creds.client_secret):
        raise KiroAuthError(
            "Kiro access token is expired and cannot be refreshed "
            "(missing refresh token or OIDC client registration). "
            "Run: kiro-cli login"
        )
    url = f"https://oidc.{creds.region}.amazonaws.com/token"
    body = json.dumps(
        {
            "clientId": creds.client_id,
            "clientSecret": creds.client_secret,
            "refreshToken": creds.refresh_token,
            "grantType": "refresh_token",
        }
    ).encode()
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        raise KiroAuthError(
            f"Kiro token refresh failed ({exc.code}). Run: kiro-cli login\n{detail}"
        ) from exc
    except urllib.error.URLError as exc:
        raise KiroAuthError(f"Kiro token refresh could not reach AWS OIDC: {exc}") from exc

    access = data.get("accessToken")
    if not access:
        raise KiroAuthError("Kiro token refresh returned no accessToken")

    refreshed = KiroCredentials(
        access_token=access,
        refresh_token=data.get("refreshToken") or creds.refresh_token,
        expires_at=time.time() + float(data.get("expiresIn") or 3600),
        region=creds.region,
        client_id=creds.client_id,
        client_secret=creds.client_secret,
        source=creds.source,
    )
    _write_back_kiro_cli(refreshed)
    logger.info("kiro: refreshed access token via AWS OIDC (%s)", creds.source)
    return refreshed


# ── Public entry point ──────────────────────────────────────────────────────
_lock = threading.Lock()
_cached: KiroCredentials | None = None
_cached_profile_arn: str | None = None


def get_credentials(force_refresh: bool = False) -> KiroCredentials:
    """Return a valid Kiro credential, refreshing and caching as needed.

    Thread-safe: the proxy serves concurrent turns (title generation and
    delegation run alongside a streaming request), and a refresh must happen once
    rather than once per thread.
    """
    global _cached
    with _lock:
        if _cached and not _cached.expired and not force_refresh:
            return _cached

        candidates = [c for c in (_from_kiro_cli(), _from_kiro_ide()) if c]
        if not candidates:
            raise KiroAuthError(
                "No Kiro credentials found. Install and log in with kiro-cli "
                "(`kiro-cli login`), or sign in with the Kiro IDE."
            )

        # A still-valid token needs no network round-trip.
        if not force_refresh:
            for cand in candidates:
                if not cand.expired:
                    _cached = cand
                    return cand

        errors = []
        for cand in candidates:
            try:
                _cached = _refresh(cand)
                return _cached
            except KiroAuthError as exc:
                errors.append(str(exc))

        raise KiroAuthError(
            "Kiro credentials are expired and every refresh attempt failed. "
            "Run: kiro-cli login\n" + "\n".join(errors)
        )


def _management_call(
    creds: KiroCredentials, path: str, params: dict, method: str = "POST"
) -> dict:
    """Call the Kiro management control plane.

    Note the asymmetry, which the service enforces: ``List-Available-Profiles``
    is a POST with a JSON body, while ``List-Available-Models`` is a **GET** with
    query parameters. Sending the models call as a POST returns HTTP 200 with an
    empty catalog rather than an error, so the mistake is silent.
    """
    url = f"{management_endpoint(creds.api_region)}/{path}"
    headers = {
        "Accept": "application/json",
        "Authorization": f"Bearer {creds.access_token}",
    }
    data = None
    if method == "GET":
        query = urllib.parse.urlencode(
            {k: str(v) for k, v in params.items() if v is not None}
        )
        if query:
            url = f"{url}?{query}"
    else:
        headers["Content-Type"] = "application/json"
        data = json.dumps(params).encode()

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        raise KiroHttpError(
            f"Kiro management {path} failed: {exc.code}", exc.code, detail
        ) from exc


def get_profile_arn(force: bool = False) -> str:
    """Resolve the caller's Kiro profile ARN.

    Every runtime request must carry a ``profileArn``. It is stable per account,
    so it is cached for the process. A 403 here usually means the token rotated
    under us, so the caller retries once with a forced credential refresh.
    """
    global _cached_profile_arn
    if _cached_profile_arn and not force:
        return _cached_profile_arn

    creds = get_credentials(force_refresh=force)
    try:
        data = _management_call(creds, "List-Available-Profiles", {}, method="POST")
    except KiroHttpError as exc:
        if exc.status == 403 and not force:
            return get_profile_arn(force=True)
        raise

    for profile in data.get("profiles") or []:
        arn = profile.get("arn")
        if arn:
            _cached_profile_arn = arn
            return arn
    raise KiroAuthError(
        f"Kiro ListAvailableProfiles returned no profile in {creds.api_region}"
    )


def list_catalog_models() -> list[dict]:
    """Live model catalog for this profile. Empty list on failure — the provider
    falls back to its curated list rather than showing the user nothing."""
    try:
        creds = get_credentials()
        arn = get_profile_arn()
        data = _management_call(
            creds,
            "List-Available-Models",
            {"profileArn": arn, "origin": "KIRO_CLI"},
            method="GET",
        )
        return list(data.get("models") or [])
    except (KiroAuthError, KiroHttpError, OSError) as exc:
        logger.debug("kiro: model catalog fetch failed: %s", exc)
        return []


if __name__ == "__main__":  # manual probe
    logging.basicConfig(level=logging.INFO)
    c = get_credentials()
    print(f"source={c.source} region={c.region} api_region={c.api_region}")
    print(f"token={len(c.access_token)} chars  expires_in={c.expires_at - time.time():.0f}s")
    print(f"profileArn={get_profile_arn()}")
    models = list_catalog_models()
    print(f"catalog: {len(models)} models")
    for m in models:
        print("   ", m.get("modelId"), m.get("tokenLimits"))
