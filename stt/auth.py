"""Signed, short-lived access tokens for the STT service (HMAC-SHA256, stdlib only).

A token binds a client id, a scope, a server-issued stream id and an expiry. The BFF (or an
operator) mints it; the service only verifies. Verification fails closed: no secret, bad
signature, wrong scope or an expired token all raise AuthError.

    STT_AUTH_SECRET=... python -m stt.auth issue --client alice [--scope stream|diag] [--ttl 300]
"""

import argparse
import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass

MIN_SECRET_CHARS = 32
STREAM, DIAG = "stream", "diag"
_VERSION = "v1"


class AuthError(Exception):
    pass


@dataclass(frozen=True)
class Claims:
    client: str
    scope: str
    stream_id: str
    expires_at: float


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(secret: str, signed: str) -> str:
    return _b64(hmac.new(secret.encode(), signed.encode(), hashlib.sha256).digest())


def _check_secret(secret: str | None) -> str:
    if not secret or len(secret) < MIN_SECRET_CHARS:
        raise AuthError(f"auth secret must be at least {MIN_SECRET_CHARS} characters")
    return secret


def issue_token(
    secret: str | None,
    client: str,
    scope: str = STREAM,
    ttl_s: float = 300,
    now: float | None = None,
) -> str:
    _check_secret(secret)
    issued = time.time() if now is None else now
    payload = {
        "sub": client,
        "scp": scope,
        "sid": secrets.token_urlsafe(9),  # the stream id: chosen here, never by the connecting peer
        "exp": issued + ttl_s,
    }
    body = _b64(json.dumps(payload, separators=(",", ":")).encode())
    return f"{_VERSION}.{body}.{_sign(secret, f'{_VERSION}.{body}')}"  # type: ignore[arg-type]


def verify_token(
    secret: str | None, token: str | None, scope: str, now: float | None = None
) -> Claims:
    _check_secret(secret)
    parts = (token or "").split(".")
    if len(parts) != 3 or parts[0] != _VERSION:
        raise AuthError("malformed token")
    version, body, sig = parts
    if not hmac.compare_digest(sig, _sign(secret, f"{version}.{body}")):  # type: ignore[arg-type]
        raise AuthError("bad signature")
    try:
        p = json.loads(_unb64(body))
        claims = Claims(str(p["sub"]), str(p["scp"]), str(p["sid"]), float(p["exp"]))
    except (ValueError, KeyError, TypeError) as e:
        raise AuthError("malformed payload") from e
    if claims.expires_at <= (time.time() if now is None else now):
        raise AuthError("token expired")
    if claims.scope != scope:
        raise AuthError("wrong scope")
    return claims


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m stt.auth")
    sub = p.add_subparsers(dest="cmd", required=True)
    issue = sub.add_parser("issue", help="print a token (secret from STT_AUTH_SECRET)")
    issue.add_argument("--client", required=True)
    issue.add_argument("--scope", choices=[STREAM, DIAG], default=STREAM)
    issue.add_argument("--ttl", type=float, default=300, help="seconds")
    a = p.parse_args()
    print(issue_token(os.environ.get("STT_AUTH_SECRET"), a.client, a.scope, a.ttl))


if __name__ == "__main__":
    main()
