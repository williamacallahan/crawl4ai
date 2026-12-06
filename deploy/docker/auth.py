"""
Authentication primitives for the Crawl4AI Docker server.

This module is PyJWT-only. The previous dual dependency on the GehirnInc `jwt`
package *and* `PyJWT` (both install a top-level `jwt` module) meant the meaning
of `import jwt` depended on install order, and the security tests could exercise
a different code path than production. We now depend on PyJWT exclusively.

Auth is decided in one place: the AuthGateMiddleware (auth_gate.py), which runs
as the outermost ASGI layer and fails closed. The helpers here are what that
gate (and the /token endpoint) call:

  * create_access_token  - mint an HS256 JWT carrying a scope claim
  * decode_token         - verify an HS256 JWT (algorithms passed as a LIST,
                           which kills the substring-match bug and rejects
                           alg:none / other algorithms)
  * parse_api_tokens     - split the comma-separated static operator token list
  * matches_any_token    - timing-safe membership test against that list
  * resolve_secret_key   - fail fast when a real secret is required but missing
"""

import functools
import hmac
import logging
import os
import re
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import HTTPException, Request
from pydantic import BaseModel, EmailStr

ACCESS_TOKEN_EXPIRE_MINUTES = 60
ALGORITHM = "HS256"
_ALGORITHMS = [ALGORITHM]  # a LIST on purpose: no substring matching, no alg:none

_WEAK_SECRETS = {"mysecret", "secret", "password", "changeme", "test", "12345678"}
_MIN_SECRET_LEN = 32

def resolve_secret_key(*, required: bool) -> str:
    """Resolve and validate SECRET_KEY.

    required=True  -> fail fast (RuntimeError) if unset/weak/short. Used when a
                      real auth deployment is in effect; an ephemeral key would
                      silently invalidate every issued token on restart.
    required=False -> return an empty value when unset. Credential creation and
                      lifecycle remain exclusively operator-owned.
    """
    key = os.environ.get("SECRET_KEY", "")
    if key:
        if key.lower() in _WEAK_SECRETS:
            raise RuntimeError(
                "FATAL: SECRET_KEY is a known weak value; provide an existing "
                "operator-managed signing key"
            )
        if len(key) < _MIN_SECRET_LEN:
            raise RuntimeError(
                f"FATAL: SECRET_KEY must be at least {_MIN_SECRET_LEN} characters. "
                "Provide an existing operator-managed signing key."
            )
        return key

    if required:
        raise RuntimeError(
            "FATAL: JWT authentication requires an existing operator-managed "
            "SECRET_KEY"
        )
    return ""


# Compatibility snapshot for callers that inspect the module. Signing and
# verification resolve the live operator-owned value at the operation boundary.
SECRET_KEY = resolve_secret_key(required=False)


def create_access_token(
    data: dict,
    *,
    scope: str = "data",
    expires_delta: timedelta | None = None,
) -> str:
    """Mint an HS256 JWT. `scope` is "data" (normal) or "admin"."""
    to_encode = dict(data)
    to_encode["scope"] = scope
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    to_encode["exp"] = expire
    return jwt.encode(
        to_encode,
        resolve_secret_key(required=True),
        algorithm=ALGORITHM,
    )


def decode_token(token: str) -> dict:
    """Verify an HS256 JWT and return its claims.

    Raises jwt.InvalidTokenError (incl. ExpiredSignatureError) on any failure.
    `algorithms` is a list, so alg:none and every non-HS256 algorithm are
    rejected outright.
    """
    return jwt.decode(
        token,
        resolve_secret_key(required=True),
        algorithms=_ALGORITHMS,
    )


@functools.cache
def parse_api_tokens(raw: str) -> tuple[str, ...]:
    """Split the static operator token setting into its accepted entries.

    A comma-separated list lets an operator rotate the credential by accepting
    the old and new value in parallel. Cached per distinct value, so the list is
    parsed once at startup rather than on every request.
    """
    return tuple(entry for entry in (part.strip() for part in raw.split(",")) if entry)


def configured_api_tokens(configured: object) -> tuple[str, ...]:
    """Resolve the effective static token list from environment and config.

    The environment value wins so a container override can rotate the credential
    without editing config.yml; otherwise the configured value applies.
    """
    if configured and not isinstance(configured, str):
        raise RuntimeError("security.api_token must be a string")
    fallback = configured if isinstance(configured, str) else ""
    return parse_api_tokens(os.environ.get("CRAWL4AI_API_TOKEN", "") or fallback)


def matches_any_token(presented: str, accepted: tuple[str, ...]) -> bool:
    """Timing-safe membership test.

    Every entry is compared with no early exit, so response time does not reveal
    which entry matched or how many are configured ahead of it.
    """
    presented_bytes = presented.encode("utf-8")
    matched = False
    for entry in accepted:
        matched |= hmac.compare_digest(presented_bytes, entry.encode("utf-8"))
    return matched


# Token entries that are public masking artifacts, never credentials. They
# appear when an operator pastes a masked or redacted value (for example from a
# UI that hides the real secret) or leaves a template placeholder in place. None
# is secret, so an admin gate that accepts one is shipping a known password; the
# startup guard refuses to run when any entry matches.
_MASKING_WORDS = frozenset(
    {
        "[redacted]",
        "<redacted>",
        "redacted",
        "[masked]",
        "<masked>",
        "masked",
        "***redacted***",
        "changeme",
        "change-me",
        "change_me",
        "placeholder",
        "your-token-here",
        "your_token_here",
        "your-token",
        "your_token",
        "replace-me",
        "replace_me",
        "dummy",
        "dummy-token",
        "example",
        "example-token",
    }
)
# A whole entry made only of mask punctuation (asterisks, bullets, ellipsis
# dots) or x's, such as "***", "••••••", "…", or "xxxxxxxx".
_MASKING_SHAPE = re.compile(r"\*+|[•·…]+|x+|\.{3,}", re.IGNORECASE)


def is_masking_placeholder(entry: str) -> bool:
    """True when a token entry is a public mask rather than a credential."""
    value = entry.strip()
    if not value:
        return False
    return value.lower() in _MASKING_WORDS or bool(_MASKING_SHAPE.fullmatch(value))


def refuse_masking_api_tokens(api_tokens: tuple[str, ...]) -> None:
    """Abort startup when any effective token entry is a masking placeholder.

    Logs only the entry's position and the list length, never its text, so a
    real credential that happened to match is not leaked. Raises SystemExit so
    both the container entrypoint and the ASGI lifespan stop before serving.
    """
    for position, entry in enumerate(api_tokens, start=1):
        if is_masking_placeholder(entry):
            logging.getLogger("crawl4ai.security").critical(
                "Refusing to start: static API token entry %d of %d is a masking "
                "placeholder, not a real credential. A masked or redacted value "
                "is guessable; set the operator credential to its actual secret.",
                position,
                len(api_tokens),
            )
            raise SystemExit(1)


def get_principal(request: Request) -> dict | None:
    """The principal the AuthGateMiddleware already validated (or None)."""
    return getattr(request.state, "principal", None)


def get_token_dependency(config: dict):
    """Backward-compatible dependency factory.

    Auth enforcement now lives in the AuthGateMiddleware (the outermost ASGI
    layer); by the time any route dependency runs, the request was already
    authenticated by the gate or rejected with 401. This dependency simply
    surfaces the validated principal to handlers that declared `_td`.
    """

    def _principal(request: Request) -> dict | None:
        return get_principal(request)

    return _principal


def require_admin(request: Request) -> dict:
    """Dependency: require an admin-scope principal (destructive actions)."""
    principal = get_principal(request)
    if not principal or principal.get("scope") != "admin":
        raise HTTPException(status_code=403, detail="Admin scope required")
    return principal


class TokenRequest(BaseModel):
    email: EmailStr
    api_token: str | None = None
