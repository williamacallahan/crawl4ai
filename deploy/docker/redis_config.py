"""Redis URL helpers for the Docker API server.

The Docker entrypoint protects the in-container Redis with a password. These
helpers keep every Redis client (the app and optional rate-limit storage) using
the same authenticated URL shape.
"""

import os
from collections.abc import Iterable
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

from redis import asyncio as aioredis
from redis.asyncio.connection import AbstractConnection, Connection, ConnectionPool, SSLConnection
from redis.asyncio.retry import Retry
from redis.backoff import EqualJitterBackoff


def redis_auth_from_config(config: dict) -> tuple[str, str]:
    """Return Redis ACL username/password from config and environment."""
    rc = config.get("redis", {})
    username = os.environ.get("REDIS_USERNAME", rc.get("username", "default")) or "default"
    password = os.environ.get("REDIS_PASSWORD", rc.get("password", "")) or ""
    return str(username), str(password)


def redis_auth_netloc(username: str, password: str) -> str:
    """Build a URL-safe Redis AUTH fragment for redis-py/limits clients.

    Redis 6+ HELLO AUTH requires both username and password when negotiating
    RESP3. Supplying the explicit default ACL username avoids clients issuing an
    unauthenticated HELLO against a password-protected Redis instance.
    """
    if not password:
        return ""
    return f"{quote(username, safe='')}:{quote(password, safe='')}@"


def build_redis_url(config: dict) -> str:
    """Build Redis URL from config fields and environment variables."""
    rc = config.get("redis", {})
    host = os.environ.get("REDIS_HOST", rc.get("host", "localhost"))
    port = os.environ.get("REDIS_PORT", rc.get("port", 6379))
    username, password = redis_auth_from_config(config)
    db = rc.get("db", 0)
    scheme = "rediss" if rc.get("ssl", False) else "redis"
    auth = redis_auth_netloc(username, password)
    return f"{scheme}://{auth}{host}:{port}/{db}"


# Pooled connections idled out by the Swarm overlay raise ConnectionResetError
# on first reuse, which turns /health into a transient 503. health_check_interval
# makes redis-py PING a connection idle longer than this before reusing it, and
# keepalive stops middleboxes from idling the socket out in the first place.
#
# Replacing the singleton Redis task (a redeploy, or Swarm re-placing it after
# its node drops) leaves its VIP refusing, then unresolvable, for about 8.4s
# (2026-10-24). `retry_on_timeout` made redis-py build Retry(retries=1), so
# # every client failed at once; 22 jittered retries wait at least 9.75s and at
# most 19.5s. On a connection idle past health_check_interval redis-py nests
# the health PING's own retry inside each attempt, so a command can take ~39s
# to fail: a caller with a tighter deadline (/health, startup, leases) bounds
# its call with wait_for.
class _ResilientConnectionMixin(AbstractConnection):
    """Treat closing/lost asyncio transports as disconnected so Retry reconnects cleanly."""

    def _transport_closing(self) -> bool:
        writer = self._writer
        if writer is None or writer.is_closing():
            return writer is not None
        transport = getattr(writer, "transport", None)
        return transport is not None and (
            transport.is_closing() or getattr(transport, "_write_ready", True) is None
        )

    @property
    def is_connected(self) -> bool:
        if self._reader is None or self._writer is None:
            return False
        if getattr(self, "_in_disconnect", False):
            return True
        return not self._transport_closing()

    async def disconnect(self, *args: Any, **kwargs: Any) -> None:
        self._last_disconnect_was_closing = self._transport_closing()
        self._in_disconnect = True
        try:
            await super().disconnect(*args, **kwargs)
        finally:
            self._in_disconnect = False

    async def send_packed_command(self, command: Any, check_health: bool = True) -> None:
        self._last_disconnect_was_closing = False
        try:
            await super().send_packed_command(command, check_health=check_health)
        except TypeError as exc:
            if (
                getattr(self, "_last_disconnect_was_closing", False)
                or self._transport_closing()
                or "NoneType" in str(exc)
            ):
                raise aioredis.ConnectionError(f"Redis transport closed during write: {exc}") from exc
            raise


class ResilientAsyncConnection(_ResilientConnectionMixin, Connection):
    pass


class ResilientAsyncSSLConnection(_ResilientConnectionMixin, SSLConnection):
    pass


class ResilientConnectionPool(ConnectionPool):
    def __init__(
        self,
        connection_class: type[AbstractConnection] = ResilientAsyncConnection,
        **kwargs: Any,
    ) -> None:
        if connection_class is Connection:
            connection_class = ResilientAsyncConnection
        elif connection_class is SSLConnection:
            connection_class = ResilientAsyncSSLConnection
        super().__init__(connection_class=connection_class, **kwargs)


RESILIENT_CLIENT_KWARGS = {
    "health_check_interval": 30,
    "socket_keepalive": True,
    "socket_connect_timeout": 2.0,
    "retry": Retry(EqualJitterBackoff(cap=1.0, base=0.05), retries=22),
}


def resilient_redis_from_url(url: str, **overrides: Any) -> aioredis.Redis:
    """Build an async Redis client preserving closing-transport guards for both redis:// and rediss://."""
    kwargs = dict(RESILIENT_CLIENT_KWARGS)
    kwargs.update(overrides)
    single_connection_client = bool(kwargs.pop("single_connection_client", False))
    auto_close_connection_pool = bool(kwargs.pop("auto_close_connection_pool", True))
    pool = ResilientConnectionPool.from_url(url, **kwargs)
    client = aioredis.Redis(
        connection_pool=pool,
        single_connection_client=single_connection_client,
    )
    client.auto_close_connection_pool = auto_close_connection_pool
    return client


def build_rate_limit_storage_uri(config: dict) -> str:
    """Return a rate-limit storage URI that can auth to protected Redis.

    Older/self-managed Docker configs may set rate_limiting.storage_uri to an
    unauthenticated Redis URL such as redis://localhost:6379. Since the Docker
    entrypoint now always protects the in-container Redis with REDIS_PASSWORD,
    SlowAPI/limits would fail before route handlers with Redis HELLO auth errors.
    If the storage URI is Redis-like and has no credentials, reuse the configured
    Redis ACL credentials. Explicit credentials and non-Redis backends are left
    unchanged.
    """
    storage_uri = config.get("rate_limiting", {}).get("storage_uri", "memory://")
    if not isinstance(storage_uri, str):
        return "memory://"
    parsed = urlsplit(storage_uri)
    if parsed.scheme not in {"redis", "rediss", "redis+sentinel"}:
        return storage_uri
    if parsed.username or parsed.password:
        return storage_uri

    username, password = redis_auth_from_config(config)
    if not password:
        return storage_uri

    auth = redis_auth_netloc(username, password)
    return urlunsplit((
        parsed.scheme,
        f"{auth}{parsed.netloc}",
        parsed.path,
        parsed.query,
        parsed.fragment,
    ))
