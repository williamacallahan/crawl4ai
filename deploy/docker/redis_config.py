"""Redis URL helpers for the Docker API server.

The Docker entrypoint protects the in-container Redis with a password. These
helpers keep every Redis client (the app and optional rate-limit storage) using
the same authenticated URL shape.
"""

import asyncio
import hashlib
import os
import time
from collections import Counter
from collections.abc import Iterable
from functools import lru_cache
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

from redis import asyncio as aioredis
from redis.asyncio.connection import AbstractConnection, Connection, ConnectionPool, SSLConnection
from redis.asyncio.retry import Retry
from redis.asyncio.sentinel import (
    MasterNotFoundError,
    Sentinel,
    SentinelConnectionPool,
    SentinelManagedConnection,
    SentinelManagedSSLConnection,
)
from redis.backoff import EqualJitterBackoff
from redis.exceptions import (
    BusyLoadingError,
    ConnectionError as RedisConnectionError,
    NoScriptError,
    ReadOnlyError,
    TimeoutError as RedisTimeoutError,
)


@lru_cache(maxsize=256)
def _lua_script_sha(script: str) -> str:
    return hashlib.sha1(script.encode("utf-8"), usedforsecurity=False).hexdigest()


async def run_lua_script(
    redis_client: Any, script: str, numkeys: int, *keys_and_args: Any
) -> Any:
    """Execute a Lua script via cached EVALSHA, falling back to EVAL once on NoScriptError."""
    sha = _lua_script_sha(script)
    try:
        return await redis_client.evalsha(sha, numkeys, *keys_and_args)
    except NoScriptError:
        return await redis_client.eval(script, numkeys, *keys_and_args)


def redis_db_from_config(config: dict) -> int:
    """Return Redis database index from REDIS_DB environment variable or config."""
    raw = os.environ.get("REDIS_DB")
    if raw is not None and raw != "":
        if raw != raw.strip():
            raise ValueError(f"REDIS_DB must be a nonnegative integer; got {raw!r}")
        try:
            db = int(raw)
        except ValueError as exc:
            raise ValueError(f"REDIS_DB must be a nonnegative integer; got {raw!r}") from exc
    else:
        db = int(config.get("redis", {}).get("db", 0))
    if db < 0:
        raise ValueError(f"REDIS_DB must be a nonnegative integer; got {db}")
    return db


def parse_host_port(raw_endpoint: str, *, context: str = "endpoint") -> tuple[str, int]:
    """Parse a host:port or [ipv6]:port endpoint string."""
    item = raw_endpoint.strip()
    if item.startswith("["):
        host, sep, rest = item[1:].partition("]")
        if not sep or not rest.startswith(":"):
            raise ValueError(f"Invalid {context} {item!r}: expected [host]:port")
        port_text = rest[1:]
    else:
        host, sep, port_text = item.rpartition(":")
        if not sep:
            raise ValueError(f"Invalid {context} {item!r}: expected host:port")
    host = host.strip()
    if not host or any(ch.isspace() for ch in host):
        raise ValueError(f"Invalid {context} host in {item!r}")
    try:
        port = int(port_text)
    except ValueError as exc:
        raise ValueError(f"Invalid {context} port in {item!r}") from exc
    if not (1 <= port <= 65535):
        raise ValueError(f"{context} port out of range in {item!r}")
    return host, port


def parse_sentinel_endpoints(raw: str) -> list[tuple[str, int]]:
    """Parse comma-separated host:port (or [ipv6]:port) Sentinel endpoints."""
    endpoints: list[tuple[str, int]] = []
    for entry in raw.split(","):
        item = entry.strip()
        if not item:
            continue
        endpoints.append(parse_host_port(item, context="Sentinel endpoint"))
    if not endpoints:
        raise ValueError("REDIS_SENTINELS must contain at least one host:port endpoint")
    return endpoints


def redis_sentinel_from_config(config: dict) -> tuple[list[tuple[str, int]], str, str, str] | None:
    """Return (endpoints, master_name, sentinel_username, sentinel_password) when Sentinel is configured."""
    rc = config.get("redis", {})
    raw_sentinels = os.environ.get("REDIS_SENTINELS", rc.get("sentinels", "")) or ""
    master_name = (os.environ.get("REDIS_SENTINEL_MASTER", rc.get("sentinel_master", "")) or "").strip()
    if isinstance(raw_sentinels, (list, tuple)):
        raw_sentinels = ",".join(str(item) for item in raw_sentinels)
    raw_sentinels = str(raw_sentinels).strip()
    if not raw_sentinels and not master_name:
        return None
    if not raw_sentinels or not master_name:
        raise ValueError("REDIS_SENTINELS and REDIS_SENTINEL_MASTER must be set together")
    endpoints = parse_sentinel_endpoints(raw_sentinels)
    sentinel_username = os.environ.get("REDIS_SENTINEL_USERNAME", rc.get("sentinel_username", "")) or ""
    if "REDIS_SENTINEL_PASSWORD" in os.environ:
        sentinel_password = os.environ.get("REDIS_SENTINEL_PASSWORD") or ""
    elif rc.get("sentinel_password") is not None:
        sentinel_password = str(rc.get("sentinel_password"))
    else:
        _, sentinel_password = redis_auth_from_config(config)
    return endpoints, master_name, str(sentinel_username), str(sentinel_password)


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
    db = redis_db_from_config(config)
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


_REJECTED_MASTER_TTL_SECONDS = 60.0
_SENTINEL_DISCOVERY_ERRORS = (
    RedisConnectionError,
    RedisTimeoutError,
    ConnectionError,
    TimeoutError,
)


class QuorumSentinel(Sentinel):
    """Query all Sentinels concurrently and pick the highest config-epoch master.

    redis-py's Sentinel.discover_master short-circuits on self.sentinels[0]
    without comparing config-epoch across Sentinels, so one lagging Sentinel
    can keep reconnects pinned to a demoted or reloading master during failover.
    """

    def __init__(
        self,
        *args: Any,
        rejected_ttl_seconds: float = _REJECTED_MASTER_TTL_SECONDS,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._rejected_ttl_seconds = rejected_ttl_seconds
        self._rejected_masters: dict[tuple[str, int], float] = {}

    def _active_rejected_masters(self, now: float) -> set[tuple[str, int]]:
        expired = [addr for addr, deadline in self._rejected_masters.items() if deadline <= now]
        for addr in expired:
            del self._rejected_masters[addr]
        return set(self._rejected_masters)

    def mark_master_rejected(self, address: tuple[str, int]) -> None:
        """Temporarily deprioritize an address that rejected master traffic."""
        now = time.monotonic()
        self._active_rejected_masters(now)
        self._rejected_masters[(str(address[0]), int(address[1]))] = (
            now + self._rejected_ttl_seconds
        )

    async def discover_master(self, service_name: str) -> tuple[str, int]:
        responses = await asyncio.gather(
            *(sentinel.sentinel_masters() for sentinel in self.sentinels),
            return_exceptions=True,
        )
        candidates: list[tuple[tuple[str, int], int]] = []
        collected_errors: list[str] = []
        for sentinel, result in zip(self.sentinels, responses, strict=True):
            if isinstance(result, _SENTINEL_DISCOVERY_ERRORS):
                collected_errors.append(f"{sentinel} - {result!r}")
                continue
            if isinstance(result, BaseException):
                raise result
            state = result.get(service_name)
            if state and self.check_master_state(state, service_name):
                ip = self._force_master_ip if self._force_master_ip is not None else str(state["ip"])
                candidates.append(((ip, int(state["port"])), int(state.get("config-epoch") or 0)))

        if not candidates:
            error_info = f" : {', '.join(collected_errors)}" if collected_errors else ""
            raise MasterNotFoundError(f"No master found for {service_name!r}{error_info}")

        max_epoch = max(epoch for _addr, epoch in candidates)
        votes = Counter(addr for addr, epoch in candidates if epoch == max_epoch)
        rejected = self._active_rejected_masters(time.monotonic())
        return max(votes.items(), key=lambda item: (item[0] not in rejected, item[1]))[0]


class _ResilientSentinelConnectionMixin(_ResilientConnectionMixin):
    """Record rejected masters on ReadOnlyError/BusyLoadingError and disconnect."""

    def _mark_master_rejected(self) -> None:
        marker = getattr(self.connection_pool.sentinel_manager, "mark_master_rejected", None)
        if callable(marker):
            marker((self.host, self.port))

    async def read_response(
        self,
        disable_decoding: bool = False,
        timeout: float | None = None,
        *,
        disconnect_on_error: bool = True,
        push_request: bool | None = False,
    ) -> Any:
        try:
            # Bypass SentinelManagedConnection.read_response so ReadOnlyError is
            # handled directly before it is rewritten to ConnectionError.
            return await super(SentinelManagedConnection, self).read_response(
                disable_decoding=disable_decoding,
                timeout=timeout,
                disconnect_on_error=disconnect_on_error,
                push_request=push_request,
            )
        except ReadOnlyError as exc:
            if self.connection_pool.is_master:
                self._mark_master_rejected()
                await self.disconnect()
                raise aioredis.ConnectionError("The previous master is now a slave") from exc
            raise
        except BusyLoadingError:
            if self.connection_pool.is_master:
                self._mark_master_rejected()
                await self.disconnect()
            raise


class ResilientSentinelConnection(_ResilientSentinelConnectionMixin, SentinelManagedConnection):
    pass


class ResilientSentinelSSLConnection(_ResilientSentinelConnectionMixin, SentinelManagedSSLConnection):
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


def resilient_redis_from_config(config: dict, **overrides: Any) -> aioredis.Redis:
    """Build an async Redis client from config/env, supporting both Sentinel and standalone URLs."""
    sentinel_cfg = redis_sentinel_from_config(config)
    if sentinel_cfg is None:
        return resilient_redis_from_url(build_redis_url(config), **overrides)

    endpoints, master_name, sentinel_username, sentinel_password = sentinel_cfg
    rc = config.get("redis", {})
    username, password = redis_auth_from_config(config)
    db = redis_db_from_config(config)
    ssl_enabled = bool(rc.get("ssl", False))

    kwargs = dict(RESILIENT_CLIENT_KWARGS)
    kwargs.update(overrides)
    single_connection_client = bool(kwargs.pop("single_connection_client", False))
    auto_close_connection_pool = bool(kwargs.pop("auto_close_connection_pool", True))
    kwargs.pop("ssl", None)

    sentinel_kwargs: dict[str, Any] = {
        "socket_connect_timeout": kwargs.get("socket_connect_timeout", 2.0),
        "socket_timeout": 2.0,
    }
    if ssl_enabled:
        sentinel_kwargs["ssl"] = True
    if sentinel_password:
        sentinel_kwargs["password"] = sentinel_password
    if sentinel_username:
        sentinel_kwargs["username"] = sentinel_username

    sentinel = QuorumSentinel(endpoints, sentinel_kwargs=sentinel_kwargs)
    conn_cls = ResilientSentinelSSLConnection if ssl_enabled else ResilientSentinelConnection
    master_kwargs: dict[str, Any] = {**kwargs, "db": db}
    if password:
        master_kwargs["password"] = password
        master_kwargs["username"] = username
    pool = SentinelConnectionPool(
        master_name,
        sentinel,
        is_master=True,
        connection_class=conn_cls,
        **master_kwargs,
    )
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
