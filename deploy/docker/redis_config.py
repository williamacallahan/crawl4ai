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
from redis.exceptions import BusyLoadingError, NoScriptError, ReadOnlyError, ResponseError
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError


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
    ResponseError,
    TimeoutError,
    OSError,
)


_DEMOTION_UNBLOCKED_PREFIX = "force unblock from blocking operation, instance state changed"


def _is_demotion_reply(exc: ResponseError) -> bool:
    if isinstance(exc, ReadOnlyError):
        return True
    # BaseParser.parse_error strips the error code into status_code when registered.
    message = str(exc)
    if exc.status_code == "UNBLOCKED":
        return message.startswith(_DEMOTION_UNBLOCKED_PREFIX)
    return message.startswith(f"UNBLOCKED {_DEMOTION_UNBLOCKED_PREFIX}")


class _ResilientSentinelConnectionMixin(_ResilientConnectionMixin):
    """Mark rejected masters on demotion replies or BusyLoadingError and disconnect."""

    def _mark_master_rejected(self) -> None:
        marker = getattr(self.connection_pool.sentinel_manager, "mark_master_rejected", None)
        if callable(marker):
            marker((self.host, self.port))

    async def read_response(
        self, disable_decoding: bool = False, timeout: float | None = None,
        *, disconnect_on_error: bool = True, push_request: bool | None = False,
    ) -> Any:
        try:
            # Skip SentinelManagedConnection.read_response to catch demotion replies directly.
            return await super(SentinelManagedConnection, self).read_response(
                disable_decoding=disable_decoding, timeout=timeout,
                disconnect_on_error=disconnect_on_error, push_request=push_request,
            )
        except ResponseError as exc:
            # Valkey aborts blocked commands on master->replica demotion with UNBLOCKED
            # (and close_after_reply=1); redis-py 8.0.1 raises generic ResponseError.
            if self.connection_pool.is_master and _is_demotion_reply(exc):
                self._mark_master_rejected()
                await self.disconnect()
                raise aioredis.ConnectionError("The previous master is now a slave") from exc
            raise
        except BusyLoadingError:
            if self.connection_pool.is_master:
                self._mark_master_rejected()
                await self.disconnect()
            raise

    async def send_packed_command(self, command: Any, check_health: bool = True) -> None:
        # redis-py reconnects a retried command to the stored host. Ask Sentinel
        # again instead; the command's own Retry bounds the attempts.
        if not self.is_connected:
            if self._reader is not None:
                await self.disconnect()
            await self._connect_retry()
        await super().send_packed_command(command, check_health=check_health)


class ResilientSentinelConnection(_ResilientSentinelConnectionMixin, SentinelManagedConnection):
    pass


class ResilientSentinelSSLConnection(_ResilientSentinelConnectionMixin, SentinelManagedSSLConnection):
    pass


class FastFailoverSentinel(Sentinel):
    """Sentinel discovery that skips in-progress peers and prefers highest config-epoch."""

    def _active_rejected_masters(self, now: float) -> set[tuple[str, int]]:
        rejected_map: dict[tuple[str, int], float] = self.__dict__.setdefault("_rejected_masters", {})
        for addr in [a for a, deadline in rejected_map.items() if deadline <= now]:
            del rejected_map[addr]
        return set(rejected_map)

    def mark_master_rejected(self, address: tuple[str, int]) -> None:
        """Temporarily deprioritize an address that rejected master traffic."""
        now = time.monotonic()
        self._active_rejected_masters(now)
        ttl = getattr(self, "_rejected_ttl_seconds", _REJECTED_MASTER_TTL_SECONDS)
        self.__dict__["_rejected_masters"][(str(address[0]), int(address[1]))] = now + ttl

    def _pick_candidate(
        self, group: list[tuple[int, int, Any, dict[str, Any]]], force_ip: str | None
    ) -> tuple[int, Any, dict[str, Any]]:
        def _addr_of(state: dict[str, Any]) -> tuple[str, int]:
            return (force_ip if force_ip is not None else str(state["ip"])), int(state["port"])

        max_epoch = max(item[0] for item in group)
        top = [item for item in group if item[0] == max_epoch]
        votes = Counter(_addr_of(state) for _, _, _, state in top)
        rejected = self._active_rejected_masters(time.monotonic())
        _, idx, peer, state = max(
            top, key=lambda item: (_addr_of(item[3]) not in rejected, votes[_addr_of(item[3])], -item[1])
        )
        return idx, peer, state

    async def discover_master(self, service_name: str) -> tuple[str, int]:
        peers = list(self.sentinels)
        results = await asyncio.gather(*(p.sentinel_masters() for p in peers), return_exceptions=True)
        errors: list[str] = []
        settled: list[tuple[int, int, Any, dict[str, Any]]] = []
        in_progress: list[tuple[int, int, Any, dict[str, Any]]] = []
        for idx, (peer, result) in enumerate(zip(peers, results, strict=True)):
            if isinstance(result, _SENTINEL_DISCOVERY_ERRORS):
                errors.append(f"{peer} - {result!r}" + (f": {result}" if str(result) else ""))
                continue
            if isinstance(result, BaseException):
                raise result
            state = result.get(service_name)
            if not state or not self.check_master_state(state, service_name):
                continue
            epoch = int(state.get("config-epoch") or 0)
            flags = {f for f in str(state.get("flags", "")).split(",") if f}
            (in_progress if "failover_in_progress" in flags else settled).append((epoch, idx, peer, state))
        force_ip = getattr(self, "_force_master_ip", None)
        max_settled_epoch = max((item[0] for item in settled), default=-1)
        max_in_progress_epoch = max((item[0] for item in in_progress), default=-1)
        if settled and max_settled_epoch >= max_in_progress_epoch:
            idx, peer, state = self._pick_candidate(settled, force_ip)
            peers[0], peers[idx] = peer, peers[0]
            self.sentinels = peers
            return (force_ip if force_ip is not None else str(state["ip"])), int(state["port"])
        if in_progress:
            idx, peer, state = self._pick_candidate(in_progress, force_ip)
            peers[0], peers[idx] = peer, peers[0]
            self.sentinels = peers
            try:
                reply = await peer.execute_command("SENTINEL", "GET-MASTER-ADDR-BY-NAME", service_name)
            except _SENTINEL_DISCOVERY_ERRORS:
                reply = None
            if isinstance(reply, (list, tuple)) and len(reply) == 2:
                raw_host, raw_port = reply
                host = raw_host.decode("utf-8") if isinstance(raw_host, (bytes, bytearray)) else str(raw_host)
                return (force_ip if force_ip is not None else host), int(raw_port)
            return (force_ip if force_ip is not None else str(state["ip"])), int(state["port"])
        detail = f" : {', '.join(errors)}" if errors else ""
        raise MasterNotFoundError(f"No master found for {service_name!r}{detail}")


class ResilientSentinelConnectionPool(SentinelConnectionPool):
    """Sentinel master pool that drops sockets pointed at a demoted primary."""

    def _is_stale_master_connection(self, connection: AbstractConnection) -> bool:
        if not self.is_master or self.master_address is None or not connection.is_connected:
            return False
        if not isinstance(connection, (SentinelManagedConnection, SentinelManagedSSLConnection)):
            return False
        return (connection.host, connection.port) != self.master_address

    async def ensure_connection(self, connection: AbstractConnection) -> None:
        if self._is_stale_master_connection(connection) or (
            connection.is_connected and connection.should_reconnect()
        ):
            await connection.disconnect()
        await super().ensure_connection(connection)

    async def disconnect_stale_connections(self) -> None:
        if not self.is_master or self.master_address is None:
            return
        claimed: list[AbstractConnection] = []
        async with self._lock:
            for conn in self._in_use_connections:
                if self._is_stale_master_connection(conn):
                    conn.mark_for_reconnect()
            kept: list[AbstractConnection] = []
            for conn in self._available_connections:
                if self._is_stale_master_connection(conn):
                    conn.mark_for_reconnect()
                    self._in_use_connections.add(conn)
                    claimed.append(conn)
                else:
                    kept.append(conn)
            self._available_connections = kept
        if not claimed:
            return
        try:
            await asyncio.gather(*(c.disconnect() for c in claimed), return_exceptions=True)
        finally:
            async with self._lock:
                for conn in claimed:
                    self._in_use_connections.discard(conn)
                    self._available_connections.append(conn)

    async def get_master_address(self) -> tuple[str, int]:
        master_address = await self.sentinel_manager.discover_master(self.service_name)
        if self.is_master and self.master_address != master_address:
            self.master_address = master_address
            await self.disconnect_stale_connections()
        return master_address

    async def release(self, connection: AbstractConnection) -> None:
        if self._is_stale_master_connection(connection):
            connection.mark_for_reconnect()
        if connection.should_reconnect():
            await connection.disconnect()
        await super().release(connection)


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

    sentinel = FastFailoverSentinel(endpoints, sentinel_kwargs=sentinel_kwargs)
    conn_cls = ResilientSentinelSSLConnection if ssl_enabled else ResilientSentinelConnection
    master_kwargs: dict[str, Any] = {**kwargs, "db": db}
    if password:
        master_kwargs["password"] = password
        master_kwargs["username"] = username
    pool = ResilientSentinelConnectionPool(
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
