"""Boundary tests for ResilientConnectionPool, SSL wiring, and transport-close recovery."""

from __future__ import annotations

import asyncio
import os
import sys

import pytest
from redis import asyncio as aioredis

DOCKER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if DOCKER_DIR not in sys.path:
    sys.path.insert(0, DOCKER_DIR)

from redis.asyncio.sentinel import MasterNotFoundError, SentinelConnectionPool, SentinelManagedConnection
from redis.exceptions import BusyLoadingError, NoScriptError, ReadOnlyError, ResponseError
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from redis_config import (  # noqa: E402
    FastFailoverSentinel,
    ResilientAsyncConnection,
    ResilientAsyncSSLConnection,
    ResilientConnectionPool,
    ResilientSentinelConnection,
    ResilientSentinelConnectionPool,
    ResilientSentinelSSLConnection,
    build_redis_url,
    parse_sentinel_endpoints,
    redis_db_from_config,
    redis_sentinel_from_config,
    resilient_redis_from_config,
    resilient_redis_from_url,
    run_lua_script,
)


class _BrokenTransportWriter:
    """Writer stub whose transport has already cleared _write_ready on close."""

    def __init__(self, *, closing: bool = True) -> None:
        self._closing = closing
        self.closed = False
        self.waited = False

    def is_closing(self) -> bool:
        return self._closing

    def writelines(self, _lines: object) -> None:
        raise TypeError("'NoneType' object is not callable")

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        self.waited = True


@pytest.mark.asyncio
@pytest.mark.parametrize("socket_timeout", [5, None])
async def test_closing_transport_converts_type_error_and_disconnect_clears_handles(
    socket_timeout: int | None,
) -> None:
    """Closing transports convert TypeError -> ConnectionError (any timeout) and still close."""
    server = await asyncio.start_server(lambda _r, w: w.close(), "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        conn = ResilientAsyncConnection(
            host="127.0.0.1", port=port, socket_timeout=socket_timeout
        )
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        conn._reader = reader
        conn._writer = writer
        assert conn.is_connected is True

        # Reproduce Python 3.12 closed transport state where _writer still exists.
        writer.close()
        await writer.wait_closed()
        assert conn.is_connected is False

        # disconnect() must still close and clear handles rather than returning early.
        await conn.disconnect()
        assert conn._reader is None
        assert conn._writer is None

        # Simulate mid-write TypeError when transport closes after health check.
        stub_writer = _BrokenTransportWriter(closing=False)
        conn._reader = asyncio.StreamReader()
        conn._writer = stub_writer  # type: ignore[assignment]

        async def noop_health() -> None:
            stub_writer._closing = True

        conn.check_health = noop_health  # type: ignore[method-assign]
        with pytest.raises(aioredis.ConnectionError, match="Redis transport closed during write"):
            await conn.send_packed_command([b"*1\r\n$4\r\nPING\r\n"], check_health=True)
        assert stub_writer.closed is True
        assert conn._writer is None
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_healthy_transport_does_not_mask_unrelated_type_error() -> None:
    conn = ResilientAsyncConnection(host="127.0.0.1", port=6379, socket_timeout=None)

    class _OpenBadWriter:
        def is_closing(self) -> bool:
            return False

        def writelines(self, _lines: object) -> None:
            raise TypeError("unexpected non-bytes command payload")

        async def drain(self) -> None:
            return None

        def close(self) -> None:
            pass

    conn._reader = asyncio.StreamReader()
    conn._writer = _OpenBadWriter()  # type: ignore[assignment]
    with pytest.raises(TypeError, match="unexpected non-bytes command payload"):
        await conn.send_packed_command([object()], check_health=False)  # type: ignore[list-item]


@pytest.mark.asyncio
async def test_resilient_redis_from_url_wiring_and_aclose() -> None:
    plain = resilient_redis_from_url("redis://127.0.0.1:6379/0")
    assert isinstance(plain.connection_pool, ResilientConnectionPool)
    assert plain.connection_pool.connection_class is ResilientAsyncConnection
    assert plain.auto_close_connection_pool is True

    tls = resilient_redis_from_url("rediss://127.0.0.1:6380/0", health_check_interval=0.1)
    assert isinstance(tls.connection_pool, ResilientConnectionPool)
    assert tls.connection_pool.connection_class is ResilientAsyncSSLConnection
    assert tls.auto_close_connection_pool is True
    assert tls.connection_pool.connection_kwargs["health_check_interval"] == 0.1

    disconnected = False
    original_disconnect = plain.connection_pool.disconnect

    async def tracked_disconnect(*args: object, **kwargs: object) -> None:
        nonlocal disconnected
        disconnected = True
        await original_disconnect(*args, **kwargs)

    plain.connection_pool.disconnect = tracked_disconnect  # type: ignore[method-assign]
    await plain.aclose()
    await tls.aclose()
    assert disconnected is True


def test_redis_db_override_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = {"redis": {"host": "127.0.0.1", "port": 6379, "db": 0}}
    monkeypatch.delenv("REDIS_DB", raising=False)
    monkeypatch.delenv("REDIS_HOST", raising=False)
    monkeypatch.delenv("REDIS_PORT", raising=False)
    monkeypatch.delenv("REDIS_PASSWORD", raising=False)
    assert redis_db_from_config(cfg) == 0
    assert build_redis_url(cfg) == "redis://127.0.0.1:6379/0"

    monkeypatch.setenv("REDIS_DB", "1")
    assert redis_db_from_config(cfg) == 1
    assert build_redis_url(cfg) == "redis://127.0.0.1:6379/1"

    for bad in ("-1", "abc", " 1", "1 "):
        monkeypatch.setenv("REDIS_DB", bad)
        with pytest.raises(ValueError, match="REDIS_DB"):
            redis_db_from_config(cfg)


def test_parse_sentinel_endpoints_and_config_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    assert parse_sentinel_endpoints("192.0.2.10:26379, sentinel-b.example:26380, [2001:db8::1]:26379") == [
        ("192.0.2.10", 26379),
        ("sentinel-b.example", 26380),
        ("2001:db8::1", 26379),
    ]
    for bad in ("", "   ", "missing-port", "192.0.2.10:0", "192.0.2.10:70000", "192.0.2.10:abc", "[2001:db8::1]"):
        with pytest.raises(ValueError):
            parse_sentinel_endpoints(bad)

    cfg = {"redis": {"host": "localhost", "port": 6379, "db": 0}}
    for key in ("REDIS_SENTINELS", "REDIS_SENTINEL_MASTER", "REDIS_SENTINEL_USERNAME", "REDIS_SENTINEL_PASSWORD"):
        monkeypatch.delenv(key, raising=False)
    assert redis_sentinel_from_config(cfg) is None

    monkeypatch.setenv("REDIS_SENTINELS", "192.0.2.10:26379,192.0.2.11:26379,192.0.2.12:26379")
    with pytest.raises(ValueError, match="must be set together"):
        redis_sentinel_from_config(cfg)

    monkeypatch.delenv("REDIS_SENTINELS")
    monkeypatch.setenv("REDIS_SENTINEL_MASTER", "crawl4ai-primary")
    with pytest.raises(ValueError, match="must be set together"):
        redis_sentinel_from_config(cfg)


@pytest.mark.asyncio
async def test_resilient_redis_from_config_sentinel_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "REDIS_SENTINELS", "REDIS_SENTINEL_MASTER", "REDIS_SENTINEL_USERNAME",
        "REDIS_SENTINEL_PASSWORD", "REDIS_USERNAME", "REDIS_PASSWORD", "REDIS_DB",
    ):
        monkeypatch.delenv(key, raising=False)
    cfg = {"redis": {"host": "127.0.0.1", "port": 6379, "db": 0, "ssl": False}}

    standalone = resilient_redis_from_config(cfg)
    assert isinstance(standalone.connection_pool, ResilientConnectionPool)
    await standalone.aclose()

    # Sentinel mode: Sentinel authenticates with password only (no username) by default,
    # while the master pool carries ACL username + password + db.
    monkeypatch.setenv("REDIS_HOST", "localhost")
    monkeypatch.setenv("REDIS_SENTINELS", "192.0.2.10:26379,192.0.2.11:26379,192.0.2.12:26379")
    monkeypatch.setenv("REDIS_SENTINEL_MASTER", "crawl4ai-primary")
    monkeypatch.setenv("REDIS_USERNAME", "crawler_app")
    monkeypatch.setenv("REDIS_PASSWORD", "test-secret")
    monkeypatch.setenv("REDIS_DB", "1")

    client = resilient_redis_from_config(cfg, decode_responses=False)
    assert isinstance(client.connection_pool, SentinelConnectionPool)
    assert client.connection_pool.is_master is True
    assert client.connection_pool.service_name == "crawl4ai-primary"
    assert client.connection_pool.connection_class is ResilientSentinelConnection
    assert client.connection_pool.connection_kwargs["username"] == "crawler_app"
    assert client.connection_pool.connection_kwargs["password"] == "test-secret"
    assert client.connection_pool.connection_kwargs["db"] == 1
    assert client.connection_pool.connection_kwargs["decode_responses"] is False
    sentinel_mgr = client.connection_pool.sentinel_manager
    assert isinstance(sentinel_mgr, FastFailoverSentinel)
    assert len(sentinel_mgr.sentinels) == 3
    first_sentinel_kwargs = sentinel_mgr.sentinels[0].connection_pool.connection_kwargs
    assert first_sentinel_kwargs.get("password") == "test-secret"
    assert first_sentinel_kwargs.get("username") is None
    await client.aclose()

    ssl_cfg = {"redis": {"host": "localhost", "port": 6379, "db": 0, "ssl": True}}
    monkeypatch.setenv("REDIS_SENTINEL_USERNAME", "sentinel_reader")
    ssl_client = resilient_redis_from_config(ssl_cfg)
    assert ssl_client.connection_pool.connection_class is ResilientSentinelSSLConnection
    assert ssl_client.connection_pool.sentinel_manager.sentinels[0].connection_pool.connection_kwargs["username"] == "sentinel_reader"
    await ssl_client.aclose()


@pytest.mark.asyncio
async def test_run_lua_script_uses_evalsha_and_falls_back_on_noscript() -> None:
    import hashlib

    script = "return KEYS[1]"
    expected_sha = hashlib.sha1(script.encode("utf-8"), usedforsecurity=False).hexdigest()

    class _ScriptClient:
        def __init__(self, *, miss_once: bool = False, error: Exception | None = None) -> None:
            self.miss_once = miss_once
            self.error = error
            self.calls: list[tuple[str, str, int, tuple[object, ...]]] = []

        async def evalsha(self, sha: str, numkeys: int, *args: object) -> str:
            self.calls.append(("evalsha", sha, numkeys, args))
            if self.error is not None:
                raise self.error
            if self.miss_once:
                self.miss_once = False
                raise NoScriptError("NOSCRIPT")
            return "cached"

        async def eval(self, body: str, numkeys: int, *args: object) -> str:
            self.calls.append(("eval", body, numkeys, args))
            return "loaded"

    cached = _ScriptClient()
    assert await run_lua_script(cached, script, 1, "k1", "a1") == "cached"
    assert cached.calls == [("evalsha", expected_sha, 1, ("k1", "a1"))]

    cold = _ScriptClient(miss_once=True)
    assert await run_lua_script(cold, script, 1, "k1", "a1") == "loaded"
    assert cold.calls == [
        ("evalsha", expected_sha, 1, ("k1", "a1")),
        ("eval", script, 1, ("k1", "a1")),
    ]

    failing = _ScriptClient(error=ResponseError("ERR boom"))
    with pytest.raises(ResponseError, match="ERR boom"):
        await run_lua_script(failing, script, 1, "k1")
    assert failing.calls == [("evalsha", expected_sha, 1, ("k1",))]


@pytest.mark.asyncio
async def test_fast_failover_sentinel_and_stale_socket_eviction() -> None:
    class _Peer:
        def __init__(self, state: dict[str, object] | Exception, reply: object = None, err: Exception | None = None) -> None:
            self._state = state
            self._reply = reply
            self._err = err

        async def sentinel_masters(self) -> dict[str, dict[str, object]]:
            if isinstance(self._state, Exception):
                raise self._state
            return {"crawl4ai-primary": self._state}

        async def execute_command(self, *_args: object) -> object:
            if self._err is not None:
                raise self._err
            return self._reply

    in_prog = _Peer(
        {"ip": "10.0.0.1", "port": 16380, "flags": "master,failover_in_progress", "is_master": True,
         "is_sdown": False, "is_odown": False, "num-other-sentinels": 2, "config-epoch": 4},
        reply=[b"10.0.0.3", b"16380"],
    )
    settled_hi = _Peer(
        {"ip": "10.0.0.2", "port": 16380, "flags": "master", "is_master": True,
         "is_sdown": False, "is_odown": False, "num-other-sentinels": 2, "config-epoch": 5},
    )
    sentinel = object.__new__(FastFailoverSentinel)
    sentinel.min_other_sentinels = 0
    sentinel._force_master_ip = None
    sentinel.sentinels = [in_prog, settled_hi]
    assert await sentinel.discover_master("crawl4ai-primary") == ("10.0.0.2", 16380)
    assert sentinel.sentinels[0] is settled_hi

    sentinel.sentinels = [in_prog]
    assert await sentinel.discover_master("crawl4ai-primary") == ("10.0.0.3", 16380)

    fallback_peer = _Peer(
        {"ip": "10.0.0.1", "port": 16380, "flags": "master,failover_in_progress", "is_master": True,
         "is_sdown": False, "is_odown": False, "num-other-sentinels": 2, "config-epoch": 4},
        err=RedisConnectionError("timeout"),
    )
    sentinel.sentinels = [fallback_peer]
    assert await sentinel.discover_master("crawl4ai-primary") == ("10.0.0.1", 16380)

    sentinel.sentinels = [_Peer(RedisConnectionError("down"))]
    with pytest.raises(MasterNotFoundError):
        await sentinel.discover_master("crawl4ai-primary")

    class _Mgr:
        async def discover_master(self, _name: str) -> tuple[str, int]:
            return ("10.0.0.2", 16380)

    class _FakeConn(SentinelManagedConnection):
        def __init__(self, host: str, port: int) -> None:
            self.host = host
            self.port = port
            self._connected = True
            self._reconnect = False
            self._re_auth_token = None
            self.disconnect_calls = 0
            self.connect_calls = 0

        @property
        def is_connected(self) -> bool:
            return self._connected

        def should_reconnect(self) -> bool:
            return self._reconnect

        def mark_for_reconnect(self) -> None:
            self._reconnect = True

        async def disconnect(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            self.disconnect_calls += 1
            self._connected = False
            self._reconnect = False

        async def connect(self) -> None:
            self.connect_calls += 1
            self._connected = True

        async def can_read(self) -> bool:
            return False

    pool = ResilientSentinelConnectionPool("crawl4ai-primary", _Mgr())
    pool.master_address = ("10.0.0.1", 16380)
    stale_idle = _FakeConn("10.0.0.1", 16380)
    fresh_idle = _FakeConn("10.0.0.2", 16380)
    stale_in_use = _FakeConn("10.0.0.1", 16380)
    pool._available_connections = [stale_idle, fresh_idle]
    pool._in_use_connections = {stale_in_use}

    assert await pool.get_master_address() == ("10.0.0.2", 16380)
    assert stale_idle.disconnect_calls == 1
    assert fresh_idle.disconnect_calls == 0
    assert stale_in_use.should_reconnect() is True

    extra = _FakeConn("10.0.0.1", 16380)
    await pool.ensure_connection(extra)
    assert extra.disconnect_calls == 1
    assert extra.connect_calls == 1

    await pool.release(stale_in_use)
    assert stale_in_use.disconnect_calls == 1
    assert stale_in_use not in pool._in_use_connections


def _sentinel_stub(result: dict[str, object] | BaseException, label: str = "s") -> object:
    class _Stub:
        async def sentinel_masters(self) -> dict[str, dict[str, object]]:
            if isinstance(result, BaseException):
                raise result
            return {"mymaster": result}

        def __repr__(self) -> str:
            return label

    return _Stub()


def _master(ip: str, epoch: int, port: int = 16380) -> dict[str, object]:
    return {"ip": ip, "port": port, "config-epoch": epoch, "is_master": True, "is_sdown": False, "is_odown": False, "num-other-sentinels": 2}


def _make_sentinel(stubs: list[object], force_ip: str | None = None) -> FastFailoverSentinel:
    s = FastFailoverSentinel([("192.0.2.10", 26379), ("192.0.2.11", 26379), ("192.0.2.12", 26379)][: len(stubs)], force_master_ip=force_ip)
    s.sentinels = stubs  # type: ignore[assignment]
    return s


@pytest.mark.asyncio
async def test_fast_failover_epoch_rejection_ttl_and_connection_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr("redis_config.time.monotonic", lambda: now[0])

    s = _make_sentinel([_sentinel_stub(_master("192.0.2.1", 6)), _sentinel_stub(_master("192.0.2.2", 7)), _sentinel_stub(RedisTimeoutError("t"))])
    assert await s.discover_master("mymaster") == ("192.0.2.2", 16380)
    assert await _make_sentinel([_sentinel_stub(_master("192.0.2.1", 6)), _sentinel_stub(_master("192.0.2.2", 7, 16381))], "127.0.0.1").discover_master("mymaster") == ("127.0.0.1", 16381)
    with pytest.raises(MasterNotFoundError, match=r"s0 - .*ConnectionError.*s1 - TimeoutError"):
        await _make_sentinel([_sentinel_stub(RedisConnectionError("x"), "s0"), _sentinel_stub(TimeoutError("y"), "s1")]).discover_master("mymaster")

    # Equal-epoch tie breaks away from rejected master until TTL expires; higher epoch still wins.
    tied = _make_sentinel([_sentinel_stub(_master("192.0.2.1", 7)), _sentinel_stub(_master("192.0.2.1", 7)), _sentinel_stub(_master("192.0.2.2", 7))])
    tied.mark_master_rejected(("192.0.2.1", 16380))
    assert await tied.discover_master("mymaster") == ("192.0.2.2", 16380)
    now[0] += 61.0
    assert await tied.discover_master("mymaster") == ("192.0.2.1", 16380)
    hi = _make_sentinel([_sentinel_stub(_master("192.0.2.1", 7)), _sentinel_stub(_master("192.0.2.2", 8))])
    hi.mark_master_rejected(("192.0.2.2", 16380))
    assert await hi.discover_master("mymaster") == ("192.0.2.2", 16380)
    sole = _make_sentinel([_sentinel_stub(_master("192.0.2.1", 7))])
    sole.mark_master_rejected(("192.0.2.1", 16380))
    assert await sole.discover_master("mymaster") == ("192.0.2.1", 16380)


class _StubParser:
    def __init__(self, outcome: Exception) -> None:
        self._outcome = outcome

    async def read_response(self, **_kwargs: object) -> object:
        if isinstance(self._outcome, ReadOnlyError):
            return self._outcome
        raise self._outcome

    def on_disconnect(self) -> None:
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("conn_cls", [ResilientSentinelConnection, ResilientSentinelSSLConnection])
@pytest.mark.parametrize(("error", "exc_cls", "match"), [
    (BusyLoadingError("LOADING Valkey"), BusyLoadingError, "LOADING"),
    (ReadOnlyError("READONLY replica"), aioredis.ConnectionError, "previous master is now a slave"),
])
async def test_sentinel_connection_rejects_master_and_disconnects(
    conn_cls: type[ResilientSentinelConnection] | type[ResilientSentinelSSLConnection],
    error: Exception, exc_cls: type[Exception], match: str,
) -> None:
    mgr = _make_sentinel([_sentinel_stub(_master("192.0.2.1", 7)), _sentinel_stub(_master("192.0.2.2", 7))])
    conn = conn_cls(connection_pool=SentinelConnectionPool("mymaster", mgr, is_master=True, connection_class=conn_cls), host="192.0.2.1", port=16380)
    writer = _BrokenTransportWriter(closing=False)
    conn._reader, conn._writer, conn._parser = asyncio.StreamReader(), writer, _StubParser(error)  # type: ignore[assignment]
    with pytest.raises(exc_cls, match=match):
        await conn.read_response(disconnect_on_error=False)
    assert writer.closed is True and conn._writer is None
    assert await mgr.discover_master("mymaster") == ("192.0.2.2", 16380)

    rep_mgr = _make_sentinel([_sentinel_stub(_master("192.0.2.1", 7)), _sentinel_stub(_master("192.0.2.2", 7))])
    rep = conn_cls(connection_pool=SentinelConnectionPool("mymaster", rep_mgr, is_master=False, connection_class=conn_cls), host="192.0.2.1", port=16380)
    rep._reader, rep._writer, rep._parser = asyncio.StreamReader(), _BrokenTransportWriter(closing=False), _StubParser(error)  # type: ignore[assignment]
    with pytest.raises(type(error)):
        await rep.read_response(disconnect_on_error=False)
    assert await rep_mgr.discover_master("mymaster") == ("192.0.2.1", 16380)
