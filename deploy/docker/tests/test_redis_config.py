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

from redis.asyncio.sentinel import MasterNotFoundError, SentinelConnectionPool
from redis.exceptions import (
    BusyLoadingError,
    ConnectionError as RedisConnectionError,
    NoScriptError,
    ReadOnlyError,
    ResponseError,
    TimeoutError as RedisTimeoutError,
)

from redis_config import (  # noqa: E402
    QuorumSentinel,
    ResilientAsyncConnection,
    ResilientAsyncSSLConnection,
    ResilientConnectionPool,
    ResilientSentinelConnection,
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
    assert isinstance(sentinel_mgr, QuorumSentinel)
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


def _master_state(ip: str, port: int, config_epoch: int, *, is_sdown: bool = False) -> dict[str, object]:
    return {
        "ip": ip,
        "port": port,
        "config-epoch": config_epoch,
        "is_master": True,
        "is_sdown": is_sdown,
        "is_odown": False,
        "num-other-sentinels": 2,
    }


class _StubSentinel:
    def __init__(self, result: dict[str, dict[str, object]] | BaseException, label: str = "sentinel") -> None:
        self._result = result
        self._label = label
        self.calls = 0

    async def sentinel_masters(self) -> dict[str, dict[str, object]]:
        self.calls += 1
        if isinstance(self._result, BaseException):
            raise self._result
        return self._result

    def __repr__(self) -> str:
        return self._label


def _make_quorum_sentinel(
    stubs: list[_StubSentinel], *, force_master_ip: str | None = None
) -> QuorumSentinel:
    sentinel = QuorumSentinel(
        [("192.0.2.10", 26379), ("192.0.2.11", 26379), ("192.0.2.12", 26379)][: len(stubs)],
        force_master_ip=force_master_ip,
    )
    sentinel.sentinels = stubs  # type: ignore[assignment]
    return sentinel


@pytest.mark.asyncio
async def test_quorum_sentinel_picks_highest_epoch_and_tolerates_sentinel_errors() -> None:
    s0 = _StubSentinel({"mymaster": _master_state("192.0.2.1", 16380, 6)}, "s0")
    s1 = _StubSentinel({"mymaster": _master_state("192.0.2.2", 16380, 7)}, "s1")
    s2 = _StubSentinel({"mymaster": _master_state("192.0.2.2", 16380, 7)}, "s2")
    qs = _make_quorum_sentinel([s0, s1, s2])
    assert await qs.discover_master("mymaster") == ("192.0.2.2", 16380)
    assert (s0.calls, s1.calls, s2.calls) == (1, 1, 1)

    degraded = _make_quorum_sentinel([
        _StubSentinel(RedisConnectionError("down"), "s0"),
        _StubSentinel({"mymaster": _master_state("192.0.2.2", 16380, 7)}, "s1"),
        _StubSentinel(RedisTimeoutError("timed out"), "s2"),
    ])
    assert await degraded.discover_master("mymaster") == ("192.0.2.2", 16380)

    forced = _make_quorum_sentinel([
        _StubSentinel({"mymaster": _master_state("192.0.2.1", 16380, 6)}, "s0"),
        _StubSentinel({"mymaster": _master_state("192.0.2.2", 16381, 7)}, "s1"),
    ], force_master_ip="127.0.0.1")
    assert await forced.discover_master("mymaster") == ("127.0.0.1", 16381)

    all_failed = _make_quorum_sentinel([
        _StubSentinel(RedisConnectionError("refused"), "s0"),
        _StubSentinel(TimeoutError("deadline"), "s1"),
    ])
    with pytest.raises(MasterNotFoundError, match=r"s0 - .*ConnectionError.*s1 - TimeoutError"):
        await all_failed.discover_master("mymaster")


@pytest.mark.asyncio
async def test_quorum_sentinel_equal_epoch_tie_breaks_away_from_rejected_until_ttl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    monkeypatch.setattr("redis_config.time.monotonic", lambda: now[0])

    qs = _make_quorum_sentinel([
        _StubSentinel({"mymaster": _master_state("192.0.2.1", 16380, 7)}, "s0"),
        _StubSentinel({"mymaster": _master_state("192.0.2.1", 16380, 7)}, "s1"),
        _StubSentinel({"mymaster": _master_state("192.0.2.2", 16380, 7)}, "s2"),
    ])
    qs.mark_master_rejected(("192.0.2.1", 16380))
    assert await qs.discover_master("mymaster") == ("192.0.2.2", 16380)

    # Rejection never blocks a higher epoch or expires into a permanent blacklist.
    higher_epoch = _make_quorum_sentinel([
        _StubSentinel({"mymaster": _master_state("192.0.2.1", 16380, 7)}, "s0"),
        _StubSentinel({"mymaster": _master_state("192.0.2.2", 16380, 8)}, "s1"),
    ])
    higher_epoch.mark_master_rejected(("192.0.2.2", 16380))
    assert await higher_epoch.discover_master("mymaster") == ("192.0.2.2", 16380)

    now[0] += 61.0
    assert await qs.discover_master("mymaster") == ("192.0.2.1", 16380)

    sole = _make_quorum_sentinel([_StubSentinel({"mymaster": _master_state("192.0.2.1", 16380, 7)}, "s0")])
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
@pytest.mark.parametrize(
    ("error", "expected_exc", "expected_match"),
    [
        (BusyLoadingError("LOADING Valkey is loading the dataset"), BusyLoadingError, "LOADING"),
        (ReadOnlyError("READONLY You can't write against a read only replica."), aioredis.ConnectionError, "previous master is now a slave"),
    ],
)
async def test_sentinel_connection_rejects_master_and_disconnects(
    conn_cls: type[ResilientSentinelConnection] | type[ResilientSentinelSSLConnection],
    error: Exception,
    expected_exc: type[Exception],
    expected_match: str,
) -> None:
    qs = _make_quorum_sentinel([
        _StubSentinel({"mymaster": _master_state("192.0.2.1", 16380, 7)}, "s0"),
        _StubSentinel({"mymaster": _master_state("192.0.2.2", 16380, 7)}, "s1"),
    ])
    pool = SentinelConnectionPool("mymaster", qs, is_master=True, connection_class=conn_cls)
    conn = conn_cls(connection_pool=pool, host="192.0.2.1", port=16380)
    writer = _BrokenTransportWriter(closing=False)
    conn._reader = asyncio.StreamReader()
    conn._writer = writer  # type: ignore[assignment]
    conn._parser = _StubParser(error)  # type: ignore[assignment]

    with pytest.raises(expected_exc, match=expected_match):
        await conn.read_response(disconnect_on_error=False)
    assert writer.closed is True
    assert conn._writer is None
    assert await qs.discover_master("mymaster") == ("192.0.2.2", 16380)

    # Replica errors must not mark the master rejected.
    replica_qs = _make_quorum_sentinel([
        _StubSentinel({"mymaster": _master_state("192.0.2.1", 16380, 7)}, "s0"),
        _StubSentinel({"mymaster": _master_state("192.0.2.2", 16380, 7)}, "s1"),
    ])
    replica_pool = SentinelConnectionPool("mymaster", replica_qs, is_master=False, connection_class=conn_cls)
    replica_conn = conn_cls(connection_pool=replica_pool, host="192.0.2.1", port=16380)
    replica_writer = _BrokenTransportWriter(closing=False)
    replica_conn._reader = asyncio.StreamReader()
    replica_conn._writer = replica_writer  # type: ignore[assignment]
    replica_conn._parser = _StubParser(error)  # type: ignore[assignment]
    with pytest.raises(type(error)):
        await replica_conn.read_response(disconnect_on_error=False)
    assert await replica_qs.discover_master("mymaster") == ("192.0.2.1", 16380)
