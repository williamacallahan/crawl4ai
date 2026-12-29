"""Regression tests for Sentinel reconnect on retry and epoch-aware failover selection."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from uuid import uuid4

import pytest
from redis import asyncio as aioredis
from redis.asyncio.sentinel import SentinelConnectionPool
from redis.exceptions import ReadOnlyError, ResponseError

DOCKER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if DOCKER_DIR not in sys.path:
    sys.path.insert(0, DOCKER_DIR)

from redis_config import (  # noqa: E402
    FastFailoverSentinel,
    ResilientSentinelConnection,
    ResilientSentinelSSLConnection,
    parse_sentinel_endpoints,
    resilient_redis_from_config,
)


class _FakeWriter:
    def __init__(self) -> None:
        self.written: list[object] = []

    def is_closing(self) -> bool:
        return False

    def writelines(self, lines: object) -> None:
        self.written.append(lines)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        return None

    async def wait_closed(self) -> None:
        return None


@pytest.mark.asyncio
async def test_disconnected_sentinel_connection_re_discovers_master_on_send() -> None:
    """A retried command on a dropped socket must re-resolve Sentinel instead of dialing stale host."""

    class _Mgr:
        def __init__(self) -> None:
            self.discover_calls = 0

        async def discover_master(self, _name: str) -> tuple[str, int]:
            self.discover_calls += 1
            return ("10.0.0.2", 16380)

    pool = SentinelConnectionPool("crawl4ai-primary", _Mgr(), is_master=True)
    pool.master_address = ("10.0.0.1", 16380)
    conn = ResilientSentinelConnection(connection_pool=pool, host="10.0.0.1", port=16380)
    conn._reader = asyncio.StreamReader()
    conn._writer = None  # simulates dropped socket after mid-flight error

    events: list[str] = []
    writer = _FakeWriter()
    orig_disconnect = conn.disconnect

    async def tracked_disconnect(*args: object, **kwargs: object) -> None:
        events.append("disconnect")
        await orig_disconnect(*args, **kwargs)

    async def tracked_connect_retry() -> None:
        events.append("connect_retry")
        addr = await pool.get_master_address()
        conn.host, conn.port = addr
        conn._reader = asyncio.StreamReader()
        conn._writer = writer  # type: ignore[assignment]

    conn.disconnect = tracked_disconnect  # type: ignore[method-assign]
    conn._connect_retry = tracked_connect_retry  # type: ignore[method-assign]

    await conn.send_packed_command([b"*1\r\n$4\r\nPING\r\n"], check_health=False)

    assert events == ["disconnect", "connect_retry"]
    assert (conn.host, conn.port) == ("10.0.0.2", 16380)
    assert pool.sentinel_manager.discover_calls == 1
    assert writer.written == [[b"*1\r\n$4\r\nPING\r\n"]]


@pytest.mark.asyncio
async def test_fast_failover_sentinel_prefers_higher_epoch_in_progress_over_lagging_settled() -> None:
    """A lagging lower-epoch settled peer must never beat a newer failover_in_progress peer."""

    class _Peer:
        def __init__(self, state: dict[str, object], reply: object = None) -> None:
            self._state = state
            self._reply = reply
            self.commands: list[tuple[object, ...]] = []

        async def sentinel_masters(self) -> dict[str, dict[str, object]]:
            return {"crawl4ai-primary": self._state}

        async def execute_command(self, *args: object) -> object:
            self.commands.append(args)
            return self._reply

    lagging_settled = _Peer(
        {
            "ip": "10.0.0.1",
            "port": 16380,
            "flags": "master",
            "is_master": True,
            "is_sdown": False,
            "is_odown": False,
            "num-other-sentinels": 2,
            "config-epoch": 7,
        }
    )
    newer_in_progress = _Peer(
        {
            "ip": "10.0.0.1",
            "port": 16380,
            "flags": "master,failover_in_progress",
            "is_master": True,
            "is_sdown": False,
            "is_odown": False,
            "num-other-sentinels": 2,
            "config-epoch": 8,
        },
        reply=[b"10.0.0.3", b"16380"],
    )
    sentinel = object.__new__(FastFailoverSentinel)
    sentinel.min_other_sentinels = 0
    sentinel._force_master_ip = None
    sentinel.sentinels = [lagging_settled, newer_in_progress]

    assert await sentinel.discover_master("crawl4ai-primary") == ("10.0.0.3", 16380)
    assert sentinel.sentinels[0] is newer_in_progress
    assert newer_in_progress.commands == [("SENTINEL", "GET-MASTER-ADDR-BY-NAME", "crawl4ai-primary")]

    # Equal-epoch settled peer still wins without calling GET-MASTER-ADDR-BY-NAME.
    settled_eq = _Peer(
        {
            "ip": "10.0.0.2",
            "port": 16380,
            "flags": "master",
            "is_master": True,
            "is_sdown": False,
            "is_odown": False,
            "num-other-sentinels": 2,
            "config-epoch": 8,
        }
    )
    newer_in_progress.commands.clear()
    sentinel.sentinels = [newer_in_progress, settled_eq]
    assert await sentinel.discover_master("crawl4ai-primary") == ("10.0.0.2", 16380)
    assert sentinel.sentinels[0] is settled_eq
    assert newer_in_progress.commands == []


class _ClosingWriter:
    def __init__(self) -> None:
        self.closed = False

    def is_closing(self) -> bool:
        return self.closed

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        return None


class _ResponseErrorParser:
    def __init__(self, outcome: ResponseError) -> None:
        self._outcome = outcome

    async def read_response(self, **_kwargs: object) -> object:
        # Return the error object so Connection.read_response raises it like redis-py does.
        return self._outcome

    def on_disconnect(self) -> None:
        pass


def _two_peer_sentinel(primary_ip: str = "192.0.2.1", standby_ip: str = "192.0.2.2") -> FastFailoverSentinel:
    def _peer(ip: str) -> object:
        class _Stub:
            async def sentinel_masters(self) -> dict[str, dict[str, object]]:
                return {
                    "mymaster": {
                        "ip": ip,
                        "port": 16380,
                        "config-epoch": 7,
                        "is_master": True,
                        "is_sdown": False,
                        "is_odown": False,
                        "num-other-sentinels": 2,
                    }
                }

        return _Stub()

    sentinel = FastFailoverSentinel([("192.0.2.10", 26379), ("192.0.2.11", 26379)])
    sentinel.sentinels = [_peer(primary_ip), _peer(standby_ip)]  # type: ignore[assignment]
    return sentinel


@pytest.mark.asyncio
@pytest.mark.parametrize("conn_cls", [ResilientSentinelConnection, ResilientSentinelSSLConnection])
@pytest.mark.parametrize("error", [
    ReadOnlyError("READONLY replica"),
    ResponseError("UNBLOCKED force unblock from blocking operation, instance state changed (master -> replica?)"),
    ResponseError(
        "force unblock from blocking operation, instance state changed (master -> replica?)",
        status_code="UNBLOCKED",
    ),
])
async def test_sentinel_read_response_converts_demotion_replies(
    conn_cls: type[ResilientSentinelConnection] | type[ResilientSentinelSSLConnection],
    error: ResponseError,
) -> None:
    """Demotion replies on a master connection reject the host, disconnect, and raise ConnectionError."""
    mgr = _two_peer_sentinel()
    pool = SentinelConnectionPool("mymaster", mgr, is_master=True, connection_class=conn_cls)
    conn = conn_cls(connection_pool=pool, host="192.0.2.1", port=16380)
    writer = _ClosingWriter()
    conn._reader, conn._writer, conn._parser = asyncio.StreamReader(), writer, _ResponseErrorParser(error)  # type: ignore[assignment]
    with pytest.raises(aioredis.ConnectionError, match="previous master is now a slave"):
        await conn.read_response(disconnect_on_error=False)
    assert writer.closed is True and conn._writer is None
    assert await mgr.discover_master("mymaster") == ("192.0.2.2", 16380)

    rep_mgr = _two_peer_sentinel()
    rep_pool = SentinelConnectionPool("mymaster", rep_mgr, is_master=False, connection_class=conn_cls)
    rep = conn_cls(connection_pool=rep_pool, host="192.0.2.1", port=16380)
    rep_writer = _ClosingWriter()
    rep._reader, rep._writer, rep._parser = asyncio.StreamReader(), rep_writer, _ResponseErrorParser(error)  # type: ignore[assignment]
    with pytest.raises(type(error)):
        await rep.read_response(disconnect_on_error=False)
    assert rep_writer.closed is False
    assert await rep_mgr.discover_master("mymaster") == ("192.0.2.1", 16380)


@pytest.mark.asyncio
@pytest.mark.parametrize("conn_cls", [ResilientSentinelConnection, ResilientSentinelSSLConnection])
@pytest.mark.parametrize("error", [
    ResponseError("UNBLOCKED client unblocked via CLIENT UNBLOCK"),
    ResponseError("client unblocked via CLIENT UNBLOCK", status_code="UNBLOCKED"),
    ResponseError("ERR boom"),
    ResponseError("NOGROUP No such key 's' or consumer group 'g' in XREADGROUP"),
])
async def test_sentinel_read_response_preserves_non_demotion_errors(
    conn_cls: type[ResilientSentinelConnection] | type[ResilientSentinelSSLConnection],
    error: ResponseError,
) -> None:
    """Non-demotion ResponseError replies propagate unchanged without rejecting or disconnecting."""
    mgr = _two_peer_sentinel()
    pool = SentinelConnectionPool("mymaster", mgr, is_master=True, connection_class=conn_cls)
    conn = conn_cls(connection_pool=pool, host="192.0.2.1", port=16380)
    writer = _ClosingWriter()
    conn._reader, conn._writer, conn._parser = asyncio.StreamReader(), writer, _ResponseErrorParser(error)  # type: ignore[assignment]
    with pytest.raises(ResponseError) as exc_info:
        await conn.read_response(disconnect_on_error=False)
    assert exc_info.value is error
    assert writer.closed is False and conn._writer is writer
    assert await mgr.discover_master("mymaster") == ("192.0.2.1", 16380)


@pytest.mark.asyncio
async def test_live_sentinel_failover_unblocks_xreadgroup_without_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A blocked XREADGROUP survives a live Valkey Sentinel FAILOVER with 0 surfaced errors."""
    raw_sentinels = os.environ.get("VALKEY_SENTINEL_TEST_ENDPOINTS", "").strip()
    master_name = os.environ.get("VALKEY_SENTINEL_TEST_MASTER", "").strip()
    if not raw_sentinels or not master_name:
        if os.environ.get("CI") == "true":
            pytest.fail("VALKEY_SENTINEL_TEST_ENDPOINTS and VALKEY_SENTINEL_TEST_MASTER must be set in CI")
        pytest.skip("VALKEY_SENTINEL_TEST_ENDPOINTS/VALKEY_SENTINEL_TEST_MASTER not configured")

    for key in ("REDIS_SENTINEL_USERNAME", "REDIS_SENTINEL_PASSWORD", "REDIS_USERNAME", "REDIS_PASSWORD", "REDIS_DB"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("REDIS_SENTINELS", raw_sentinels)
    monkeypatch.setenv("REDIS_SENTINEL_MASTER", master_name)

    s_host, s_port = parse_sentinel_endpoints(raw_sentinels)[0]
    suffix = uuid4().hex[:10]
    stream = f"crawl4ai-failover-test-{suffix}"
    group = f"grp-{suffix}"
    consumer = f"c-{suffix}"
    task_id = f"task-{suffix}"

    client = resilient_redis_from_config(
        {"redis": {"db": 0, "ssl": False}},
        decode_responses=True,
        client_name=stream,
    )
    sentinel_peer = aioredis.Redis(host=s_host, port=s_port, decode_responses=True)
    old_ctrl: aioredis.Redis | None = None
    new_ctrl: aioredis.Redis | None = None
    read_task: asyncio.Task[object] | None = None
    try:
        pool = client.connection_pool
        old_master = await pool.get_master_address()
        await client.xgroup_create(stream, group, id="0", mkstream=True)
        assert await client.execute_command("WAIT", 1, 2000) == 1

        old_ctrl = aioredis.Redis(host=old_master[0], port=old_master[1], decode_responses=True)
        read_task = asyncio.create_task(
            client.xreadgroup(group, consumer, {stream: ">"}, count=1, block=20000)
        )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            clients = await old_ctrl.client_list()
            if any(c.get("name") == stream and "b" in c.get("flags", "") for c in clients):
                break
            await asyncio.sleep(0.05)
        else:
            pytest.fail("XREADGROUP client did not enter blocked state before failover")

        await sentinel_peer.execute_command("SENTINEL", "FAILOVER", master_name)
        new_master: tuple[str, int] | None = None
        switch_deadline = time.monotonic() + 15.0
        while time.monotonic() < switch_deadline:
            reply = await sentinel_peer.execute_command("SENTINEL", "GET-MASTER-ADDR-BY-NAME", master_name)
            candidate = (str(reply[0]), int(reply[1]))
            if candidate != old_master:
                probe = aioredis.Redis(host=candidate[0], port=candidate[1], decode_responses=True)
                try:
                    if (await probe.role())[0] == "master":
                        new_master = candidate
                        new_ctrl = probe
                        break
                except aioredis.RedisError:
                    pass
                await probe.aclose()
            await asyncio.sleep(0.1)
        assert new_master is not None and new_ctrl is not None, "Sentinel did not promote a new master"

        # Sentinel delays REPLICAOF to the old primary until its next 10s INFO tick;
        # demote immediately so Valkey emits its real -UNBLOCKED reply to the blocked socket.
        await old_ctrl.replicaof(new_master[0], new_master[1])

        entry_id = await new_ctrl.xadd(stream, {"task_id": task_id})
        result = await asyncio.wait_for(read_task, timeout=15.0)
        assert result == [[stream, [(entry_id, {"task_id": task_id})]]]
        assert pool.master_address == new_master
        assert old_master in pool.sentinel_manager._active_rejected_masters(time.monotonic())
        assert await client.xack(stream, group, entry_id) == 1
    finally:
        if read_task is not None and not read_task.done():
            read_task.cancel()
            await asyncio.gather(read_task, return_exceptions=True)
        if new_ctrl is not None:
            try:
                await new_ctrl.delete(stream)
            except aioredis.RedisError:
                pass
            await new_ctrl.aclose()
        if old_ctrl is not None:
            await old_ctrl.aclose()
        await sentinel_peer.aclose()
        await client.aclose()
