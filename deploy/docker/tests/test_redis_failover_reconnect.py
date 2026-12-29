"""Regression tests for Sentinel reconnect on retry and epoch-aware failover selection."""

from __future__ import annotations

import asyncio
import os
import sys

import pytest
from redis.asyncio.sentinel import SentinelConnectionPool

DOCKER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if DOCKER_DIR not in sys.path:
    sys.path.insert(0, DOCKER_DIR)

from redis_config import FastFailoverSentinel, ResilientSentinelConnection  # noqa: E402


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


@pytest.mark.asyncio
async def test_unblocked_response_error_on_master_triggers_reconnect(monkeypatch):
    from redis.exceptions import ResponseError
    from redis.asyncio.connection import AbstractConnection
    from redis_config import ResilientSentinelConnection

    rejected = []
    disconnected = []

    class _Manager:
        def mark_master_rejected(self, addr):
            rejected.append(addr)

    class _Pool:
        is_master = True
        sentinel_manager = _Manager()

    conn = object.__new__(ResilientSentinelConnection)
    conn.connection_pool = _Pool()
    conn.host = "10.0.0.1"
    conn.port = 16380

    async def _fail(*_args, **_kwargs):
        raise ResponseError(
            "UNBLOCKED force unblock from blocking operation, instance state changed (master -> replica?)"
        )

    async def _disc():
        disconnected.append(True)

    monkeypatch.setattr(AbstractConnection, "read_response", _fail)
    monkeypatch.setattr(conn, "disconnect", _disc)

    from redis import asyncio as aioredis
    with pytest.raises(aioredis.ConnectionError, match="demotion"):
        await conn.read_response()

    assert rejected == [("10.0.0.1", 16380)]
    assert disconnected == [True]
