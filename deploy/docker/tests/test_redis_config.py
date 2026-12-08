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

from redis_config import (  # noqa: E402
    ResilientAsyncConnection,
    ResilientAsyncSSLConnection,
    ResilientConnectionPool,
    resilient_redis_from_url,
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
