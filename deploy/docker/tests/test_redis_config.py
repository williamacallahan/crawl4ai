"""Boundary tests for ResilientAsyncConnection and 503 task status handling."""

from __future__ import annotations

import asyncio
import os
import sys
from unittest.mock import AsyncMock

import pytest
from redis import asyncio as aioredis

DOCKER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if DOCKER_DIR not in sys.path:
    sys.path.insert(0, DOCKER_DIR)

from redis_config import (  # noqa: E402
    ResilientAsyncConnection,
    ResilientConnectionPool,
    resilient_redis_from_url,
)


@pytest.mark.asyncio
async def test_closing_transport_marks_connection_disconnected_and_converts_type_error() -> None:
    """When asyncio zeroes transport._write_ready before clearing _writer, reconnect cleanly."""
    received: list[bytes] = []

    async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        received.append(await reader.read(64))
        writer.close()
        await writer.wait_closed()

    server = await asyncio.start_server(handle_client, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        conn = ResilientAsyncConnection(host="127.0.0.1", port=port)
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        conn._reader = reader
        conn._writer = writer
        assert conn.is_connected is True

        # Reproduce Python 3.12 closed transport state where _writer still exists.
        writer.close()
        await writer.wait_closed()
        assert conn.is_connected is False

        with pytest.raises(aioredis.ConnectionError, match="Redis transport closed during write"):
            await conn._send_packed_command([b"*1\r\n$4\r\nPING\r\n"])
    finally:
        server.close()
        await server.wait_closed()


def test_resilient_redis_from_url_uses_resilient_pool() -> None:
    client = resilient_redis_from_url("redis://127.0.0.1:6379/0")
    assert isinstance(client.connection_pool, ResilientConnectionPool)
