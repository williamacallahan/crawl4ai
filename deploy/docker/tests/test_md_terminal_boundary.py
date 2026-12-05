"""md_terminal is emitted once per /md request, from the ASGI layer."""

import asyncio

from redis.exceptions import ConnectionError as RedisConnectionError

from md_terminal import MarkdownTerminalMiddleware
from test_api_crawl_failures import _markdown_terminal_events


def _drive(inner, *, messages=(), cancel_after=None):
    """Run the middleware over a fake /md request; return (emitted, outcome of the call)."""
    emitted = []
    queue = asyncio.Queue()
    for message in messages:
        queue.put_nowait(message)
    sent = []

    async def receive():
        return await queue.get()

    async def send(message):
        sent.append(message)

    middleware = MarkdownTerminalMiddleware(
        inner, emit=lambda *fields: emitted.append(fields), correlation=lambda _scope: (None, None),
    )

    async def run():
        call = asyncio.ensure_future(middleware({"type": "http", "path": "/md"}, receive, send))
        if cancel_after is not None:
            await asyncio.sleep(cancel_after)
            call.cancel()
        try:
            await call
        except asyncio.CancelledError:
            return "cancelled"
        return "returned"

    return emitted, asyncio.run(run())


def test_disconnect_before_a_large_response_finishes_is_client_cancelled_not_200():
    async def inner(scope, receive, send):
        assert (await receive())["type"] == "http.disconnect"
        # Compression of a 256 KiB+ body completes after the hang-up.
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"x" * 262_144})

    emitted, outcome = _drive(inner, messages=[{"type": "http.disconnect"}])
    assert outcome == "returned"
    [(_started, status, label, *_rest)] = emitted
    assert (status, label) == (499, "client_cancelled")


def test_shutdown_cancellation_is_not_a_client_cancel():
    async def inner(scope, receive, send):
        await asyncio.Event().wait()

    emitted, outcome = _drive(inner, cancel_after=0.05)
    assert outcome == "cancelled"
    [(_started, status, label, *_rest)] = emitted
    assert (status, label) == (503, "server_shutdown")


def test_a_completed_response_logs_the_status_that_was_sent():
    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    emitted, _ = _drive(inner)
    [(_started, status, label, *_rest)] = emitted
    assert (status, label) == (200, "success")


def test_rate_limiter_storage_outage_gets_one_event_and_the_body_id(
    stock_client, server_module, monkeypatch, caplog
):
    from auth import create_access_token

    def storage_down(*_args, **_kwargs):
        raise RedisConnectionError("limiter storage down")

    monkeypatch.setattr(server_module.limiter, "_check_request_limit", storage_down)
    caplog.set_level("INFO", logger=server_module.__name__)
    token = create_access_token({"sub": "test@example.com"})
    response = stock_client.post(
        "/md", json={"url": "https://private.example/x", "f": "raw"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "30"
    body = response.json()
    assert body["code"] == "redis_unavailable"
    event, = _markdown_terminal_events(caplog)
    assert event.startswith("event=md_terminal status=503 outcome=crawl_failure duration_ms=")
    assert f"correlation_id={body['correlation_id']}" in event
