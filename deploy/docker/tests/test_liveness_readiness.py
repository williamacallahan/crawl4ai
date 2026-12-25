"""Real HTTP/Redis boundary checks; only Chromium launch is omitted in this lane."""

import asyncio
import logging
import os
import socket
import time
from contextlib import asynccontextmanager
from urllib.parse import urlsplit, urlunsplit

import httpx
import pytest
from redis import asyncio as aioredis
from redis_config import resilient_redis_from_url
from starlette.testclient import TestClient


@pytest.fixture
def lifespan_server(server_module, page_budget, monkeypatch, tmp_path):
    import artifacts
    import crawler_pool
    import monitor

    browser_starts = []

    async def init_permanent(config):
        # Chromium is outside this non-browser lane; Redis and lifespan are real.
        browser_starts.append(config)

    monkeypatch.setattr(crawler_pool, "init_permanent", init_permanent)
    monkeypatch.setattr(artifacts, "ARTIFACT_DIR", str(tmp_path))
    monkeypatch.setattr(monitor, "monitor_stats", None)
    monkeypatch.setenv("GUNICORN_BIND", "127.0.0.1:11235")
    monkeypatch.setenv("CRAWL4AI_API_TOKEN", "liveness-test-only-token")
    monkeypatch.setenv("C4AI_GIT_SHA", "liveness-test-revision")
    monkeypatch.setenv("HOSTNAME", "liveness-test-instance")
    return server_module, browser_starts


@asynccontextmanager
async def redis_forwarder():
    """Reserve a closed port, then let the test restore real Redis on that port."""
    target = urlsplit(os.environ["REDIS_URL"])
    connections = set()

    async def forward(reader, writer):
        connections.add(asyncio.current_task())
        upstream = None
        try:
            upstream_reader, upstream = await asyncio.open_connection(
                target.hostname, target.port or 6379
            )

            async def pipe(source, destination):
                while data := await source.read(65536):
                    destination.write(data)
                    await destination.drain()

            tasks = [
                asyncio.create_task(pipe(reader, upstream)),
                asyncio.create_task(pipe(upstream_reader, writer)),
            ]
            try:
                await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            writer.close()
            if upstream is not None:
                upstream.close()
            connections.discard(asyncio.current_task())

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))  # Bound but not listening: real ECONNREFUSED.
    port = listener.getsockname()[1]
    url = urlunsplit(target._replace(netloc=f"127.0.0.1:{port}"))
    server = None

    async def restore():
        nonlocal server
        listener.listen()
        listener.setblocking(False)
        server = await asyncio.start_server(forward, sock=listener)

    try:
        yield url, restore
    finally:
        if server is not None:
            server.close()
            await server.wait_closed()
        listener.close()
        pending = list(connections)
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)


async def wait_until_ready(client):
    deadline = time.monotonic() + 35
    while True:
        response = await client.get("/health")
        if response.status_code == 200:
            return response
        assert time.monotonic() < deadline, response.text
        await asyncio.sleep(0.1)


def test_liveness_route_is_public_and_starts_dead(lifespan_server):
    server, _ = lifespan_server
    # Like the auth suites, this client skips startup to isolate routing/auth:
    # never ready yet, so a rollout must not promote this replica.
    response = TestClient(server.app).get("/health/live")
    assert response.status_code == 503
    assert response.json() == {
        "status": "starting",
        "revision": "liveness-test-revision",
        "instance": "liveness-test-instance",
    }


def test_redis_outage_is_a_retryable_503_not_a_500(lifespan_server, monkeypatch):
    server, _ = lifespan_server
    import job

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))  # Bound but not listening: real ECONNREFUSED.
    closed = f"redis://127.0.0.1:{listener.getsockname()[1]}/0"
    monkeypatch.setattr(job, "_redis", aioredis.from_url(closed, socket_connect_timeout=1))
    try:
        response = TestClient(server.app, raise_server_exceptions=False).get(
            "/crawl/job/crawl_00000000000000000000000000000000",
            headers={"Authorization": "Bearer liveness-test-only-token"},
        )
    finally:
        listener.close()
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "30"
    assert response.json()["code"] == "redis_unavailable"


def test_redis_memory_full_is_a_retryable_503_not_a_500(lifespan_server, monkeypatch, offline_dns):
    server, _ = lifespan_server
    import job
    from test_crawl_job_redis_memory import redis_memory_full

    url = os.environ["REDIS_URL"]
    host = urlsplit(url).hostname
    offline_dns.set(host, host)  # Real Redis; the crawl target resolves offline.
    monkeypatch.setattr(job, "_redis", aioredis.from_url(url))
    with redis_memory_full(url):
        response = TestClient(server.app, raise_server_exceptions=False).post(
            "/llm/job", json={"url": "https://example.com", "q": "extract"},
            headers={"Authorization": "Bearer liveness-test-only-token"},
        )
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "30"
    assert response.json()["code"] == "redis_memory_full"


@pytest.mark.asyncio
async def test_resilient_client_rides_out_a_redis_replacement(server_module):
    # A redeployed Redis refuses connections for seconds; a command issued then
    # must complete once Redis is back instead of failing on the first refusal.
    async with redis_forwarder() as (url, restore):
        redis = resilient_redis_from_url(url)
        try:
            pending = asyncio.create_task(redis.set("replacement-probe", "kept"))
            await asyncio.sleep(1.5)
            assert not pending.done()
            await restore()
            assert await asyncio.wait_for(pending, timeout=5) is True
            assert await redis.get("replacement-probe") == b"kept"
        finally:
            await redis.delete("replacement-probe")
            await redis.aclose()


@pytest.mark.asyncio
async def test_lifespan_survives_redis_outage_and_recovers(lifespan_server, monkeypatch):
    server, browser_starts = lifespan_server
    async with redis_forwarder() as (url, restore):
        redis = resilient_redis_from_url(url)
        monkeypatch.setattr(server, "redis", redis)
        try:
            async with server.app.router.lifespan_context(server.app):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=server.app), base_url="http://test"
                ) as client:
                    live = await client.get("/health/live")
                    assert live.status_code == 503
                    assert live.json()["status"] == "starting"
                    health = await client.get("/health")
                    assert health.status_code == 503
                    assert health.json()["components"] == {"api": "unavailable"}
                    assert len(browser_starts) == 1
                    assert server.app.state.job_queue.started
                    assert not server.app.state.janitor.done()
                    assert server.app.state.egress_proxy is not None
                    # Let an actual connection failure reach the retry owner.
                    await asyncio.sleep(1.1)
                    assert (await client.get("/health/live")).status_code == 503
                    assert (await client.get("/health")).status_code == 503
                    await restore()
                    health = await wait_until_ready(client)
                    assert health.json()["components"] == {"api": "ready", "redis": "ready"}
                    assert len(browser_starts) == 1  # Recovery never restarts Chromium.
                    # Once ready, losing Redis fails readiness but never liveness.
                    listener = socket.socket()
                    listener.bind(("127.0.0.1", 0))
                    lost = aioredis.from_url(
                        f"redis://127.0.0.1:{listener.getsockname()[1]}/0",
                        socket_connect_timeout=1,
                    )
                    monkeypatch.setattr(server, "redis", lost)
                    try:
                        assert (await client.get("/health")).status_code == 503
                        live = await client.get("/health/live")
                        assert live.status_code == 200
                        assert live.json()["status"] == "alive"
                    finally:
                        monkeypatch.setattr(server, "redis", redis)
                        await lost.aclose()
                        listener.close()
            assert not server.app.state.readiness_checks_active
            assert server.app.state.readiness_initializer.done()
        finally:
            await redis.aclose()


@pytest.mark.asyncio
async def test_readiness_waits_for_monitor_load_and_cancels_retry(
    lifespan_server, monkeypatch
):
    server, _ = lifespan_server
    redis = resilient_redis_from_url(os.environ["REDIS_URL"])
    monkeypatch.setattr(server, "redis", redis)
    # PING succeeds, but GET fails with WRONGTYPE until the persisted data is fixed.
    key = "monitor:endpoint_stats"
    await redis.delete(key)
    await redis.lpush(key, "wrong-type")
    try:
        async with server.app.router.lifespan_context(server.app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server.app), base_url="http://test"
            ) as client:
                await asyncio.sleep(0.1)
                assert (await client.get("/health/live")).status_code == 503
                assert (await client.get("/health")).status_code == 503
                import monitor
                stats = monitor.get_monitor()
                await stats.track_request_start("during-outage", "/md", "https://example.com")
                await stats.track_request_end("during-outage", success=True)
                assert await redis.type(key) == b"list"  # No premature SET.
                await redis.set(key, '{"/md": {"count": 7}}')
                assert (await wait_until_ready(client)).status_code == 200
                assert stats.endpoint_stats["/md"]["count"] == 8

        # Shutdown while the retry owner is still waiting must cancel it.
        async with redis_forwarder() as (closed_url, _):
            unavailable = resilient_redis_from_url(closed_url)
            monkeypatch.setattr(server, "redis", unavailable)
            try:
                async with server.app.router.lifespan_context(server.app):
                    await asyncio.sleep(0.1)
                    retry = server.app.state.readiness_initializer
                    assert not retry.done()
                assert retry.cancelled()
            finally:
                await unavailable.aclose()
    finally:
        await redis.delete(key)
        await redis.aclose()


@pytest.mark.asyncio
async def test_unreadable_monitor_blob_does_not_block_readiness(lifespan_server, monkeypatch):
    server, _ = lifespan_server
    redis = resilient_redis_from_url(os.environ["REDIS_URL"])
    monkeypatch.setattr(server, "redis", redis)
    key = "monitor:endpoint_stats"
    await redis.set(key, "{not json")
    try:
        async with server.app.router.lifespan_context(server.app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server.app), base_url="http://test"
            ) as client:
                assert (await wait_until_ready(client)).status_code == 200
                assert (await client.get("/health/live")).status_code == 200
    finally:
        await redis.delete(key)
        await redis.aclose()


@pytest.mark.asyncio
async def test_job_worker_waits_for_redis_instead_of_exiting():
    """A worker started during a Redis outage resumes in-process once it returns."""
    from crawl_job_worker import CrawlJobWorker
    from redis.exceptions import ConnectionError as RedisConnectionError

    outcomes = [RedisConnectionError("Error 111"), RedisConnectionError("Error 111"), None]
    claimed = asyncio.Event()

    class Queue:
        async def ensure_group(self):
            outcome = outcomes.pop(0)
            if outcome is not None:
                raise outcome

        async def claim_stale(self, _consumer):
            claimed.set()
            await asyncio.Event().wait()

    worker = CrawlJobWorker(Queue(), {}, "worker-a", crawl=None, webhook_service=object())
    running = asyncio.create_task(worker.run())
    try:
        await asyncio.wait_for(claimed.wait(), timeout=10)
        assert not running.done()
        assert outcomes == []
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)


@pytest.mark.asyncio
async def test_job_worker_loops_warn_on_transient_redis_timeouts_and_escalate_at_cap(
    monkeypatch, caplog
):
    """Transient Redis timeouts back off to cap, escalate at cap, and reset after recovery."""
    import crawl_job_worker
    from crawl_job_worker import CrawlJobWorker
    from redis.exceptions import TimeoutError as RedisTimeoutError

    monkeypatch.setattr(crawl_job_worker, "_REDIS_BACKOFF_CAP_SECONDS", 4.0)
    monkeypatch.setattr(crawl_job_worker.random, "uniform", lambda _low, high: high)
    real_sleep = asyncio.sleep
    sleeps = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr(crawl_job_worker.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(crawl_job_worker, "reap_idle_consumers", lambda _q: real_sleep(0))

    crawl_reads = 0
    outbox_reads = 0
    crawl_done = asyncio.Event()
    outbox_done = asyncio.Event()

    class Settings:
        lease_seconds = 10
        read_block_ms = 50

    class Queue:
        settings = Settings()

        async def ensure_group(self):
            return None

        async def claim_stale(self, _consumer):
            return []

        async def pending_outbox(self, _consumer):
            return []

        async def read_new(self, _consumer):
            nonlocal crawl_reads
            crawl_reads += 1
            if crawl_reads in (1, 2, 4):
                raise RedisTimeoutError("Timeout connecting to server")
            if crawl_reads == 3:
                return []
            crawl_done.set()
            await asyncio.Event().wait()

        async def read_outbox(self, _consumer):
            nonlocal outbox_reads
            outbox_reads += 1
            if outbox_reads in (1, 2, 3, 4, 6):
                raise RedisTimeoutError("Timeout reading outbox")
            if outbox_reads == 5:
                return []
            outbox_done.set()
            await asyncio.Event().wait()

    caplog.set_level(logging.WARNING, logger="crawl_job_worker")
    worker = CrawlJobWorker(Queue(), {}, "worker-a", crawl=None, webhook_service=object())
    running = asyncio.create_task(worker.run())
    try:
        await asyncio.wait_for(asyncio.gather(crawl_done.wait(), outbox_done.wait()), timeout=5)
        warnings = [r for r in caplog.records if r.name == "crawl_job_worker" and r.levelno == logging.WARNING]
        errors = [r for r in caplog.records if r.name == "crawl_job_worker" and r.levelno >= logging.ERROR]
        # crawl_loop: 1.0(W), 2.0(W), recover, 1.0(W); outbox_loop: 1.0(W), 2.0(W), 4.0(E), 4.0(E), recover, 1.0(W)
        assert len(warnings) == 6
        assert all(r.exc_info is None for r in warnings)
        assert len(errors) == 2
        assert all(r.exc_info is not None and r.exc_info[0] is RedisTimeoutError for r in errors)
        backoff_sleeps = [s for s in sleeps if s >= 1.0]
        assert backoff_sleeps.count(1.0) == 4
        assert backoff_sleeps.count(2.0) == 2
        assert backoff_sleeps.count(4.0) == 2
        assert max(backoff_sleeps) == 4.0
    finally:
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)


@pytest.mark.asyncio
async def test_health_recovers_from_single_hung_pooled_redis_connection(
    lifespan_server, monkeypatch
):
    """A single blackholed pooled TCP socket must be evicted and retried within /health's 2s budget."""
    server, _ = lifespan_server
    real_target = urlsplit(os.environ["REDIS_URL"])
    connection_num = 0
    hung_pings = 0
    armed = False
    servers: list[asyncio.Server] = []
    client_writers: list[asyncio.StreamWriter] = []

    async def handle_proxy(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal connection_num, hung_pings, armed
        connection_num += 1
        client_writers.append(writer)
        upstream_reader, upstream_writer = await asyncio.open_connection(
            real_target.hostname, real_target.port or 6379
        )

        async def up_to_down():
            while data := await upstream_reader.read(65536):
                writer.write(data)
                await writer.drain()

        async def down_to_up():
            nonlocal armed, hung_pings
            while data := await reader.read(65536):
                if armed and b"PING" in data.upper():
                    armed = False
                    hung_pings += 1
                    await asyncio.Event().wait()  # hang silently until caller disconnects
                upstream_writer.write(data)
                await upstream_writer.drain()

        tasks = [asyncio.create_task(up_to_down()), asyncio.create_task(down_to_up())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            writer.close()
            upstream_writer.close()

    proxy = await asyncio.start_server(handle_proxy, "127.0.0.1", 0)
    servers.append(proxy)
    port = proxy.sockets[0].getsockname()[1]
    proxy_url = urlunsplit(real_target._replace(netloc=f"127.0.0.1:{port}"))
    redis = resilient_redis_from_url(proxy_url, max_connections=2)
    monkeypatch.setattr(server, "redis", redis)
    try:
        async with server.app.router.lifespan_context(server.app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server.app), base_url="http://test"
            ) as client:
                await wait_until_ready(client)
                armed = True
                health = await client.get("/health")
                assert health.status_code == 200
                assert health.json()["components"] == {"api": "ready", "redis": "ready"}
                assert hung_pings == 1
                assert connection_num >= 2
    finally:
        await redis.aclose()
        for w in client_writers:
            w.close()
        for s in servers:
            s.close()
            await s.wait_closed()
