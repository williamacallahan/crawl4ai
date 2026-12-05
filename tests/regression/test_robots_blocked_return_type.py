"""
Regression guard for the contract that AsyncWebCrawler.arun()'s robots.txt
blocked branch returns a CrawlResultContainer (like every other return path),
not a bare CrawlResult.

The bug history: the blocked branch (added before the CrawlResultContainer
refactor) was overlooked when every other return path in arun was wrapped.
Attribute access (result.success) coincidentally worked on both types, so
the divergence only manifested for callers that treat the return value as a
sequence (results[0], len(results), for r in results, async for r in results)
— patterns used by the bundled server (results[0].success) and by the
tutorial example (async for). These tests pin the contract so a future
refactor cannot silently reintroduce the bare-CrawlResult branch.

The local origins exercise publisher rules and count requests at the final
URL separately from robots.txt reads.
"""

import asyncio
import socket
from collections import Counter
from contextlib import asynccontextmanager

import pytest
from aiohttp import web

from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig
from crawl4ai.cache_context import CacheMode
from crawl4ai.models import CrawlResult, CrawlResultContainer

pytestmark = pytest.mark.browser


# Running as root in CI requires --no-sandbox; harmless elsewhere.
_BROWSER_CONFIG = BrowserConfig(
    headless=True, verbose=False, extra_args=["--no-sandbox"]
)

_BLOCKING_ROBOTS = "User-agent: *\nDisallow: /\n"
_ALLOWING_ROBOTS = "User-agent: *\nAllow: /\n"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _index_page(agent):
    paras = "".join(
        f"<p>Paragraph number {i} with some real sentences.</p>"
        for i in range(20)
    )
    return web.Response(
        text=(
            "<html><head><title>Test Page</title></head><body>"
            f"<h1>Hello World</h1>{paras}"
            f"<p id=\"agent\">{agent}</p></body></html>"
        ),
        content_type="text/html",
    )


async def _start_server(port: int, robots_body: str):
    """Start a server with /robots.txt and a substantial HTML index page."""
    app = web.Application()

    async def robots(_):
        return web.Response(text=robots_body, content_type="text/plain")

    async def index(req):
        return _index_page(req.headers.get("User-Agent"))

    app.router.add_get("/robots.txt", robots)
    app.router.add_get("/", index)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", port)
    await site.start()
    return runner


def _blocked_config():
    return CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS, check_robots_txt=True, verbose=False
    )


# ---------------------------------------------------------------------------
# Contract: arun() returns CrawlResultContainer on the robots-blocked branch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_robots_blocked_returns_crawl_result_container():
    """The blocked branch must wrap its CrawlResult in a CrawlResultContainer,
    matching the fresh-fetch, cache-hit, and exception return paths in arun.
    Before the fix this branch returned a bare CrawlResult, breaking the
    declared -> CrawlResultContainer contract."""
    port = _free_port()
    runner = await _start_server(port, _BLOCKING_ROBOTS)
    try:
        url = f"http://127.0.0.1:{port}/"
        async with AsyncWebCrawler(config=_BROWSER_CONFIG) as crawler:
            crawler.robots_parser.clear_cache()
            result = await crawler.arun(url=url, config=_blocked_config())
            assert isinstance(result, CrawlResultContainer), (
                f"Expected CrawlResultContainer, got {type(result).__name__}"
            )
            assert not isinstance(result, CrawlResult), (
                "robots-blocked branch returned bare CrawlResult (regression)"
            )
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_robots_blocked_supports_sequence_protocol():
    """The blocked-branch container must support indexing, len, sync iteration,
    and async iteration. These are the patterns the bundled server (results[0])
    and the tutorial example (async for) rely on; on a bare CrawlResult each
    raises TypeError (or, for `for r in result`, silently yields Pydantic
    field tuples instead of CrawlResult objects)."""
    port = _free_port()
    runner = await _start_server(port, _BLOCKING_ROBOTS)
    try:
        url = f"http://127.0.0.1:{port}/"
        async with AsyncWebCrawler(config=_BROWSER_CONFIG) as crawler:
            crawler.robots_parser.clear_cache()
            results = await crawler.arun(url=url, config=_blocked_config())
            assert len(results) == 1
            assert isinstance(results[0], CrawlResult)
            assert isinstance(results[-1], CrawlResult)
            iter_items = list(results)
            assert len(iter_items) == 1 and isinstance(iter_items[0], CrawlResult)
            async_iter_items = [r async for r in results]
            assert len(async_iter_items) == 1
            assert isinstance(async_iter_items[0], CrawlResult)
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_robots_blocked_result_payload():
    """The wrapped CrawlResult must carry the documented blocked payload:
    success=False, status_code=403, the robots error message, the
    X-Robots-Status response header, empty html, and the requested url."""
    port = _free_port()
    runner = await _start_server(port, _BLOCKING_ROBOTS)
    try:
        url = f"http://127.0.0.1:{port}/"
        async with AsyncWebCrawler(config=_BROWSER_CONFIG) as crawler:
            crawler.robots_parser.clear_cache()
            r = await crawler.arun(url=url, config=_blocked_config())
            # Attribute access works on both container (proxied) and bare model,
            # but pin it here so a future change to the proxy can't slip through.
            assert r.success is False
            assert r.status_code == 403
            assert r.error_message == "Access denied by robots.txt"
            assert r.response_headers["X-Robots-Status"] == "Blocked by robots.txt"
            assert r.html == ""
            assert r.url == url
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_robots_allowed_path_still_returns_crawl_result_container():
    """Regression: when robots.txt allows the crawl, arun() must take the
    fresh-fetch path and still return a CrawlResultContainer."""
    port = _free_port()
    runner = await _start_server(port, _ALLOWING_ROBOTS)
    try:
        url = f"http://127.0.0.1:{port}/"
        async with AsyncWebCrawler(config=_BROWSER_CONFIG) as crawler:
            crawler.robots_parser.clear_cache()
            result = await crawler.arun(url=url, config=_blocked_config())
            assert isinstance(result, CrawlResultContainer)
            assert result.success is True
    finally:
        await runner.cleanup()


_DENY_ALTERNATE_ROBOTS = (
    "User-agent: Alternate\nDisallow: /\n\nUser-agent: *\nAllow: /\n"
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "persistent, headers, sent",
    [
        # An isolated context sends the crawl's own user_agent (blocked).
        (False, {}, None),
        # A persistent browser ignores it and sends its launch agent...
        (True, {}, "BrowserDefault/1"),
        # ...or a configured User-Agent header, in any casing.
        (True, {"user-agent": "Alternate/1"}, None),
        (True, {"user-agent": "Allowed/1"}, "Allowed/1"),
    ],
)
async def test_robots_checks_the_agent_the_crawl_sends(persistent, headers, sent, tmp_path):
    """robots.txt is judged under the agent the request goes out with, so
    rules denying Alternate block exactly the crawls that send it."""
    port = _free_port()
    runner = await _start_server(port, _DENY_ALTERNATE_ROBOTS)
    browser_config = BrowserConfig(
        headless=True,
        verbose=False,
        extra_args=["--no-sandbox"],
        user_agent="BrowserDefault/1",
        headers=dict(headers),
        use_persistent_context=persistent,
        user_data_dir=str(tmp_path / "profile") if persistent else None,
    )
    try:
        async with AsyncWebCrawler(config=browser_config) as crawler:
            crawler.robots_parser.clear_cache()
            result = await crawler.arun(
                url=f"http://127.0.0.1:{port}/",
                config=CrawlerRunConfig(
                    cache_mode=CacheMode.BYPASS,
                    check_robots_txt=True,
                    user_agent="Alternate/1",
                    verbose=False,
                ),
            )
            if sent is None:
                assert result.status_code == 403
            else:
                assert result.success is True
                assert f'<p id="agent">{sent}</p>' in result.html
    finally:
        await runner.cleanup()


@asynccontextmanager
async def _counted_origin(
    *, cross_origin=None, policy_entered=None, release_policy=None, retry_after=None,
    policy_redirect=None, document_requested=None,
):
    hits = Counter()

    async def serve(request):
        path = request.path
        hits[path] += 1
        if path == "/robots.txt":
            if policy_redirect is not None:
                return web.Response(status=302, headers={"Location": policy_redirect})
            if retry_after is not None:
                return web.Response(status=503, headers={"Retry-After": retry_after})
            if policy_entered is not None and release_policy is not None:
                policy_entered.set()
                await release_policy.wait()
            return web.Response(text="User-agent: *\nDisallow: /denied\n")
        if path.startswith("/same/"):
            return web.Response(status=302, headers={"Location": path.removeprefix("/same")})
        if path.startswith("/cross/") and cross_origin is not None:
            return web.Response(
                status=302, headers={"Location": cross_origin + path.removeprefix("/cross")}
            )
        if document_requested is not None:
            document_requested.set()
        return _index_page(request.headers.get("User-Agent"))

    app = web.Application()
    app.router.add_get("/{path:.*}", serve)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        host, port = runner.addresses[0]
        yield f"http://{host}:{port}", hits
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["initial", "same", "cross"])
@pytest.mark.parametrize("allowed", [False, True], ids=["denied", "allowed"])
async def test_robots_policy_checks_each_navigation_before_sending_it(
    route, allowed, tmp_path, monkeypatch
):
    monkeypatch.setenv("CRAWL4_AI_BASE_DIRECTORY", str(tmp_path))
    destination = "/allowed" if allowed else "/denied"
    seed = destination if route == "initial" else f"/{route}{destination}"
    async with _counted_origin() as (target_origin, target_hits):
        async with _counted_origin(cross_origin=target_origin) as (origin, hits):
            # Production also uses request routing for asset limits.
            async with AsyncWebCrawler(config=_BROWSER_CONFIG.clone(text_mode=True)) as crawler:
                result = await crawler.arun(url=origin + seed, config=_blocked_config())

            destination_hits = target_hits if route == "cross" else hits
            if route != "initial":
                assert hits[seed] == 1
            assert destination_hits[destination] == int(allowed)
            assert destination_hits["/robots.txt"] == 1
            if allowed:
                assert result.success is True
                assert "Hello World" in result.html
            else:
                assert result.success is False
                assert result.status_code == 403
                assert result.response_headers["X-Robots-Status"] == "Blocked by robots.txt"


@pytest.mark.asyncio
async def test_cancelled_redirect_does_not_release_the_paused_document(tmp_path, monkeypatch):
    monkeypatch.setenv("CRAWL4_AI_BASE_DIRECTORY", str(tmp_path))
    policy_entered, release_policy = asyncio.Event(), asyncio.Event()
    document_requested = asyncio.Event()
    async with _counted_origin(
        policy_entered=policy_entered, release_policy=release_policy,
        document_requested=document_requested,
    ) as (target_origin, target_hits):
        async with _counted_origin(cross_origin=target_origin) as (origin, hits):
            async with AsyncWebCrawler(config=_BROWSER_CONFIG) as crawler:
                async def finish_policy_during_teardown(*_):
                    # An allow response can arrive while browser termination is pending.
                    release_policy.set()
                    with pytest.raises(TimeoutError):
                        await asyncio.wait_for(document_requested.wait(), timeout=1)

                monkeypatch.setattr(crawler.crawler_strategy, "_terminate_page", finish_policy_during_teardown)
                task = asyncio.create_task(crawler.arun(
                    url=f"{origin}/cross/allowed", config=_blocked_config(),
                ))
                try:
                    await asyncio.wait_for(policy_entered.wait(), timeout=5)
                    assert hits["/cross/allowed"] == 1
                finally:
                    task.cancel()
                    try:
                        with pytest.raises(asyncio.CancelledError):
                            await task
                    finally:
                        release_policy.set()
                assert target_hits["/allowed"] == 0
                control = await crawler.arun(url=f"{target_origin}/allowed", config=_blocked_config())
                assert control.success is True
                assert target_hits["/allowed"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_after, expected", [("90", "90"), ("invalid ✓", None)])
async def test_redirect_policy_outage_keeps_only_valid_retry_after(
    tmp_path, monkeypatch, retry_after, expected,
):
    monkeypatch.setenv("CRAWL4_AI_BASE_DIRECTORY", str(tmp_path))
    async with _counted_origin(retry_after=retry_after) as (target_origin, target_hits):
        async with _counted_origin(cross_origin=target_origin) as (origin, hits):
            async with AsyncWebCrawler(config=_BROWSER_CONFIG) as crawler:
                result = await crawler.arun(url=f"{origin}/cross/allowed", config=_blocked_config())
    assert hits["/cross/allowed"] == 1
    assert target_hits["/robots.txt"] == 1
    assert target_hits["/allowed"] == 0
    assert result.success is False
    assert result.status_code == 503
    assert result.response_headers["X-Robots-Status"] == "Unavailable"
    assert result.response_headers.get("Retry-After") == expected


@pytest.mark.asyncio
async def test_robots_redirect_cannot_request_the_document_outside_the_guard(tmp_path, monkeypatch):
    monkeypatch.setenv("CRAWL4_AI_BASE_DIRECTORY", str(tmp_path))
    async with _counted_origin(policy_redirect="/denied") as (origin, hits):
        async with AsyncWebCrawler(config=_BROWSER_CONFIG) as crawler:
            result = await crawler.arun(url=f"{origin}/denied", config=_blocked_config())
    assert hits["/robots.txt"] == 1
    assert hits["/denied"] == 0
    assert result.status_code == 503
    assert result.response_headers["X-Robots-Status"] == "Unavailable"
