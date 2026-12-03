"""A cancelled batch must not leave its per-URL crawls running detached.

`MemoryAdaptiveDispatcher.run_urls` creates one task per URL and waits on them with
`asyncio.wait`, which - unlike `asyncio.gather` - does not propagate the caller's
cancellation to them. When the caller is cancelled - a wall-clock deadline on /crawl, or a
client disconnect - those tasks used to survive the `finally`, each still holding a
Playwright page and browser context that nothing would ever release. On a
memory-pressured server that is the exact condition producing the most
cancellations, so the leak compounds under the load that causes it.
"""

import asyncio
from collections.abc import AsyncGenerator
from pathlib import Path
from types import SimpleNamespace

import pytest
from anyio import CancelScope

from crawl4ai.async_configs import BrowserConfig, CrawlerRunConfig
from crawl4ai.async_dispatcher import MemoryAdaptiveDispatcher
from crawl4ai.async_webcrawler import AsyncWebCrawler
from crawl4ai.components.crawler_monitor import CrawlerMonitor
from crawl4ai.deep_crawling.base_strategy import DeepCrawlDecorator
from crawl4ai.deep_crawling.bfs_strategy import BFSDeepCrawlStrategy
from crawl4ai.deep_crawling.dfs_strategy import DFSDeepCrawlStrategy
from crawl4ai.proxy_strategy import ProxyConfig, RoundRobinProxyStrategy

URLS = ["https://a.test", "https://b.test"]


def _hanging(dispatcher):
    """Make every per-URL crawl hang so cancellation is what ends the batch."""
    dispatcher.started = []

    async def crawl_url(url, config, task_id, *args, **kwargs):
        dispatcher.started.append(asyncio.current_task())
        await asyncio.Event().wait()  # never set

    dispatcher.crawl_url = crawl_url
    return dispatcher


async def _cancel_mid_batch(dispatcher, coro):
    task = asyncio.create_task(coro)
    for _ in range(2000):
        if len(dispatcher.started) == len(URLS):
            break
        await asyncio.sleep(0)
    assert len(dispatcher.started) == len(URLS), "per-URL tasks never started"

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    for started in dispatcher.started:
        assert started.done(), "a per-URL crawl outlived its cancelled batch"


@pytest.mark.asyncio
async def test_memory_adaptive_cancels_its_url_tasks(monkeypatch):
    d = _hanging(MemoryAdaptiveDispatcher(check_interval=0.01))
    # Keep the batch out of memory-pressure mode without polling real memory.
    monkeypatch.setattr(d, "_memory_monitor_task", lambda: asyncio.sleep(3600))
    await _cancel_mid_batch(d, d.run_urls(URLS, None, None))


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["direct", "per_seed", "bfs", "dfs"])
async def test_closing_crawler_stream_waits_for_sibling_before_proxy_release(monkeypatch, mode):
    sibling_started = asyncio.Event()
    cleanup_started = asyncio.Event()
    allow_cleanup = asyncio.Event()
    cleaned = asyncio.Event()
    released = asyncio.Event()
    dispatcher = MemoryAdaptiveDispatcher(max_session_permit=2, check_interval=0.01)
    monkeypatch.setattr(dispatcher, "_memory_monitor_task", lambda: asyncio.sleep(3600))

    async def crawl_url(url, config, task_id, *args):
        if url == URLS[1]:
            sibling_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleanup_started.set()
                await allow_cleanup.wait()
                cleaned.set()
        await sibling_started.wait()
        return SimpleNamespace(
            result=SimpleNamespace(url=url, success=True, links={"internal": []}, metadata={}), task_id=task_id,
            memory_usage=0, peak_memory=0, start_time=0, end_time=0,
            error_message="",
        )

    async def release_session(session_id):
        assert cleaned.is_set()
        released.set()

    dispatcher.crawl_url = crawl_url
    config = SimpleNamespace(
        deep_crawl_strategy=None, stream=True, proxy_session_id="session",
        proxy_session_auto_release=True,
        proxy_rotation_strategy=SimpleNamespace(release_session=release_session),
    )
    crawler = SimpleNamespace(logger=SimpleNamespace(info=lambda **kwargs: None))
    children = []
    if mode == "per_seed":
        async def arun(url, config):
            return await AsyncWebCrawler.arun_many(crawler, URLS, config=config.inner, dispatcher=dispatcher)
        crawler.arun = arun
        outer_config = SimpleNamespace(deep_crawl_strategy=True, stream=True, inner=config)
        stream = await AsyncWebCrawler.arun_many(crawler, [URLS[0]], config=outer_config)
    elif mode in ("bfs", "dfs"):
        async def arun_many(urls, config):
            child = await AsyncWebCrawler.arun_many(crawler, URLS, config=config, dispatcher=dispatcher)
            children.append(child)
            return child

        async def original_arun(url, config):
            raise AssertionError("deep crawl should use the strategy")

        crawler.arun_many = arun_many
        strategy = BFSDeepCrawlStrategy(max_depth=0) if mode == "bfs" else DFSDeepCrawlStrategy(max_depth=0)
        outer_config = SimpleNamespace(deep_crawl_strategy=strategy, stream=True, clone=lambda **kwargs: config)
        stream = await DeepCrawlDecorator(crawler)(original_arun)(URLS[0], config=outer_config)
    else:
        stream = await AsyncWebCrawler.arun_many(crawler, URLS, config=config, dispatcher=dispatcher)

    await anext(stream)
    closing = asyncio.create_task(stream.aclose())
    try:
        await asyncio.wait_for(cleanup_started.wait(), timeout=1)
        assert not closing.done()
        assert not released.is_set()
    finally:
        allow_cleanup.set()
        await asyncio.wait_for(asyncio.gather(closing, return_exceptions=True), timeout=2)
    closing.result()
    assert cleaned.is_set()
    assert released.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("per_seed", [False, True])
@pytest.mark.parametrize("level_cancel", [False, True], ids=["task-cancel", "cancel-scope"])
async def test_cancelled_stream_close_waits_for_sibling_and_proxy_release(monkeypatch, per_seed, level_cancel):
    sibling_started = asyncio.Event()
    cleanup_started = asyncio.Event()
    allow_cleanup = asyncio.Event()
    cleaned = asyncio.Event()
    released = asyncio.Event()
    dispatcher = MemoryAdaptiveDispatcher(max_session_permit=2, check_interval=0.01)
    monkeypatch.setattr(dispatcher, "_memory_monitor_task", lambda: asyncio.Event().wait())

    async def crawl_url(url, config, task_id, *args):
        if url == URLS[1]:
            sibling_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleanup_started.set()
                await allow_cleanup.wait()
                cleaned.set()
        await sibling_started.wait()
        return SimpleNamespace(
            result=SimpleNamespace(metadata={}), task_id=task_id,
            memory_usage=0, peak_memory=0, start_time=0, end_time=0,
            error_message="",
        )

    async def release_session(session_id):
        assert cleaned.is_set()
        released.set()

    dispatcher.crawl_url = crawl_url
    config = SimpleNamespace(
        deep_crawl_strategy=None, stream=True, proxy_session_id="session",
        proxy_session_auto_release=True,
        proxy_rotation_strategy=SimpleNamespace(release_session=release_session),
    )
    crawler = SimpleNamespace(logger=SimpleNamespace(info=lambda **kwargs: None))
    if per_seed:
        async def arun(url, config):
            return await AsyncWebCrawler.arun_many(crawler, URLS, config=config.inner, dispatcher=dispatcher)
        crawler.arun = arun
        outer_config = SimpleNamespace(deep_crawl_strategy=True, stream=True, inner=config)
        stream = await AsyncWebCrawler.arun_many(crawler, [URLS[0]], config=outer_config)
    else:
        stream = await AsyncWebCrawler.arun_many(crawler, URLS, config=config, dispatcher=dispatcher)

    assert isinstance(stream, AsyncGenerator)
    scope = CancelScope()

    async def close_stream() -> None:
        with scope:
            await stream.aclose()

    await anext(stream)
    closing = asyncio.create_task(close_stream())
    try:
        await asyncio.wait_for(cleanup_started.wait(), timeout=1)
        if level_cancel:
            scope.cancel()
        for _ in range(2):
            if not level_cancel:
                closing.cancel()
            turn = asyncio.Event()
            asyncio.get_running_loop().call_soon(turn.set)
            await turn.wait()
            assert not closing.done()
            assert not cleaned.is_set()
            assert not released.is_set()
        if level_cancel:
            assert closing.cancelling() <= 1, "cancel scope kept waking the blocked cleanup join"
    finally:
        allow_cleanup.set()
        outcome = await asyncio.wait_for(asyncio.gather(closing, return_exceptions=True), timeout=2)
    if level_cancel:
        assert outcome == [None]
        assert scope.cancelled_caught
    else:
        assert isinstance(outcome[0], asyncio.CancelledError)
    assert cleaned.is_set()
    assert released.is_set()


@pytest.fixture
def unstarted_crawler(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> AsyncWebCrawler:
    monkeypatch.setenv("CRAWL4_AI_BASE_DIRECTORY", str(tmp_path))
    return AsyncWebCrawler(config=BrowserConfig(verbose=False), base_directory=str(tmp_path))


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["batch", "stream"])
async def test_cancel_during_sticky_proxy_release_returns_ownership(
    unstarted_crawler: AsyncWebCrawler, stream: bool,
) -> None:
    release_started = asyncio.Event()
    allow_release = asyncio.Event()

    class PausedRelease(RoundRobinProxyStrategy):
        async def release_session(self, session_id: str) -> None:
            release_started.set()
            await allow_release.wait()
            await super().release_session(session_id)

    proxy = ProxyConfig(server="http://proxy.test:8080")
    strategy = PausedRelease(proxies=[proxy])
    session_id = "sticky-session"
    assert await strategy.get_proxy_for_session(session_id) is proxy
    config = CrawlerRunConfig(
        stream=stream,
        proxy_session_id=session_id,
        proxy_session_auto_release=True,
        proxy_rotation_strategy=strategy,
    )

    async def crawl() -> None:
        results = await unstarted_crawler.arun_many([], config=config)
        if stream:
            assert isinstance(results, AsyncGenerator)
            await anext(results, None)

    crawling = asyncio.create_task(crawl())
    try:
        await asyncio.wait_for(release_started.wait(), timeout=1)
        crawling.cancel()
    finally:
        allow_release.set()
        outcome = await asyncio.wait_for(asyncio.gather(crawling, return_exceptions=True), timeout=2)
    assert isinstance(outcome[0], asyncio.CancelledError)
    assert strategy.get_session_proxy(session_id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["batch", "stream"])
async def test_partial_monitor_start_is_stopped(
    monkeypatch: pytest.MonkeyPatch, unstarted_crawler: AsyncWebCrawler, stream: bool,
) -> None:
    class PartiallyStartedMonitor(CrawlerMonitor):
        def start(self) -> None:
            super().start()
            raise RuntimeError("monitor failed to start")

    monitor = PartiallyStartedMonitor(enable_ui=False)
    dispatcher = MemoryAdaptiveDispatcher(monitor=monitor)
    finish_monitor = asyncio.Event()
    monkeypatch.setattr(dispatcher, "_memory_monitor_task", finish_monitor.wait)
    config = CrawlerRunConfig(stream=stream)
    try:
        with pytest.raises(RuntimeError, match="monitor failed to start"):
            if stream:
                await anext(dispatcher.run_urls_stream([], unstarted_crawler, config))
            else:
                await dispatcher.run_urls([], unstarted_crawler, config)
        assert not monitor.is_running
    finally:
        finish_monitor.set()
