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
from types import SimpleNamespace

import pytest

from crawl4ai.async_webcrawler import AsyncWebCrawler
from crawl4ai.async_dispatcher import MemoryAdaptiveDispatcher
from crawl4ai.deep_crawling.base_strategy import DeepCrawlDecorator
from crawl4ai.deep_crawling.bfs_strategy import BFSDeepCrawlStrategy
from crawl4ai.deep_crawling.dfs_strategy import DFSDeepCrawlStrategy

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
async def test_cancelled_stream_close_waits_for_sibling_and_proxy_release(monkeypatch, per_seed):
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

    await anext(stream)
    closing = asyncio.create_task(stream.aclose())
    try:
        await asyncio.wait_for(cleanup_started.wait(), timeout=1)
        for _ in range(2):
            closing.cancel()
            turn = asyncio.Event()
            asyncio.get_running_loop().call_soon(turn.set)
            await turn.wait()
            assert not closing.done()
            assert not cleaned.is_set()
            assert not released.is_set()
    finally:
        allow_cleanup.set()
        outcome = await asyncio.wait_for(asyncio.gather(closing, return_exceptions=True), timeout=2)
    assert isinstance(outcome[0], asyncio.CancelledError)
    assert cleaned.is_set()
    assert released.is_set()
