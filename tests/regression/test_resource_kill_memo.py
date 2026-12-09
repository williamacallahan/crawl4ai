"""A page the watchdog killed a renderer for is not re-rendered inside the window."""

from unittest.mock import AsyncMock

import pytest

from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig
from crawl4ai.async_crawler_strategy import RendererResourceLimitError
from crawl4ai.browser_manager import RendererKill
from crawl4ai.cache_context import CacheMode
from crawl4ai.models import AsyncCrawlResponse
from crawl4ai.resource_kill_memo import ResourceKillMemo

URL = "https://heavy.example.test/page"


def _kill() -> RendererResourceLimitError:
    return RendererResourceLimitError(RendererKill(10, "rss", 42, 1234, 900000000, 805306368))


def _crawler(tmp_path) -> AsyncWebCrawler:
    crawler = AsyncWebCrawler(config=BrowserConfig(verbose=False), base_directory=str(tmp_path))
    crawler.ready = True
    return crawler


def _config() -> CrawlerRunConfig:
    return CrawlerRunConfig(cache_mode=CacheMode.DISABLED, word_count_threshold=0)


@pytest.mark.asyncio
async def test_repeat_of_a_killed_page_fails_without_rendering(tmp_path, monkeypatch):
    crawler = _crawler(tmp_path)
    render = AsyncMock(side_effect=_kill())
    monkeypatch.setattr(crawler.crawler_strategy, "crawl", render)
    first = await crawler.arun(URL, _config())
    second = await crawler.arun(URL + "#section", _config())
    assert render.await_count == 1
    for result in (first, second):
        assert not result.success and "renderer_memory_limit" in result.error_message


@pytest.mark.asyncio
async def test_other_pages_still_render(tmp_path, monkeypatch):
    crawler = _crawler(tmp_path)
    page = AsyncCrawlResponse(html="<html><body>" + "<p>Real article text for the page.</p>" * 40 + "</body></html>", response_headers={}, status_code=200)
    render = AsyncMock(side_effect=[_kill(), page])
    monkeypatch.setattr(crawler.crawler_strategy, "crawl", render)
    await crawler.arun(URL, _config())
    other = await crawler.arun("https://other.example.test/", _config())
    assert render.await_count == 2 and other.success


def test_memo_forgets_a_kill_after_its_window_and_keeps_the_first_expiry():
    now = [0.0]
    memo: ResourceKillMemo[str] = ResourceKillMemo(window_seconds=10, clock=lambda: now[0])
    memo.record(URL, "first")
    now[0] = 6
    memo.record(URL, "repeat")
    assert memo.lookup(URL) == "first"
    now[0] = 10
    assert memo.lookup(URL) is None
