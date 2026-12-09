"""A page the watchdog killed a renderer for is not re-rendered inside the window."""

import gc
import weakref
from unittest.mock import AsyncMock

import pytest

from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig
from crawl4ai.async_crawler_strategy import RendererResourceLimitError
from crawl4ai.browser_manager import RendererKill
from crawl4ai.cache_context import CacheMode
from crawl4ai.models import AsyncCrawlResponse
from crawl4ai.resource_kill_memo import MAX_ENTRIES, KilledRender, ResourceKillMemo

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


@pytest.mark.asyncio
async def test_replay_carries_the_original_failure_telemetry(tmp_path, monkeypatch):
    crawler = _crawler(tmp_path)
    original = _kill()
    original.failure_telemetry = {"proxy": "direct", "hop": "renderer"}
    monkeypatch.setattr(crawler.crawler_strategy, "crawl", AsyncMock(side_effect=original))
    first = await crawler.arun(URL, _config())
    replay = await crawler.arun(URL, _config())
    assert replay.failure_telemetry == first.failure_telemetry
    assert replay.failure_telemetry["proxy"] == "direct"


@pytest.mark.asyncio
async def test_a_kill_keeps_no_page_state_alive(tmp_path, monkeypatch):
    crawler = _crawler(tmp_path)

    class PageState:
        pass

    witnesses: list[weakref.ref] = []

    async def render(*_args, **_kwargs):
        page_content = PageState()  # a frame local the exception's traceback would pin
        witnesses.append(weakref.ref(page_content))
        raise _kill()

    monkeypatch.setattr(crawler.crawler_strategy, "crawl", render)
    await crawler.arun(URL, _config())
    gc.collect()
    assert witnesses and witnesses[0]() is None


@pytest.mark.asyncio
async def test_raw_payloads_are_never_remembered(tmp_path, monkeypatch):
    crawler = _crawler(tmp_path)
    page = AsyncCrawlResponse(html="<html><body>" + "<p>Real article text for the page.</p>" * 40 + "</body></html>", response_headers={}, status_code=200)
    render = AsyncMock(side_effect=[_kill(), page])
    monkeypatch.setattr(crawler.crawler_strategy, "crawl", render)
    killed = await crawler.arun("raw:<html><style>a{color:#fff}</style>A", _config())
    other = await crawler.arun("raw:<html><style>a{color:#fff}</style>B", _config())
    assert not killed.success
    assert render.await_count == 2 and other.success


def _killed() -> KilledRender:
    return KilledRender(_kill().kill, None, None)


@pytest.mark.parametrize("url", ["raw:<html>A", "raw://<html>A", "file:///tmp/a.html"])
def test_memo_ignores_caller_supplied_content_urls(url):
    memo: ResourceKillMemo[KilledRender] = ResourceKillMemo()
    memo.record(url, _killed())
    assert memo.lookup(url) is None


def test_recording_purges_expired_entries_of_other_urls():
    now = [0.0]
    memo: ResourceKillMemo[str] = ResourceKillMemo(window_seconds=10, clock=lambda: now[0])
    memo.record("https://a.example.test/", "a")
    now[0] = 4
    memo.record("https://b.example.test/", "b")
    now[0] = 11
    memo.record("https://c.example.test/", "c")
    assert len(memo) == 2


def test_memo_cap_evicts_the_oldest_entry():
    memo: ResourceKillMemo[int] = ResourceKillMemo()
    for index in range(MAX_ENTRIES + 1):
        memo.record(f"https://site{index}.example.test/", index)
    assert memo.lookup("https://site0.example.test/") is None
    assert memo.lookup("https://site1.example.test/") == 1
    assert memo.lookup(f"https://site{MAX_ENTRIES}.example.test/") == MAX_ENTRIES
