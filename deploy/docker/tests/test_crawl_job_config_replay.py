import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import api
import crawler_pool
import egress_broker
import pytest
from crawl4ai import AsyncWebCrawler, BrowserConfig
from crawl_job_queue import CrawlJobAttempt, CrawlJobEntry
from crawl_job_worker import CrawlJobWorker
from utils import load_config


@pytest.mark.parametrize("match_mode", [None, "AND", "unknown", "or"])
@pytest.mark.parametrize("stream", [False, True])
def test_accepted_job_config_replays_with_nonstream_results(monkeypatch, match_mode, stream):
    crawler = AsyncWebCrawler(config=BrowserConfig())
    crawler.ready = True
    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(egress_broker, "enforce_egress", lambda _browser: None)
    monkeypatch.setattr(crawler_pool, "get_crawler", AsyncMock(return_value=crawler))
    monkeypatch.setattr(crawler_pool, "release_crawler", AsyncMock())

    async def complete(_entry, _payload, _attempt, *, result=None, error=None, **_kwargs):
        return result, error

    queue = SimpleNamespace(redis=None, settings=SimpleNamespace(max_attempts=1),
                            complete=AsyncMock(side_effect=complete), mark_retry=AsyncMock())
    worker = CrawlJobWorker(queue, load_config(), "worker", webhook_service=object())
    urls = ["raw:<p>first content</p>", "raw:<p>second content</p>"]
    payload = {"urls": urls, "browser_config": {},
               "crawler_config": {"match_mode": match_mode, "stream": stream,
                                  "cache_mode": "bypass", "word_count_threshold": 0}}
    entry = CrawlJobEntry(stream_id="1-0", task_id="replay")
    attempt = CrawlJobAttempt(number=1, fence_token="fence", consumer="worker")
    result, error = asyncio.run(worker._process_attempt(entry, payload, attempt))
    assert error is None
    assert {item["url"] for item in result["results"]} == set(urls)
    assert all(item["success"] for item in result["results"])


def test_unknown_library_match_mode_keeps_and_behavior():
    from crawl4ai import CrawlerRunConfig
    config = CrawlerRunConfig(url_matcher=["*first*", "*second*"], match_mode="unknown")
    assert not config.is_match("https://example.com/first")
    assert config.is_match("https://example.com/first/second")
