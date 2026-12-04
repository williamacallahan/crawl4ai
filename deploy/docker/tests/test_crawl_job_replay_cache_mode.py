"""A job accepted before the upgrade with an unknown scalar cache_mode still replays.

Before the cache_mode string conversion, an unknown scalar value was kept as
given and behaved as a bypass. Redis can still hold such accepted payloads, so
a new worker keeps that behavior on replay while new submissions refuse it.
"""

from types import SimpleNamespace

import pytest

from crawl4ai import CacheMode


class _RecordingCrawler:
    def __init__(self):
        self.cache_modes = []

    async def arun(self, url, *, config=None, dispatcher=None, **_kwargs):
        self.cache_modes.append(config.cache_mode)
        return [{"url": url, "success": True, "markdown": "ok"}]

    async def arun_many(self, urls, *, config=None, dispatcher=None, **_kwargs):
        self.cache_modes.append(config.cache_mode)
        return [{"url": u, "success": True, "markdown": "ok"} for u in urls]


def _replay_payload(cache_mode):
    return {
        "urls": ["https://example.com"],
        "browser_config": {"type": "BrowserConfig", "params": {}},
        "crawler_config": {"type": "CrawlerRunConfig", "params": {"cache_mode": cache_mode}},
        "result_fields": None,
    }


@pytest.mark.asyncio
async def test_accepted_payload_with_unknown_scalar_cache_mode_replays_as_bypass(monkeypatch, effective_config):
    import api
    import crawler_pool
    import egress_broker
    from crawl_job_worker import CrawlJobWorker

    crawler = _RecordingCrawler()

    async def get_crawler(*_args, **_kwargs):
        return crawler

    async def release_crawler(*_args, **_kwargs):
        return None

    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(crawler_pool, "get_crawler", get_crawler)
    monkeypatch.setattr(crawler_pool, "release_crawler", release_crawler)
    monkeypatch.setattr(egress_broker, "enforce_egress", lambda _config: None)

    worker = SimpleNamespace(config=effective_config, queue=SimpleNamespace(redis=None))
    result = await CrawlJobWorker._crawl(worker, _replay_payload("nope"))

    assert result["success"] is True
    assert crawler.cache_modes == [CacheMode.BYPASS]


def test_new_submission_with_unknown_cache_mode_is_still_rejected():
    from crawl_job_queue import CrawlJobPayloadRejected, CrawlJobQueue

    queue = CrawlJobQueue.__new__(CrawlJobQueue)
    queue.settings = SimpleNamespace(protocol_version=3, max_payload_bytes=10**6)
    with pytest.raises(CrawlJobPayloadRejected):
        queue._canonical_payload(
            urls=["https://example.com"], browser_config={},
            crawler_config={"cache_mode": "nope"}, result_fields=None,
            webhook_config=None, created_at="2026-12-04T00:00:00Z", owner="o",
        )
