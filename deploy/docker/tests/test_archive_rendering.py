"""Native crawler/dispatcher contracts for offline archive HTML."""
from contextlib import asynccontextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from archive_transport import ArchiveHTMLStrategy, grouped_results
from crawl4ai import AsyncWebCrawler, BrowserConfig, CacheMode, CrawlerRunConfig
from crawl4ai.async_dispatcher import MemoryAdaptiveDispatcher


def dispatcher():
    return MemoryAdaptiveDispatcher(memory_threshold_percent=100,
                                    critical_threshold_percent=100,
                                    recovery_threshold_percent=99,
                                    max_session_permit=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_equal_bodies_use_original_matchers_and_response_metadata(stream):
    urls = ["https://archive.org/a", "https://archive.org/b"]
    html = '<html><body><p>Identical archived content.</p><a href="child">Child</a></body></html>'
    responses = {
        u: {"url": u + "/final/", "initialStatus": 302 if i else 200,
            "status": 404 if i else 200,
            "body": html, "responseHeaders": {"X-Seed": str(i)}}
        for i, u in enumerate(urls)
    }
    strategy = ArchiveHTMLStrategy(responses, browser_config=BrowserConfig())
    crawler = AsyncWebCrawler(crawler_strategy=strategy)
    # Native raw processing requires no browser; avoid arun's automatic launch.
    crawler.ready = True
    configs = [CrawlerRunConfig(url_matcher=u, cache_mode=CacheMode.BYPASS,
                               stream=stream, word_count_threshold=0) for u in urls]
    results = await crawler.arun_many(urls, config=configs,
                                     dispatcher=dispatcher())
    if stream:
        results = [r async for r in results]
    by_url = {r.url: r for r in results}
    assert set(by_url) == set(urls)
    assert by_url[urls[0]].status_code == 200
    assert by_url[urls[0]].redirected_status_code == 200
    assert by_url[urls[1]].status_code == 302
    assert by_url[urls[1]].redirected_status_code == 404
    assert by_url[urls[1]].response_headers["X-Seed"] == "1"
    assert by_url[urls[1]].redirected_url == urls[1] + "/final/"
    assert all(c.base_url is None for c in configs)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_mixed_groups_keep_both_results_and_release_on_close(monkeypatch, stream):
    import archive_transport as transport
    urls = ["https://archive.org/a", "raw:<p>ordinary content</p>"]
    active = 0

    @asynccontextmanager
    async def owned(browser, responses, hooks):
        nonlocal active
        assert active == 0
        active += 1
        strategy = ArchiveHTMLStrategy(responses, browser_config=browser) if responses else None
        crawler = AsyncWebCrawler(config=browser, crawler_strategy=strategy)
        crawler.ready = True
        try:
            yield crawler
        finally:
            active -= 1

    monkeypatch.setattr(transport, "owned_crawler", owned)
    responses = {urls[0]: {"url": urls[0], "initialStatus": 200, "status": 200,
                          "body": "<p>archive content</p>", "responseHeaders": {}}}
    cfg = CrawlerRunConfig(cache_mode=CacheMode.BYPASS, word_count_threshold=0, stream=stream)
    results = [r async for r in grouped_results(urls, BrowserConfig(), cfg,
                                               responses, {}, dispatcher)]
    assert {r.url for r in results} == set(urls)
    assert active == 0
    if stream:
        generator = grouped_results(urls, BrowserConfig(), cfg, responses, {}, dispatcher)
        await anext(generator)
        await generator.aclose()
        assert active == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_binary_archive_does_not_abort_other_urls(monkeypatch, stream):
    import archive_transport as transport
    from fastapi import HTTPException

    refused = "https://archive.org/binary"
    ordinary = "raw:<p>ordinary content</p>"

    async def fetch(_redis, _config, url, **_kwargs):
        assert url == refused
        raise HTTPException(status_code=415, detail="Archive response is not text")

    @asynccontextmanager
    async def owned(browser, responses, hooks):
        assert not responses
        crawler = AsyncWebCrawler(config=browser)
        crawler.ready = True
        yield crawler

    monkeypatch.setattr(transport, "fetch", fetch)
    monkeypatch.setattr(transport, "owned_crawler", owned)
    responses = await transport.prefetch_archive(None, {}, [refused, ordinary])
    config = CrawlerRunConfig(cache_mode=CacheMode.BYPASS, word_count_threshold=0, stream=stream)
    results = [result async for result in grouped_results(
        [refused, ordinary], BrowserConfig(), config, responses, {}, dispatcher,
    )]
    by_url = {result.url: result for result in results}
    assert not by_url[refused].success
    assert by_url[refused].status_code == 415
    assert by_url[ordinary].success


@pytest.mark.parametrize("endpoint", ["/crawl", "/crawl/stream", "job"])
def test_binary_archive_isolated_at_request_boundary(monkeypatch, stock_client, server_module, endpoint):
    import asyncio
    import json
    from types import SimpleNamespace
    import api
    import archive_transport as transport
    import egress_broker
    from auth import create_access_token
    from crawl_job_worker import CrawlJobWorker
    from fastapi import HTTPException

    refused = "https://archive.org/binary"
    ordinary = "raw:<p>ordinary content for the crawler</p>"

    async def fetch(_redis, _config, url, **_kwargs):
        raise HTTPException(415, "Archive response is not text")

    @asynccontextmanager
    async def owned(browser, responses, hooks):
        assert not responses
        crawler = AsyncWebCrawler(config=browser)
        crawler.ready = True
        yield crawler

    monkeypatch.setattr(transport, "fetch", fetch)
    monkeypatch.setattr(transport, "owned_crawler", owned)
    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(egress_broker, "enforce_egress", lambda _browser: None)
    payload = {"urls": [refused, ordinary], "browser_config": {},
               "crawler_config": {"word_count_threshold": 0, "cache_mode": "bypass"}}
    if endpoint == "job":
        worker = CrawlJobWorker(SimpleNamespace(redis=None), server_module.config,
                                "worker", webhook_service=object())
        results = asyncio.run(worker._crawl(payload))["results"]
    else:
        token = create_access_token({"sub": "test@example.com"})
        response = stock_client.post(endpoint, json=payload,
                                     headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 200, response.text
        results = ([json.loads(line) for line in response.text.splitlines()]
                   if endpoint.endswith("stream") else response.json()["results"])
    by_url = {result["url"]: result for result in results if "url" in result}
    assert not by_url[refused]["success"]
    assert by_url[ordinary]["success"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_unmatched_seed_needs_no_second_browser(monkeypatch, stream):
    import api
    import archive_transport as transport
    from fastapi import HTTPException

    urls = ["https://archive.org/matched", "https://example.com/unmatched"]
    responses = {urls[0]: {"url": urls[0], "initialStatus": 200, "status": 200,
                          "body": "<p>" + "archive content " * 100 + "</p>", "responseHeaders": {}}}
    @asynccontextmanager
    async def owned(browser, supplied, hooks):
        if not supplied:
            raise HTTPException(503, "no second browser")
        crawler = AsyncWebCrawler(crawler_strategy=ArchiveHTMLStrategy(supplied, browser_config=browser))
        crawler.ready = True
        yield crawler
    monkeypatch.setattr(transport, "owned_crawler", owned)
    configs = [CrawlerRunConfig(url_matcher=urls[0], cache_mode=CacheMode.BYPASS,
                                word_count_threshold=0, stream=stream)]
    async def prefetch(*_args, **_kwargs):
        return responses.copy()
    monkeypatch.setattr(api, "prefetch_archive", prefetch)
    prepared = await api._prefetch_configured_archive(None, {}, urls, configs)
    results = [item async for item in grouped_results(urls, BrowserConfig(), configs,
                                                       prepared, {}, dispatcher)]
    by_url = {result.url: result for result in results}
    assert by_url[urls[0]].success
    assert not by_url[urls[1]].success
    assert by_url[urls[1]].metadata == {"status": "no_config_match"}


@pytest.mark.asyncio
async def test_filtered_batch_keeps_archive_refusal_as_url_result(monkeypatch):
    import api
    import archive_transport as transport
    from fastapi import HTTPException

    urls = ["https://archive.org/matched", "https://archive.org/unmatched"]
    async def fetch(_redis, _config, url, **_kwargs):
        assert url == urls[0]
        raise HTTPException(415, "archive body is not text")
    monkeypatch.setattr(transport, "fetch", fetch)
    configs = [CrawlerRunConfig(url_matcher=urls[0], match_mode="or")]
    responses = await api._prefetch_configured_archive(None, {}, urls, configs)
    assert set(responses) == set(urls)
    assert responses[urls[0]].status_code == 415
    assert responses[urls[1]].metadata == {"status": "no_config_match"}


@pytest.mark.asyncio
@pytest.mark.parametrize("urls,status", [
    (["https://archive.org/binary"], 415),
    (["https://archive.org/binary", "https://example.com"], 429),
    (["https://archive.org/binary", "https://example.com"], 503),
])
async def test_archive_single_or_retryable_error_still_aborts(monkeypatch, urls, status):
    import archive_transport as transport
    from fastapi import HTTPException

    async def fetch(*_args, **_kwargs):
        raise HTTPException(status_code=status, detail="refused")

    monkeypatch.setattr(transport, "fetch", fetch)
    with pytest.raises(HTTPException) as error:
        await transport.prefetch_archive(None, {}, urls)
    assert error.value.status_code == status


@pytest.mark.browser
@pytest.mark.asyncio
async def test_raw_screenshot_never_fetches_remote_assets(effective_browser_args):
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"body { color: red }")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    original = "https://archive.org/snapshot"
    asset = f"http://127.0.0.1:{server.server_port}/style.css"
    html = f'<html><head><link rel="stylesheet" href="{asset}"></head><body>Snapshot</body></html>'
    browser = BrowserConfig(headless=True, text_mode=False, extra_args=effective_browser_args)
    strategy = ArchiveHTMLStrategy(
        {original: {"url": original, "initialStatus": 200, "status": 200, "body": html,
                    "responseHeaders": {"Content-Type": "text/html"}}},
        browser_config=browser,
    )
    try:
        async with AsyncWebCrawler(config=browser, crawler_strategy=strategy) as crawler:
            result = await crawler.arun(original, config=CrawlerRunConfig(
                screenshot=True, cache_mode=CacheMode.BYPASS, word_count_threshold=0,
            ))
        assert result.url == original
        assert result.screenshot
        assert hits == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
