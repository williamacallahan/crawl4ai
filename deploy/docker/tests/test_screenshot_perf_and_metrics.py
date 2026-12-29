"""Regressions for screenshot_only_payload, WebP capture, and browser-pool Prometheus gauges."""

import asyncio
import base64
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import api
import crawler_pool
import pytest
from auth import create_access_token
from PIL import Image
from prometheus_client import REGISTRY

from crawl4ai import AsyncWebCrawler, CrawlResult
from crawl4ai.async_configs import CrawlerRunConfig, Provenance, UntrustedConfigError
from crawl4ai.async_crawler_strategy import AsyncPlaywrightCrawlerStrategy
from crawl4ai.models import CrawlResultContainer, MarkdownGenerationResult


def _auth_headers():
    return {"Authorization": "Bearer " + create_access_token({"sub": "screenshot-perf-test"})}


def _png_bytes(color=(30, 120, 220), size=(64, 48)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _sample_crawl_result(url="https://example.com") -> CrawlResult:
    return CrawlResult(
        url=url,
        redirected_url="https://example.com/landing",
        success=True,
        status_code=200,
        response_headers={"content-type": "text/html", "x-test": "1"},
        error_message="",
        html="<html><body><h1>Hello</h1></body></html>",
        cleaned_html="<body><h1>Hello</h1></body>",
        fit_html="<h1>Hello</h1>",
        markdown=MarkdownGenerationResult(
            raw_markdown="# Hello",
            markdown_with_citations="# Hello",
            references_markdown="",
            fit_markdown="# Hello",
        ),
        media={"images": [{"src": "https://example.com/a.png"}], "videos": [], "audios": []},
        links={"internal": [{"href": "/about"}], "external": []},
        screenshot=base64.b64encode(_png_bytes()).decode("utf-8"),
    )


def _mock_crawl(monkeypatch, result: CrawlResult, server_module=None):
    captured = {}

    class FakeCrawler:
        async def arun(self, *args, **kwargs):
            captured["config"] = kwargs.get("config")
            return CrawlResultContainer(result)

        async def arun_many(self, urls, *args, **kwargs):
            cfg = kwargs.get("config")
            captured["config"] = cfg
            if getattr(cfg, "stream", False):
                async def _gen():
                    yield result
                return _gen()
            return [result]

    fake = FakeCrawler()
    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(crawler_pool, "get_crawler", AsyncMock(return_value=fake))
    monkeypatch.setattr(crawler_pool, "release_crawler", AsyncMock())
    if server_module is not None:
        monkeypatch.setattr(server_module, "validate_url_scheme", AsyncMock(return_value=None))
        monkeypatch.setattr(server_module, "get_crawler", AsyncMock(return_value=fake))
        monkeypatch.setattr(server_module, "release_crawler", AsyncMock())
    return captured


def test_stream_loads_each_override_only_once(stock_client, monkeypatch, server_module):
    from unittest.mock import patch
    sample = _sample_crawl_result()
    _mock_crawl(monkeypatch, sample, server_module)
    original = CrawlerRunConfig.load
    with patch.object(CrawlerRunConfig, "load", wraps=original) as loader:
        response = stock_client.post("/crawl/stream", headers=_auth_headers(), json={
            "urls": [sample.url], "crawler_configs": [{"url_matcher": "*example.com*"}],
        })
    assert response.status_code == 200
    assert sum(call.args[0].get("url_matcher") == "*example.com*" for call in loader.call_args_list) == 1


@pytest.mark.parametrize("endpoint", ["/crawl", "/crawl/stream"])
@pytest.mark.parametrize("base_screenshot_only", [False, True])
def test_screenshot_projection_uses_each_url_config(stock_client, monkeypatch, endpoint, base_screenshot_only):
    import json

    urls = ["https://image.example/page", "https://content.example/page"]
    results = [_sample_crawl_result(url) for url in reversed(urls)]

    class Crawler:
        async def arun_many(self, urls, *, config, **_kwargs):
            if endpoint.endswith("stream"):
                async def generate():
                    for result in results:
                        yield result
                return generate()
            return results

    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(crawler_pool, "get_crawler", AsyncMock(return_value=Crawler()))
    monkeypatch.setattr(crawler_pool, "release_crawler", AsyncMock())
    response = stock_client.post(endpoint, headers=_auth_headers(), json={
        "urls": urls,
        "crawler_config": {"screenshot": True, "screenshot_only_payload": base_screenshot_only},
        "crawler_configs": [
            {"url_matcher": "*image.example*", "screenshot": True, "screenshot_only_payload": True},
            {"url_matcher": "*content.example*", "screenshot": False},
        ],
    })
    assert response.status_code == 200, response.text
    items = ([json.loads(line) for line in response.text.splitlines()]
             if endpoint.endswith("stream") else response.json()["results"])
    by_url = {item["url"]: item for item in items if "url" in item}
    assert "html" not in by_url[urls[0]]
    assert "markdown" not in by_url[urls[0]]
    assert by_url[urls[1]]["html"] == results[0].html
    assert by_url[urls[1]]["markdown"]["raw_markdown"] == "# Hello"


@pytest.mark.parametrize(
    "payload",
    [
        {"urls": ["https://example.com"], "screenshot_only_payload": True, "crawler_config": {"screenshot": True}},
        {
            "urls": ["https://example.com"],
            "crawler_config": {"screenshot": True, "screenshot_only_payload": True},
        },
        {
            "urls": ["https://example.com"],
            "crawler_config": {
                "type": "CrawlerRunConfig",
                "params": {"screenshot": True, "screenshot_only_payload": True},
            },
        },
    ],
)
def test_crawl_screenshot_only_payload_strips_heavy_fields(stock_client, monkeypatch, payload):
    sample = _sample_crawl_result()
    _mock_crawl(monkeypatch, sample)

    response = stock_client.post("/crawl", json=payload, headers=_auth_headers())
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    item = body["results"][0]

    for stripped in ("html", "cleaned_html", "fit_html", "markdown", "media", "links"):
        assert stripped not in item

    assert item["screenshot"] == sample.screenshot
    assert item["url"] == sample.url
    assert item["redirected_url"] == sample.redirected_url
    assert item["success"] is True
    assert item["status_code"] == 200
    assert item["response_headers"] == sample.response_headers
    assert item["error_message"] == ""


def test_crawl_screenshot_only_payload_default_and_without_screenshot_keeps_fields(stock_client, monkeypatch):
    sample = _sample_crawl_result()
    _mock_crawl(monkeypatch, sample)

    for payload in (
        {"urls": ["https://example.com"], "crawler_config": {"screenshot": True}},
        {"urls": ["https://example.com"], "screenshot_only_payload": True, "crawler_config": {"screenshot": False}},
    ):
        response = stock_client.post("/crawl", json=payload, headers=_auth_headers())
        assert response.status_code == 200
        item = response.json()["results"][0]
        assert item["html"] == sample.html
        assert item["cleaned_html"] == sample.cleaned_html
        assert item["fit_html"] == sample.fit_html
        assert item["markdown"]["raw_markdown"] == "# Hello"
        assert item["media"] == sample.media
        assert item["links"] == sample.links


@pytest.mark.asyncio
async def test_aprocess_html_skips_scraping_and_markdown_for_screenshot_only_payload():
    crawler = AsyncWebCrawler.__new__(AsyncWebCrawler)
    crawler._run_content_processing = AsyncMock(side_effect=AssertionError("should not scrape or build markdown"))
    cfg = CrawlerRunConfig(screenshot=True, screenshot_only_payload=True)

    result = await crawler.aprocess_html(
        url="https://example.com",
        html="<html><body><p>heavy</p></body></html>",
        extracted_content="",
        config=cfg,
        screenshot_data="abc123",
        pdf_data=None,
        verbose=False,
        status_code=200,
        response_headers={"x-ok": "1"},
        redirected_url="https://example.com/final",
    )

    crawler._run_content_processing.assert_not_awaited()
    assert result.screenshot == "abc123"
    assert result.html == ""
    assert result.cleaned_html is None
    assert result.fit_html is None
    assert result.get_markdown_generation_result() is None
    assert result.status_code == 200
    assert result.redirected_url == "https://example.com/final"
    assert result.response_headers == {"x-ok": "1"}


@pytest.mark.asyncio
async def test_take_screenshot_webp_and_png_encoding():
    png = _png_bytes(size=(160, 120))
    page = MagicMock()
    page.screenshot = AsyncMock(return_value=png)

    strategy = AsyncPlaywrightCrawlerStrategy.__new__(AsyncPlaywrightCrawlerStrategy)
    strategy.logger = MagicMock()
    strategy._raise_if_page_crashed = MagicMock()
    strategy.page_need_scroll = AsyncMock(return_value=False)

    png_b64 = await strategy.take_screenshot(page, scan_full_page=False)
    assert base64.b64decode(png_b64)[:8] == b"\x89PNG\r\n\x1a\n"

    webp_b64 = await strategy.take_screenshot(
        page, scan_full_page=False, screenshot_format="webp", screenshot_quality=85
    )
    webp_raw = base64.b64decode(webp_b64)
    assert webp_raw[:4] == b"RIFF"
    assert webp_raw[8:12] == b"WEBP"

    low_q_b64 = await strategy.take_screenshot(
        page, scan_full_page=False, screenshot_format="webp", screenshot_quality=10
    )
    low_q_raw = base64.b64decode(low_q_b64)
    assert low_q_raw[:4] == b"RIFF" and low_q_raw[8:12] == b"WEBP"
    assert len(low_q_raw) <= len(webp_raw)


@pytest.mark.asyncio
async def test_take_screenshot_scroller_supports_webp():
    png = _png_bytes(size=(100, 100))
    page = MagicMock()
    page.viewport_size = {"width": 100, "height": 100}
    page.evaluate = AsyncMock(return_value=1)
    page.set_viewport_size = AsyncMock()
    page.screenshot = AsyncMock(return_value=png)

    strategy = AsyncPlaywrightCrawlerStrategy.__new__(AsyncPlaywrightCrawlerStrategy)
    strategy.browser_config = SimpleNamespace(viewport_width=100)
    strategy.logger = MagicMock()
    strategy._raise_if_page_crashed = MagicMock()
    strategy.get_page_dimensions = AsyncMock(return_value={"width": 100, "height": 200})

    encoded = await strategy.take_screenshot_scroller(
        page, scroll_delay=0, screenshot_format="webp", screenshot_quality=80
    )
    raw = base64.b64decode(encoded)
    assert raw[:4] == b"RIFF"
    assert raw[8:12] == b"WEBP"


def test_crawl_and_screenshot_routes_forward_webp_format(stock_client, server_module, monkeypatch, tmp_path):
    import artifacts

    monkeypatch.setattr(artifacts, "ARTIFACT_DIR", str(tmp_path))
    sample = _sample_crawl_result()
    captured = _mock_crawl(monkeypatch, sample, server_module=server_module)

    crawl_resp = stock_client.post(
        "/crawl",
        json={
            "urls": ["https://example.com"],
            "screenshot_format": "webp",
            "screenshot_quality": 72,
            "crawler_config": {"screenshot": True},
        },
        headers=_auth_headers(),
    )
    assert crawl_resp.status_code == 200
    assert captured["config"].screenshot_format == "webp"
    assert captured["config"].screenshot_quality == 72

    ss_resp = stock_client.post(
        "/screenshot",
        json={"url": "https://example.com", "screenshot_format": "webp", "screenshot_quality": 70},
        headers=_auth_headers(),
    )
    assert ss_resp.status_code == 200
    ss_body = ss_resp.json()
    assert ss_body["mime"] == "image/webp"
    assert captured["config"].screenshot_format == "webp"
    assert captured["config"].screenshot_quality == 70


def test_crawl_stream_screenshot_only_payload(stock_client, monkeypatch):
    import json as _json

    sample = _sample_crawl_result()
    _mock_crawl(monkeypatch, sample)
    resp = stock_client.post(
        "/crawl",
        json={
            "urls": ["https://example.com"],
            "screenshot_only_payload": True,
            "crawler_config": {"screenshot": True, "stream": True},
        },
        headers=_auth_headers(),
    )
    assert resp.status_code == 200
    first_line = _json.loads(resp.content.splitlines()[0])
    for stripped in ("html", "cleaned_html", "fit_html", "markdown", "media", "links"):
        assert stripped not in first_line
    assert first_line["screenshot"] == sample.screenshot
    assert first_line["url"] == sample.url


def test_crawler_run_config_rejects_invalid_screenshot_options(stock_client):
    with pytest.raises(UntrustedConfigError):
        CrawlerRunConfig.load({"screenshot_format": "gif"}, provenance=Provenance.UNTRUSTED)
    with pytest.raises(UntrustedConfigError):
        CrawlerRunConfig.load({"screenshot_only_payload": "yes"}, provenance=Provenance.UNTRUSTED)
    with pytest.raises(UntrustedConfigError):
        CrawlerRunConfig.load({"screenshot_quality": 0}, provenance=Provenance.UNTRUSTED)

    bad = stock_client.post(
        "/crawl",
        json={"urls": ["https://example.com"], "screenshot_format": "gif"},
        headers=_auth_headers(),
    )
    assert bad.status_code == 422


def test_prometheus_browser_pool_metrics_and_saturation_wait(stock_client, monkeypatch):
    from crawl4ai.browser_manager import BrowserManager

    fake_browser = SimpleNamespace(contexts=[object(), object()], is_connected=lambda: True)
    fake_crawler = SimpleNamespace(
        active_requests=1,
        crawler_strategy=SimpleNamespace(
            browser_manager=SimpleNamespace(
                browser=fake_browser,
                contexts_by_config={},
                default_context=None,
            )
        ),
    )

    monkeypatch.setattr(crawler_pool, "PERMANENT", fake_crawler)
    monkeypatch.setattr(crawler_pool, "HOT_POOL", {})
    monkeypatch.setattr(crawler_pool, "COLD_POOL", {})
    monkeypatch.setitem(BrowserManager._global_pages_in_use, "test-endpoint", {object(), object(), object()})

    assert REGISTRY.get_sample_value("crawl4ai_browser_pool_active_pages") == 3.0
    assert REGISTRY.get_sample_value("crawl4ai_browser_pool_active_contexts") == 2.0

    async def exercise_wait():
        sem = asyncio.Semaphore(1)
        monkeypatch.setattr(crawler_pool, "ADMISSION_SEM", sem)
        monkeypatch.setattr(crawler_pool.PAGE_BUDGET, "acquire", AsyncMock(return_value=SimpleNamespace(close=lambda: None)))
        await sem.acquire()

        async def release_soon():
            await asyncio.sleep(0.06)
            sem.release()

        releaser = asyncio.create_task(release_soon())
        lease = await crawler_pool._acquire_admission()
        await releaser
        lease.close()
        crawler_pool.ADMISSION_SEM.release()

    asyncio.run(exercise_wait())
    wait_sample = REGISTRY.get_sample_value("crawl4ai_browser_pool_queue_wait_seconds")
    assert wait_sample is not None and wait_sample >= 0.04

    metrics_resp = stock_client.get("/metrics", headers=_auth_headers())
    assert metrics_resp.status_code == 200
    assert "crawl4ai_browser_pool_active_pages" in metrics_resp.text
    assert "crawl4ai_browser_pool_active_contexts" in metrics_resp.text
    assert "crawl4ai_browser_pool_queue_wait_seconds" in metrics_resp.text
