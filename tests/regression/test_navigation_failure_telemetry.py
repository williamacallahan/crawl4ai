"""Regression tests for navigation hop and phase failure telemetry in crawl4ai core."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from crawl4ai.async_configs import BrowserConfig, CacheMode, CrawlerRunConfig
from crawl4ai.async_crawler_strategy import AsyncPlaywrightCrawlerStrategy
from crawl4ai.async_webcrawler import AsyncWebCrawler
from crawl4ai.models import AsyncCrawlResponse, CrawlResult


def _wire_page_events(page: MagicMock) -> dict[str, list]:
    listeners: dict[str, list] = {}

    def on(event: str, handler):
        listeners.setdefault(event, []).append(handler)

    def remove_listener(event: str, handler):
        handlers = listeners.get(event, [])
        if handler in handlers:
            handlers.remove(handler)

    page.on = MagicMock(side_effect=on)
    page.remove_listener = MagicMock(side_effect=remove_listener)
    page.main_frame = MagicMock()
    page.viewport_size = {"width": 800, "height": 600}
    page.context.browser.contexts = []
    page.context.new_cdp_session = AsyncMock(
        return_value=MagicMock(send=AsyncMock(), detach=AsyncMock())
    )
    page.wait_for_timeout = AsyncMock(return_value=None)
    page.evaluate = AsyncMock(return_value=True)
    page.content = AsyncMock(return_value="<html><body>ok</body></html>")
    return listeners


def _make_strategy(page: MagicMock) -> AsyncPlaywrightCrawlerStrategy:
    strategy = AsyncPlaywrightCrawlerStrategy(
        browser_config=BrowserConfig(headless=True, text_mode=True),
        logger=MagicMock(),
    )
    strategy.browser_manager = MagicMock()
    strategy.browser_manager.get_page = AsyncMock(return_value=(page, page.context))
    strategy.browser_manager.release_page_with_context = AsyncMock()
    return strategy


@pytest.mark.asyncio
async def test_strategy_captures_redirect_hop_and_cleans_requestfailed_listener():
    page = MagicMock()
    page.url = "https://seed.example/start"
    listeners = _wire_page_events(page)

    hop0 = MagicMock(redirected_from=None)
    hop1 = MagicMock(redirected_from=hop0)
    failed_req = MagicMock()
    failed_req.frame = page.main_frame
    failed_req.is_navigation_request = MagicMock(return_value=True)
    failed_req.url = "https://cdn.redirected.test/final?token=secret"
    failed_req.failure = "net::ERR_CONNECTION_REFUSED"
    failed_req.redirected_from = hop1

    async def failing_goto(*_args, **_kwargs):
        for handler in list(listeners.get("requestfailed", [])):
            handler(failed_req)
        raise RuntimeError("Page.goto: net::ERR_CONNECTION_REFUSED at https://seed.example/start")

    page.goto = AsyncMock(side_effect=failing_goto)
    strategy = _make_strategy(page)

    with pytest.raises(RuntimeError) as exc_info:
        await strategy._crawl_web("https://seed.example/start", CrawlerRunConfig(page_timeout=5000))

    telemetry = getattr(exc_info.value, "failure_telemetry", None)
    assert isinstance(telemetry, dict)
    assert telemetry["phase"] == "navigation"
    assert telemetry["hop"] == "target"
    assert telemetry["failed_request_url"] == "https://cdn.redirected.test/final?token=secret"
    assert telemetry["requestfailed_error"] == "net::ERR_CONNECTION_REFUSED"
    assert telemetry["redirect_hops"] == 2
    assert listeners.get("requestfailed", []) == []


@pytest.mark.asyncio
async def test_strategy_records_body_wait_phase_on_timeout():
    import asyncio

    page = MagicMock()
    page.url = "https://slow-body.example/"
    listeners = _wire_page_events(page)
    doc_req = MagicMock(redirected_from=None)
    doc_response = MagicMock(status=200, headers={}, request=doc_req)
    page.goto = AsyncMock(return_value=doc_response)
    page.wait_for_selector = AsyncMock(side_effect=asyncio.TimeoutError("selector timeout"))
    strategy = _make_strategy(page)

    with pytest.raises(TimeoutError) as exc_info:
        await strategy._crawl_web(
            "https://slow-body.example/",
            CrawlerRunConfig(page_timeout=5000),
        )

    telemetry = getattr(exc_info.value, "failure_telemetry", None)
    assert isinstance(telemetry, dict)
    assert telemetry["phase"] == "body_wait"
    assert telemetry["hop"] == "target"
    assert listeners.get("requestfailed", []) == []


@pytest.mark.asyncio
async def test_async_webcrawler_preserves_failure_telemetry_without_exposing_in_json(tmp_path):
    async_response = AsyncCrawlResponse(
        html="",
        response_headers={},
        status_code=502,
        redirected_url="https://origin-502.example/landing",
        failure_telemetry={"phase": "html_capture", "status_code": 502, "redirect_hops": 1},
    )

    strategy = MagicMock()
    strategy.crawl = AsyncMock(return_value=async_response)
    crawler = AsyncWebCrawler(
        crawler_strategy=strategy,
        config=BrowserConfig(headless=True),
        base_directory=str(tmp_path),
    )
    crawler.ready = True

    container = await crawler.arun(
        url="https://seed.example/",
        config=CrawlerRunConfig(check_robots_txt=False, cache_mode=CacheMode.BYPASS),
    )
    result = container[0]

    assert isinstance(result, CrawlResult)
    assert result.success is False
    assert result.status_code == 502
    assert result.failure_telemetry == {
        "reason": "target_http_error",
        "hop": "target",
        "phase": "html_capture",
        "status_code": 502,
        "redirect_hops": 1,
    }
    dumped = result.model_dump()
    assert "failure_telemetry" not in dumped


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [403, 429])
async def test_async_webcrawler_empty_403_429_sets_anti_bot_reason(tmp_path, status_code):
    async_response = AsyncCrawlResponse(
        html="",
        response_headers={},
        status_code=status_code,
        redirected_url="https://blocked.example/",
        failure_telemetry={"phase": "html_capture", "status_code": status_code},
    )

    strategy = MagicMock()
    strategy.crawl = AsyncMock(return_value=async_response)
    crawler = AsyncWebCrawler(
        crawler_strategy=strategy,
        config=BrowserConfig(headless=True),
        base_directory=str(tmp_path),
    )
    crawler.ready = True

    container = await crawler.arun(
        url="https://blocked.example/",
        config=CrawlerRunConfig(check_robots_txt=False, cache_mode=CacheMode.BYPASS),
    )
    result = container[0]

    assert result.success is False
    assert result.failure_telemetry is not None
    assert result.failure_telemetry["reason"] == "anti_bot"
