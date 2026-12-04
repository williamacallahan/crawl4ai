"""Bound captured HTML before the scraper, including cache and fallback paths."""

from unittest.mock import AsyncMock

import pytest

from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig
from crawl4ai.async_crawler_strategy import TargetNavigationError, RendererResourceLimitError
from crawl4ai.browser_manager import RendererKill
from crawl4ai.async_dispatcher import SemaphoreDispatcher
from crawl4ai.async_webcrawler import async_db_manager
from crawl4ai.cache_context import CacheMode
from crawl4ai.models import AsyncCrawlResponse, CrawlResult, MarkdownGenerationResult


HEALED_PAGE = "<html><body><h1>Healed page</h1>" + "<p>Real article text after a refetch.</p>" * 40 + "</body></html>"


def _crawler(tmp_path):
    crawler = AsyncWebCrawler(
        config=BrowserConfig(verbose=False), base_directory=str(tmp_path)
    )
    # raw: uses the real strategy's browser-free path; do not launch Chromium.
    crawler.ready = True
    return crawler


@pytest.mark.asyncio
async def test_raw_html_byte_limit_precedes_scraping(tmp_path, monkeypatch):
    crawler = _crawler(tmp_path)
    config = CrawlerRunConfig(max_html_bytes=134, word_count_threshold=0)
    scraper = AsyncMock(wraps=config.scraping_strategy.ascrap)
    monkeypatch.setattr(config.scraping_strategy, "ascrap", scraper)

    oversized = await crawler.arun("raw:<p>" + "é" * 64 + "</p>", config=config)

    assert oversized.success is False
    assert oversized.error_message == "html_too_large: 135 exceeds 134"
    assert oversized.html == ""
    scraper.assert_not_awaited()

    under_limit = await crawler.arun("raw:<p>" + "é" * 63 + "</p>", config=config)

    assert under_limit.success is True, under_limit.error_message
    assert "é" in under_limit.markdown.raw_markdown
    scraper.assert_awaited_once()


@pytest.mark.asyncio
async def test_oversized_page_does_not_abort_raw_batch(tmp_path):
    results = await _crawler(tmp_path).arun_many(
        ["raw:<p>" + "x" * 128 + "</p>", "raw:<p>small page</p>"],
        config=CrawlerRunConfig(max_html_bytes=64, word_count_threshold=0),
        dispatcher=SemaphoreDispatcher(semaphore_count=2),
    )

    assert len(results) == 2
    assert results[0].success is False
    assert results[0].error_message == "html_too_large: 135 exceeds 64"
    assert results[1].success is True


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["network", "cache", "fallback"])
async def test_alternate_html_sources_cannot_bypass_limit(tmp_path, monkeypatch, source):
    crawler = _crawler(tmp_path)
    html = "<p>" + "x" * 128 + "</p>"
    config = CrawlerRunConfig(max_html_bytes=64, cache_mode=CacheMode.BYPASS)
    scraper = AsyncMock(side_effect=AssertionError("oversized input reached scraper"))
    monkeypatch.setattr(config.scraping_strategy, "ascrap", scraper)
    if source == "cache":
        config.cache_mode = CacheMode.READ_ONLY
        monkeypatch.setattr(
            async_db_manager, "aget_cached_url",
            AsyncMock(return_value=CrawlResult(
                url="https://example.test", html=html, success=True, status_code=302,
                redirected_url="https://publisher.test/missing", redirected_status_code=404,
            )),
        )
        crawl = AsyncMock(side_effect=AssertionError("cache hit refetched"))
    elif source == "network":
        crawl = AsyncMock(return_value=AsyncCrawlResponse(
            html=html, response_headers={}, status_code=302,
            redirected_url="https://publisher.test/missing", redirected_status_code=404,
        ))
    else:
        crawl = AsyncMock(side_effect=TargetNavigationError("net::ERR_CONNECTION_REFUSED"))
        config.fallback_fetch_function = AsyncMock(return_value=html)
    monkeypatch.setattr(crawler.crawler_strategy, "crawl", crawl)

    result = await crawler.arun("https://example.test", config=config)

    assert result.success is False
    assert result.error_message == "html_too_large: 135 exceeds 64"
    assert result.html == ""
    assert result.status_code == (None if source == "fallback" else 302)
    assert result.redirected_url == (None if source == "fallback" else "https://publisher.test/missing")
    assert result.redirected_status_code == (None if source == "fallback" else 404)
    scraper.assert_not_awaited()
    if source == "cache":
        crawl.assert_not_awaited()
    elif source == "fallback":
        config.fallback_fetch_function.assert_awaited_once()


def test_html_limit_survives_config_round_trips():
    config = CrawlerRunConfig(max_html_bytes=1234)
    assert config.clone().max_html_bytes == 1234
    assert CrawlerRunConfig.load(config.dump()).max_html_bytes == 1234
    assert CrawlerRunConfig.from_kwargs(config.to_dict()).max_html_bytes == 1234


@pytest.mark.asyncio
async def test_unusable_oversized_cache_still_heals_by_refetching(tmp_path, monkeypatch):
    crawler = _crawler(tmp_path)
    url = "https://example.test/"
    monkeypatch.setattr(
        async_db_manager, "aget_cached_url",
        AsyncMock(return_value=CrawlResult(url=url, html="x" * 8192, success=False)),
    )
    persist = AsyncMock()
    monkeypatch.setattr(async_db_manager, "acache_url", persist)
    monkeypatch.setattr(
        crawler.crawler_strategy, "crawl",
        AsyncMock(return_value=AsyncCrawlResponse(
            html=HEALED_PAGE, status_code=200, response_headers={}
        )),
    )

    result = await crawler.arun(
        url, CrawlerRunConfig(max_html_bytes=4096, cache_mode=CacheMode.ENABLED, word_count_threshold=0)
    )

    assert result.success is True, result.error_message
    assert "Healed page" in result.html
    persist.assert_awaited_once()


@pytest.mark.parametrize("limit", [True, 0, -1, None, 1.5, "1024"])
def test_html_limit_requires_positive_integer(limit):
    with pytest.raises(ValueError, match="max_html_bytes must be a positive integer"):
        CrawlerRunConfig(max_html_bytes=limit)


@pytest.mark.asyncio
async def test_scraping_failure_retains_observed_navigation(tmp_path, monkeypatch):
    crawler = _crawler(tmp_path)
    config = CrawlerRunConfig(cache_mode=CacheMode.BYPASS)
    monkeypatch.setattr(crawler.crawler_strategy, "crawl", AsyncMock(return_value=AsyncCrawlResponse(
        html=HEALED_PAGE, response_headers={}, status_code=302,
        redirected_url="https://publisher.test/article", redirected_status_code=451,
    )))
    monkeypatch.setattr(config.scraping_strategy, "ascrap", AsyncMock(side_effect=ValueError("scraper failed")))

    result = await crawler.arun("https://example.test/", config=config)

    assert result.success is False
    assert result.html == HEALED_PAGE
    assert result.status_code == 302
    assert result.redirected_url == "https://publisher.test/article"
    assert result.redirected_status_code == 451


LONG_PARAGRAPH_PAGE = "<html><body><p>" + "alpha " * 40 + "</p><p>" + "omega " * 400 + "</p></body></html>"


def _truncating(limit=256, **overrides):
    return CrawlerRunConfig(
        max_html_bytes=limit, word_count_threshold=0, **overrides
    )


@pytest.mark.asyncio
async def test_truncate_policy_keeps_text_through_the_cutoff(tmp_path):
    result = await _crawler(tmp_path).arun("raw:" + LONG_PARAGRAPH_PAGE, config=_truncating(120), truncate_html=True)

    assert result.success is True, result.error_message
    assert result.html_truncated is True
    assert result.html_original_bytes == len(LONG_PARAGRAPH_PAGE.encode("utf-8"))
    assert 0 < len(result.html.encode("utf-8")) <= 120
    assert "alpha alpha alpha" in result.markdown.raw_markdown


@pytest.mark.asyncio
async def test_truncate_policy_counts_multibyte_characters(tmp_path):
    result = await _crawler(tmp_path).arun(
        "raw:<p>" + "é" * 64 + "</p><b>tail</b>", config=_truncating(40), truncate_html=True
    )

    assert result.success is True, result.error_message
    assert result.html_truncated is True
    assert len(result.html.encode("utf-8")) <= 40
    assert "é" in result.markdown.raw_markdown


@pytest.mark.asyncio
async def test_truncate_policy_drops_a_tag_the_cut_left_open(tmp_path):
    page = "<p>" + "alpha " * 10 + '</p><a href="https://example.test/very-long-target">link</a>'
    cut = page.index("very-long")

    result = await _crawler(tmp_path).arun("raw:" + page, config=_truncating(cut), truncate_html=True)

    assert result.html == "<p>" + "alpha " * 10 + "</p>"


@pytest.mark.asyncio
async def test_page_within_limit_is_not_flagged_under_truncate(tmp_path):
    result = await _crawler(tmp_path).arun("raw:<p>small page</p>", config=_truncating(64), truncate_html=True)

    assert result.success is True
    assert result.html_truncated is False
    assert result.html_original_bytes is None


@pytest.mark.asyncio
@pytest.mark.parametrize("challenge", [False, True])
async def test_block_check_uses_bounded_evidence_before_markdown_cut(tmp_path, monkeypatch, challenge):
    crawler = _crawler(tmp_path)
    page = LONG_PARAGRAPH_PAGE + ("<title>Just a moment</title>" if challenge else "")
    monkeypatch.setattr(crawler.crawler_strategy, "crawl", AsyncMock(return_value=AsyncCrawlResponse(
        html=page, response_headers={}, status_code=200,
    )))

    # A 60-byte prefix alone would classify as near-empty content.
    result = await crawler.arun("https://example.test/", _truncating(60, cache_mode=CacheMode.BYPASS), truncate_html=True)

    assert result.success is (not challenge), result.error_message
    if challenge:
        assert "Cloudflare interstitial" in result.error_message
    assert result.html_truncated is True


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["network", "fallback"])
async def test_truncate_policy_bounds_every_fetched_source(tmp_path, monkeypatch, source):
    crawler = _crawler(tmp_path)
    config = _truncating(256, cache_mode=CacheMode.BYPASS)
    if source == "network":
        crawl = AsyncMock(return_value=AsyncCrawlResponse(
            html=LONG_PARAGRAPH_PAGE, response_headers={}, status_code=200))
    else:
        crawl = AsyncMock(side_effect=TargetNavigationError("net::ERR_CONNECTION_REFUSED"))
        config.fallback_fetch_function = AsyncMock(return_value=LONG_PARAGRAPH_PAGE)
    monkeypatch.setattr(crawler.crawler_strategy, "crawl", crawl)

    result = await crawler.arun("https://example.test", config=config, truncate_html=True)

    assert result.success is True, result.error_message
    assert result.html_truncated is True
    assert result.html_original_bytes == len(LONG_PARAGRAPH_PAGE.encode("utf-8"))
    assert len(result.html.encode("utf-8")) <= 256
    assert "alpha" in result.markdown.raw_markdown


@pytest.mark.asyncio
async def test_oversized_cache_row_refetches_without_reprocessing(tmp_path, monkeypatch):
    crawler = _crawler(tmp_path)
    cached = CrawlResult(
        url="https://example.test/", html=LONG_PARAGRAPH_PAGE, success=True, status_code=200,
        cleaned_html="STALE-CLEANED", extracted_content='["STALE-EXTRACTION"]',
        markdown=MarkdownGenerationResult(raw_markdown="STALE-MARKDOWN omega", markdown_with_citations="", references_markdown=""),
    )
    persist = AsyncMock()
    monkeypatch.setattr(async_db_manager, "aget_cached_url", AsyncMock(return_value=cached))
    monkeypatch.setattr(async_db_manager, "acache_url", persist)
    fresh = "<p>" + "fresh article " * 90 + "</p>"
    monkeypatch.setattr(crawler.crawler_strategy, "crawl", AsyncMock(return_value=AsyncCrawlResponse(
        html=fresh, response_headers={}, status_code=200, redirected_url="https://publisher.test/new",
    )))

    result = await crawler.arun("https://example.test/", _truncating(256, cache_mode=CacheMode.ENABLED), truncate_html=True)

    assert result.success is True, result.error_message
    assert result.html_truncated is True
    assert result.status_code == 200
    assert result.cache_status == "miss"
    assert result.redirected_url == "https://publisher.test/new"
    assert "STALE" not in result.markdown.raw_markdown
    assert "STALE" not in (result.cleaned_html or "")
    assert not result.extracted_content
    assert "fresh article" in result.markdown.raw_markdown
    persist.assert_not_awaited()


@pytest.mark.asyncio
async def test_cache_hit_within_the_limit_is_served_whole(tmp_path, monkeypatch):
    crawler = _crawler(tmp_path)
    cached = CrawlResult(
        url="https://example.test/", html=LONG_PARAGRAPH_PAGE, success=True, markdown=MarkdownGenerationResult(raw_markdown="CACHED-MARKDOWN", markdown_with_citations="", references_markdown=""),
    )
    monkeypatch.setattr(async_db_manager, "aget_cached_url", AsyncMock(return_value=cached))

    result = await crawler.arun("https://example.test/", _truncating(1 << 20, cache_mode=CacheMode.READ_ONLY), truncate_html=True)

    assert result.html_truncated is False
    assert "CACHED-MARKDOWN" in result.markdown.raw_markdown


@pytest.mark.asyncio
async def test_truncated_page_is_not_written_to_the_cache(tmp_path, monkeypatch):
    crawler = _crawler(tmp_path)
    persist = AsyncMock()
    monkeypatch.setattr(async_db_manager, "aget_cached_url", AsyncMock(return_value=None))
    monkeypatch.setattr(async_db_manager, "acache_url", persist)
    monkeypatch.setattr(crawler.crawler_strategy, "crawl", AsyncMock(return_value=AsyncCrawlResponse(
        html=LONG_PARAGRAPH_PAGE, response_headers={}, status_code=200,
    )))

    result = await crawler.arun("https://example.test/", _truncating(256, cache_mode=CacheMode.ENABLED), truncate_html=True)

    assert result.html_truncated is True
    persist.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("partial", [False, True])
async def test_failed_retry_keeps_the_first_attempts_own_metadata(tmp_path, monkeypatch, partial):
    crawler = _crawler(tmp_path)
    persist = AsyncMock()
    monkeypatch.setattr(async_db_manager, "aget_cached_url", AsyncMock(return_value=None))
    monkeypatch.setattr(async_db_manager, "acache_url", persist)
    monkeypatch.setattr(crawler.crawler_strategy, "crawl", AsyncMock(side_effect=[
        AsyncCrawlResponse(html=LONG_PARAGRAPH_PAGE, response_headers={}, status_code=429),
        AsyncCrawlResponse(html="<p>" + "short ok page " * 10 + "</p>", response_headers={}, status_code=200),
    ]))
    config = _truncating(256 if partial else 8192, cache_mode=CacheMode.ENABLED, max_retries=1)
    real_scrape = config.scraping_strategy.ascrap
    calls = []

    async def scrape_once_then_fail(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("scraper failed")
        return await real_scrape(*args, **kwargs)

    monkeypatch.setattr(config.scraping_strategy, "ascrap", scrape_once_then_fail)

    result = await crawler.arun("https://example.test/", config, truncate_html=partial)

    assert len(calls) == 2
    assert result.success is False
    assert result.html_truncated is partial
    assert result.html_original_bytes == (len(LONG_PARAGRAPH_PAGE.encode("utf-8")) if partial else None)
    assert "429" in result.error_message
    persist.assert_not_awaited()


@pytest.mark.asyncio
async def test_oversized_read_only_failure_never_becomes_a_fresh_success(tmp_path, monkeypatch):
    crawler = _crawler(tmp_path)
    cached = CrawlResult(url="https://example.test/", html="<script>" + "x" * 512, success=False)
    monkeypatch.setattr(async_db_manager, "aget_cached_url", AsyncMock(return_value=cached))
    result = await crawler.arun(cached.url, _truncating(32, cache_mode=CacheMode.READ_ONLY), truncate_html=True)
    assert not result.success
    assert result.error_message == "html_too_large: 520 exceeds 32"
    assert result.html == ""


@pytest.mark.asyncio
async def test_processing_failure_returns_markers_with_its_partial_capture(tmp_path, monkeypatch):
    crawler = _crawler(tmp_path)
    cfg = _truncating(256, cache_mode=CacheMode.DISABLED)
    monkeypatch.setattr(crawler.crawler_strategy, "crawl", AsyncMock(return_value=AsyncCrawlResponse(
        html=LONG_PARAGRAPH_PAGE, response_headers={}, status_code=200,
    )))
    monkeypatch.setattr(cfg.scraping_strategy, "ascrap", AsyncMock(side_effect=ValueError("scrape failed")))
    result = await crawler.arun("https://example.test/", cfg, truncate_html=True)
    assert not result.success
    assert "alpha" in result.html
    assert result.html_truncated and result.html_original_bytes == len(LONG_PARAGRAPH_PAGE)


@pytest.mark.asyncio
async def test_renderless_kill_does_not_publish_discarded_capture(tmp_path, monkeypatch):
    crawler = _crawler(tmp_path)
    kill = RendererResourceLimitError(RendererKill(10, "rss", 42, 1234, 900000000, 805306368))
    monkeypatch.setattr(crawler.crawler_strategy, "crawl", AsyncMock(side_effect=[
        AsyncCrawlResponse(html=LONG_PARAGRAPH_PAGE, response_headers={}, status_code=429), kill,
    ]))
    cfg = _truncating(256, cache_mode=CacheMode.DISABLED, max_retries=1)
    result = await crawler.arun("https://example.test/", cfg, truncate_html=True)
    assert not result.success and "renderer_memory_limit" in result.error_message
    assert result.html == "" and result.status_code is None
    assert not result.html_truncated and result.html_original_bytes is None


@pytest.mark.asyncio
async def test_navigation_refusal_after_a_scrape_error_has_no_render(tmp_path, monkeypatch):
    crawler = _crawler(tmp_path)
    cfg = _truncating(256, cache_mode=CacheMode.DISABLED, max_retries=1)
    monkeypatch.setattr(cfg.scraping_strategy, "ascrap", AsyncMock(side_effect=ValueError("scrape failed")))
    monkeypatch.setattr(crawler.crawler_strategy, "crawl", AsyncMock(side_effect=[
        AsyncCrawlResponse(html=LONG_PARAGRAPH_PAGE, response_headers={}, status_code=200),
        TargetNavigationError("net::ERR_CONNECTION_REFUSED"),
    ]))
    result = await crawler.arun("https://example.test/", cfg, truncate_html=True)
    assert not result.success and "ERR_CONNECTION_REFUSED" in result.error_message
    assert result.html == "" and result.status_code is None
    assert not result.html_truncated and result.html_original_bytes is None
