"""Boundary tests for Tier 3 empty-shell detection on >50 KB and multi-MB pages."""

import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from crawl4ai.antibot_detector import BLOCK_EVIDENCE_CHARS, is_blocked
from crawl4ai.async_configs import BrowserConfig, CrawlerRunConfig
from crawl4ai.async_logger import AsyncLogger
from crawl4ai.async_webcrawler import AsyncWebCrawler
from crawl4ai.cache_context import CacheMode
from crawl4ai.models import AsyncCrawlResponse


def _pad(n: int) -> str:
    return "x" * n


def test_large_spa_empty_shell_over_50kb_is_blocked():
    html = (
        "<!doctype html><html><head>"
        f"<style>body{{margin:0}}/*{_pad(35_000)}*/</style>"
        f"<script>window.__NEXT_DATA__='{_pad(30_000)}';</script>"
        "</head><body>"
        '<div id="__next"></div>'
        "<noscript>You need to enable JavaScript to run this app.</noscript>"
        '<script src="/_next/static/chunks/main.js"></script>'
        "</body></html>"
    )
    assert len(html) > 50_000
    blocked, reason = is_blocked(200, html)
    assert blocked is True
    assert "minimal_text" in reason
    assert "no_content_elements" in reason
    assert "script_heavy_shell" in reason


def test_large_shell_with_script_tag_literals_and_hidden_fallbacks_is_blocked():
    html = (
        "<!doctype html><html><head>"
        "<script>"
        'const tpl = "<p>Fake paragraph inside JS bundle</p><a href=\\"/x\\">link</a>";'
        f"const blob = '{_pad(55_000)}';"
        "</script></head><body>"
        '<section id="challenge-mount"></section>'
        '<div style="display:none"><p>Please enable JavaScript and reload.</p></div>'
        "<template><article><h1>Hidden template heading</h1></article></template>"
        "<noscript><p>Please enable JavaScript and cookies to continue.</p></noscript>"
        "</body></html>"
    )
    assert len(html) > 50_000
    blocked, reason = is_blocked(200, html)
    assert blocked is True
    assert "minimal_text" in reason
    assert "no_content_elements" in reason


def test_large_html_without_body_tag_is_blocked():
    html = f"<!doctype html><html><head><style>/*{_pad(60_000)}*/</style></head></html>"
    assert len(html) > 50_000
    blocked, reason = is_blocked(200, html)
    assert blocked is True
    assert "no <body> tag" in reason


def test_drop_tree_preserves_tail_text_after_removed_elements():
    html = (
        "<!doctype html><html><head>"
        f"<style>/*{_pad(55_000)}*/</style>"
        "</head><body>"
        "<p><noscript>Enable JavaScript</noscript>"
        "Rendered operational copy directly following a noscript tag, "
        "<template><span>inert template copy</span></template>"
        "more visible prose after template, "
        "<script>/* inline script */</script>"
        "and trailing visible prose after script.</p>"
        "</body></html>"
    )
    assert is_blocked(200, html) == (False, "")

    short_tail_shell = (
        "<!doctype html><html><head>"
        f"<script>/*{_pad(55_000)}*/</script>"
        "</head><body>"
        "<noscript>Please enable JavaScript to continue.</noscript>"
        "<span>Short</span>"
        "</body></html>"
    )
    blocked, reason = is_blocked(200, short_tail_shell)
    assert blocked is True
    assert "minimal_text" in reason


def test_large_legitimate_article_and_data_responses_are_not_blocked():
    paragraphs = "".join(
        f"<p>Section {i}: rendered article copy describing market metrics.</p>"
        for i in range(40)
    )
    article = (
        "<!doctype html><html><head>"
        f"<script>window.__BOOT__='{_pad(60_000)}';</script>"
        f"</head><body><main><article><h1>Report</h1>{paragraphs}</article></main></body></html>"
    )
    assert len(article) > 60_000
    assert is_blocked(200, article) == (False, "")

    json_payload = '{"items":["' + _pad(60_000) + '"]}'
    assert is_blocked(200, "\ufeff" + json_payload) == (False, "")

    xml_sitemap = (
        '\ufeff<?xml version="1.0" encoding="UTF-8"?>'
        f"<urlset><url><loc>https://example.com/{_pad(60_000)}</loc></url></urlset>"
    )
    assert is_blocked(200, xml_sitemap) == (False, "")

    div_only_app = (
        f"<!doctype html><html><head><script>/*{_pad(55_000)}*/</script></head>"
        "<body><div>"
        + ("Rendered operational status details and dashboard summary metrics. " * 3)
        + "</div></body></html>"
    )
    assert len(div_only_app) > 55_000
    assert is_blocked(200, div_only_app) == (False, "")


def test_large_unclosed_nested_noscript_keeps_real_content_unblocked():
    html = (
        "<!doctype html><html><head>"
        f"<style>/*{_pad(55_000)}*/</style>"
        "</head><body>"
        '<noscript><iframe src="about:blank"></iframe>'
        '<noscript><iframe src="https://example.com/tag"></iframe></noscript>'
        "<article><h1>Headline</h1>"
        "<p>This full article sits after an unclosed nested noscript.</p>"
        "</article>"
        "</body></html>"
    )
    assert len(html) > 55_000
    assert is_blocked(200, html) == (False, "")


@pytest.mark.asyncio
async def test_truncated_large_head_does_not_false_positive_missing_body(tmp_path):
    giant_head_doc = (
        "<!doctype html><html><head>"
        f"<style>/*{_pad(BLOCK_EVIDENCE_CHARS + 20_000)}*/</style>"
        "</head><body><article><h1>Headline</h1>"
        "<p>Genuine article body positioned past the 500 KB head.</p>"
        "</article></body></html>"
    )
    assert is_blocked(200, giant_head_doc[:BLOCK_EVIDENCE_CHARS], truncated=True) == (
        False,
        "",
    )

    strategy = SimpleNamespace(
        update_user_agent=lambda _ua: None,
        crawl=AsyncMock(
            return_value=AsyncCrawlResponse(
                html=giant_head_doc,
                status_code=200,
                response_headers={},
            )
        ),
    )
    crawler = AsyncWebCrawler(
        crawler_strategy=strategy,
        base_directory=str(tmp_path),
        logger=AsyncLogger(verbose=False),
    )
    crawler.browser_config = BrowserConfig(headless=True)
    crawler.ready = True

    result = await crawler.arun(
        url="https://example.com/giant-head",
        config=CrawlerRunConfig(
            max_html_bytes=400_000,
            cache_mode=CacheMode.BYPASS,
        ),
        truncate_html=True,
    )
    assert result.success is True
    assert "no <body> tag" not in (result.error_message or "")


@pytest.mark.asyncio
async def test_truncated_large_script_in_body_does_not_false_positive_shell(tmp_path):
    doc_with_large_body_script = (
        "<!doctype html><html><head><title>App</title></head><body>"
        f"<script>window.__BOOT__='{_pad(BLOCK_EVIDENCE_CHARS)}';</script>"
        "<article><h1>Report</h1>"
        "<p>Real rendered article content positioned past 500 KB script.</p>"
        "</article></body></html>"
    )
    assert is_blocked(
        200, doc_with_large_body_script[:BLOCK_EVIDENCE_CHARS], truncated=True
    ) == (False, "")

    strategy = SimpleNamespace(
        update_user_agent=lambda _ua: None,
        crawl=AsyncMock(
            return_value=AsyncCrawlResponse(
                html=doc_with_large_body_script,
                status_code=200,
                response_headers={},
            )
        ),
    )
    crawler = AsyncWebCrawler(
        crawler_strategy=strategy,
        base_directory=str(tmp_path),
        logger=AsyncLogger(verbose=False),
    )
    crawler.browser_config = BrowserConfig(headless=True)
    crawler.ready = True

    result = await crawler.arun(
        url="https://example.com/large-body-script",
        config=CrawlerRunConfig(
            max_html_bytes=400_000,
            cache_mode=CacheMode.BYPASS,
        ),
        truncate_html=True,
    )
    assert result.success is True
    assert "script_heavy_shell" not in (result.error_message or "")


def test_multi_mb_body_and_fragment_stay_within_event_loop_budget():
    body_paragraphs = "<p>" + ("Market analysis prose block. " * 20) + "</p>"
    multi_mb_article = (
        "<!doctype html><html><head><title>Large</title></head><body>"
        f"<script>window.__NEXT_DATA__='{_pad(1_500_000)}';</script>"
        + (body_paragraphs * 4_500)
        + "</body></html>"
    )
    assert len(multi_mb_article) > 3_000_000

    started = time.perf_counter()
    assert is_blocked(200, multi_mb_article) == (False, "")
    assert (time.perf_counter() - started) < 0.1

    multi_mb_fragment = "<div>" + (body_paragraphs * 5_000) + "</div>"
    assert len(multi_mb_fragment) > 2_500_000
    started = time.perf_counter()
    assert is_blocked(200, multi_mb_fragment) == (False, "")
    assert (time.perf_counter() - started) < 0.1
