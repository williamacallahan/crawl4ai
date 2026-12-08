"""Boundary tests for Tier 3 empty-shell detection on >50 KB pages."""

import time

from crawl4ai.antibot_detector import is_blocked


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


def test_large_page_tier3_completes_quickly():
    big_shell = (
        f"<!doctype html><html><head><style>/*{_pad(500_000)}*/</style></head>"
        "<body><div id='root'></div><script src='/app.js'></script></body></html>"
    )
    started = time.perf_counter()
    blocked, _ = is_blocked(200, big_shell)
    elapsed = time.perf_counter() - started
    assert blocked is True
    assert elapsed < 0.5
