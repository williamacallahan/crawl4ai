"""A relative <base href> must be resolved against the page URL (upstream fb73fa01)."""
from crawl4ai.content_scraping_strategy import LXMLWebScrapingStrategy

PAGE_URL = "https://example.com/app/index.html"


def _internal_hrefs(base_tag: str):
    html = f"<html><head>{base_tag}</head><body><a href='page.html'>Page</a></body></html>"
    result = LXMLWebScrapingStrategy()._scrap(PAGE_URL, html)
    return [link["href"] for link in result["links"]["internal"]]


def test_absolute_base_href_is_kept():
    assert _internal_hrefs("<base href='https://cdn.example.com/docs/'>") == [
        "https://cdn.example.com/docs/page.html"
    ]


def test_root_relative_base_href_is_resolved_against_the_page():
    assert _internal_hrefs("<base href='/sub/'>") == ["https://example.com/sub/page.html"]


def test_document_relative_base_href_is_resolved_against_the_page():
    assert _internal_hrefs("<base href='sub/'>") == ["https://example.com/app/sub/page.html"]


def test_no_base_href_still_resolves_against_the_page():
    assert _internal_hrefs("") == ["https://example.com/app/page.html"]

