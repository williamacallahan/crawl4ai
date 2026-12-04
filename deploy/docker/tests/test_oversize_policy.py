import api
from auth import create_access_token
from utils import load_config

from crawl4ai import CrawlerRunConfig
from crawl4ai.models import CrawlResult


def test_request_cannot_raise_html_limit_above_server_limit():
    server_limit = load_config()["crawler"]["base_config"]["max_html_bytes"]
    request_config = {"type": "CrawlerRunConfig", "params": {"max_html_bytes": server_limit * 10}}
    loaded = CrawlerRunConfig.load(request_config)

    api.apply_server_crawler_defaults(loaded, request_config, load_config())

    assert loaded.max_html_bytes == server_limit
    assert loaded.oversize_policy == "truncate"


def test_request_may_lower_html_limit():
    request_config = {"type": "CrawlerRunConfig", "params": {"max_html_bytes": 1024}}
    loaded = CrawlerRunConfig.load(request_config)

    api.apply_server_crawler_defaults(loaded, request_config, load_config())

    assert loaded.max_html_bytes == 1024


def test_md_reports_truncated_html_in_a_response_header(stock_client, server_module, monkeypatch):
    async def truncated_page(*_args, **_kwargs):
        return "# Page", CrawlResult(
            url="https://example.test/", html="<p>x</p>", success=True,
            html_truncated=True, html_original_bytes=9_500_000,
        )

    async def whole_page(*_args, **_kwargs):
        return "# Page", CrawlResult(url="https://example.test/", html="<p>x</p>", success=True)

    auth = {"Authorization": f"Bearer {create_access_token({'sub': 'test@example.com'})}"}

    monkeypatch.setattr(server_module, "handle_markdown_request", truncated_page)
    truncated = stock_client.post("/md", json={"url": "https://example.test/"}, headers=auth)
    assert truncated.status_code == 200, truncated.text
    assert truncated.headers["X-Crawl4ai-Html-Truncated"] == "9500000"

    monkeypatch.setattr(server_module, "handle_markdown_request", whole_page)
    whole = stock_client.post("/md", json={"url": "https://example.test/"}, headers=auth)
    assert whole.status_code == 200, whole.text
    assert "X-Crawl4ai-Html-Truncated" not in whole.headers
