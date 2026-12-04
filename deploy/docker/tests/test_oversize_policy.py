import json
from unittest.mock import AsyncMock

import api
import pytest
from auth import create_access_token
from crawl4ai import AsyncWebCrawler
from crawl_job_queue import CrawlJobQueue
from crawl4ai.models import AsyncCrawlResponse


def test_job_payload_does_not_publish_markdown_options(effective_config):
    queue = CrawlJobQueue(None, effective_config)
    job = json.loads(queue._canonical_payload(
        urls=["https://example.test/"], browser_config={},
        crawler_config={"oversize_policy": "truncate", "max_html_bytes": 10},
        result_fields=None, webhook_config=None, created_at="2026-12-04T00:00:00Z", owner="test",
    ))
    fields = job["crawler_config"]["params"]
    assert "oversize_policy" not in fields
    assert "max_html_bytes" not in fields


@pytest.mark.parametrize("request_policy,mounted_policy,status,partial", [
    (None, None, 502, False), ("reject", "truncate", 502, False),
    ("truncate", "reject", 200, True), (None, "truncate", 200, True),
    ("clip", None, 422, False),
])
def test_md_oversize_policy(stock_client, server_module, monkeypatch, tmp_path,
                            request_policy, mounted_policy, status, partial):
    url = "https://example.test/"
    html = "<p>" + "article text " * 100 + "</p>"
    crawler = AsyncWebCrawler(base_directory=str(tmp_path))
    crawler.ready = True
    monkeypatch.setattr(crawler.crawler_strategy, "crawl", AsyncMock(return_value=AsyncCrawlResponse(
        html=html, status_code=200, response_headers={},
    )))
    monkeypatch.setattr(api, "validate_url_destination", lambda _: None)
    monkeypatch.setattr(api, "acquire_crawler", AsyncMock(return_value=crawler))
    monkeypatch.setattr(api, "_dispose_crawler", AsyncMock())
    base = server_module.config["crawler"]["base_config"]
    monkeypatch.setitem(base, "max_html_bytes", 800)
    if mounted_policy:
        monkeypatch.setitem(base, "oversize_policy", mounted_policy)
    response = stock_client.post("/md", json={"url": url, "f": "raw", **(
        {"oversize_policy": request_policy} if request_policy else {}
    )}, headers={"Authorization": f"Bearer {create_access_token({'sub': 'test@example.com'})}"})
    assert response.status_code == status, response.text
    if partial:
        assert "article text" in response.json()["markdown"]
        assert response.json()["html_truncated"] is True
        assert response.json()["html_original_bytes"] == len(html)
        assert response.headers["X-Crawl4ai-Html-Truncated"] == str(len(html))
    elif status == 502:
        assert response.json()["detail"] == f"html_too_large: {len(html)} exceeds 800"
        assert response.json()["html"] == ""


def test_md_failure_marks_partial_capture(stock_client, server_module, monkeypatch):
    from fastapi import HTTPException
    from crawl4ai.models import CrawlResult

    result = CrawlResult(url="https://example.test/", html="<p>partial", success=False,
                         html_original_bytes=9000000)
    monkeypatch.setattr(server_module, "handle_markdown_request", AsyncMock(
        side_effect=api.MarkdownFailure(HTTPException(502, "failed"), result)))
    response = stock_client.post("/md", json={"url": result.url, "oversize_policy": "truncate"},
        headers={"Authorization": f"Bearer {create_access_token({'sub': 'test@example.com'})}"})
    assert response.status_code == 502
    assert response.json()["html"] == result.html
    assert response.json()["html_truncated"] is True
    assert response.json()["html_original_bytes"] == result.html_original_bytes
    assert response.headers["X-Crawl4ai-Html-Truncated"] == str(result.html_original_bytes)
