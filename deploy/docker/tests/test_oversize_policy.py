import api
import pytest
from auth import create_access_token
from job import CrawlJobPayload
from pydantic import ValidationError
from utils import load_config

from crawl4ai import CrawlerRunConfig
from crawl4ai.async_configs import Provenance, UntrustedConfigError
from crawl4ai.models import CrawlResult


def _effective(params):
    request_config = {"type": "CrawlerRunConfig", "params": params}
    loaded = CrawlerRunConfig.load(request_config, provenance=Provenance.UNTRUSTED)
    return api.apply_server_crawler_defaults(loaded, request_config, load_config())


def _server_limit():
    return load_config()["crawler"]["base_config"]["max_html_bytes"]


def test_untrusted_request_omitting_both_fields_gets_server_defaults():
    effective = _effective({})

    assert effective.max_html_bytes == _server_limit()
    assert effective.oversize_policy == "reject"


def test_untrusted_request_may_opt_in_and_lower_the_limit():
    effective = _effective({"max_html_bytes": 1024, "oversize_policy": "truncate"})

    assert effective.max_html_bytes == 1024
    assert effective.oversize_policy == "truncate"


def test_untrusted_request_cannot_raise_the_limit_above_the_server_limit():
    assert _effective({"max_html_bytes": _server_limit() * 10}).max_html_bytes == _server_limit()


@pytest.mark.parametrize(
    "params",
    [
        {"max_html_bytes": 0}, {"max_html_bytes": -5}, {"max_html_bytes": True},
        {"max_html_bytes": "1024"}, {"max_html_bytes": 1.5}, {"oversize_policy": "clip"},
    ],
)
def test_untrusted_request_rejects_invalid_oversize_fields(params):
    with pytest.raises(UntrustedConfigError):
        _effective(params)


def test_md_opt_in_reaches_the_handler_and_marks_the_response(stock_client, server_module, monkeypatch):
    seen = {}

    async def handler(*_args, **kwargs):
        seen.update(kwargs)
        return "# Page", CrawlResult(
            url="https://example.test/", html="<p>x</p>", success=True,
            html_truncated=kwargs["oversize_policy"] == "truncate", html_original_bytes=9_500_000
            if kwargs["oversize_policy"] == "truncate" else None,
        )

    auth = {"Authorization": f"Bearer {create_access_token({'sub': 'test@example.com'})}"}
    monkeypatch.setattr(server_module, "handle_markdown_request", handler)

    whole = stock_client.post("/md", json={"url": "https://example.test/"}, headers=auth)
    assert whole.status_code == 200, whole.text
    assert seen["oversize_policy"] == "reject"
    assert "X-Crawl4ai-Html-Truncated" not in whole.headers
    assert whole.json()["html_truncated"] is False

    cut = stock_client.post(
        "/md", json={"url": "https://example.test/", "oversize_policy": "truncate"}, headers=auth
    )
    assert cut.status_code == 200, cut.text
    assert seen["oversize_policy"] == "truncate"
    assert cut.headers["X-Crawl4ai-Html-Truncated"] == "9500000"
    assert cut.json()["html_truncated"] is True
    assert cut.json()["html_original_bytes"] == 9_500_000

    invalid = stock_client.post(
        "/md", json={"url": "https://example.test/", "oversize_policy": "clip"}, headers=auth
    )
    assert invalid.status_code == 422


def test_projected_results_keep_the_truncation_marker():
    truncated = {"url": "u", "markdown": "m", "html": "h", "html_truncated": True, "html_original_bytes": 99}
    whole = {"url": "u", "markdown": "m", "html": "h", "html_truncated": False, "html_original_bytes": None}

    assert api._project_crawl_result(truncated, ["markdown"]) == {
        "markdown": "m", "html_truncated": True, "html_original_bytes": 99,
    }
    assert api._project_crawl_result(whole, ["markdown"]) == {"markdown": "m"}
    assert api._project_crawl_result(whole, ["html_truncated"]) == {"html_truncated": False}


def test_crawl_job_accepts_truncation_fields_as_result_fields():
    payload = CrawlJobPayload(
        urls=["https://example.test/"], result_fields=["markdown", "html_truncated", "html_original_bytes"]
    )
    assert payload.result_fields == ["markdown", "html_truncated", "html_original_bytes"]
    with pytest.raises(ValidationError):
        CrawlJobPayload(urls=["https://example.test/"], result_fields=["html"])
