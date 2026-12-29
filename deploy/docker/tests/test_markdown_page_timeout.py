import asyncio
from unittest.mock import AsyncMock

import api
import egress_broker
import pytest
from auth import create_access_token
from crawl4ai.config import PAGE_TIMEOUT
from crawl4ai.models import CrawlResult, MarkdownGenerationResult


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {create_access_token({'sub': 'test@example.com'})}"}


def _stub_markdown_crawl(monkeypatch, *, result=None, captured=None):
    crawl_result = result or CrawlResult(
        url="https://example.test/",
        html="<p>ok</p>",
        success=True,
        markdown=MarkdownGenerationResult(
            raw_markdown="# ok",
            markdown_with_citations="",
            references_markdown="",
            fit_markdown="# ok",
        ),
    )

    async def fake_arun(_crawler, *args, **kwargs):
        if captured is not None:
            captured["config"] = kwargs["config"]
        return crawl_result

    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(api, "prefetch_archive", AsyncMock(return_value={}))
    monkeypatch.setattr(api, "acquire_crawler", AsyncMock(return_value=object()))
    monkeypatch.setattr(api, "_dispose_crawler", AsyncMock())
    monkeypatch.setattr(api, "_crawler_arun", fake_arun)
    monkeypatch.setattr(egress_broker, "enforce_egress", lambda _cfg: None)


@pytest.mark.parametrize("requested_ms,expected_ms", [
    (None, PAGE_TIMEOUT),
    (1000, 1000),
    (12000, 12000),
    (60000, 60000),
])
def test_md_page_timeout_ms_threads_into_crawler_config(
    stock_client, server_module, monkeypatch, requested_ms, expected_ms
):
    captured = {}
    _stub_markdown_crawl(monkeypatch, captured=captured)
    # Even if base_config carries a default page_timeout, an explicit request value wins.
    if requested_ms is not None:
        monkeypatch.setitem(server_module.config["crawler"]["base_config"], "page_timeout", 45000)

    payload = {"url": "https://example.test/", "f": "raw"}
    if requested_ms is not None:
        payload["page_timeout_ms"] = requested_ms

    response = stock_client.post("/md", json=payload, headers=_auth_headers())

    assert response.status_code == 200, response.text
    assert captured["config"].page_timeout == expected_ms


@pytest.mark.parametrize("bad_value", [999, 0, -1, 60001, True, 12000.5])
def test_md_page_timeout_ms_rejects_out_of_range_values(
    stock_client, server_module, monkeypatch, bad_value
):
    called = False

    async def spy(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("handle_markdown_request must not run on invalid page_timeout_ms")

    monkeypatch.setattr(server_module, "handle_markdown_request", spy)

    response = stock_client.post(
        "/md",
        json={"url": "https://example.test/", "f": "raw", "page_timeout_ms": bad_value},
        headers=_auth_headers(),
    )

    assert response.status_code == 422, response.text
    assert not called


@pytest.mark.parametrize("wall_clock_s,page_timeout_ms,expected_budget_s", [
    (300, None, 300.0),
    (300, 12000, 300.0),
    (10, 12000, 10.0),
    (0, 12000, None),
    (0, None, None),
])
def test_md_page_timeout_ms_preserves_request_wall_clock_deadline(
    monkeypatch, wall_clock_s, page_timeout_ms, expected_budget_s
):
    from utils import load_config

    cfg = load_config()
    cfg["limits"]["wall_clock_s"] = wall_clock_s
    cfg["crawler"]["base_config"]["page_termination_timeout"] = 5.0
    captured = {}
    _stub_markdown_crawl(monkeypatch, captured=captured)

    observed_budgets = []
    real_await = api._await_before_deadline

    async def spy_await(awaitable, deadline_at):
        now = asyncio.get_running_loop().time()
        observed_budgets.append(None if deadline_at is None else deadline_at - now)
        return await real_await(awaitable, deadline_at)

    monkeypatch.setattr(api, "_await_before_deadline", spy_await)

    asyncio.run(
        api.handle_markdown_request(
            object(),
            "https://example.test/",
            api.FilterType.RAW,
            config=cfg,
            page_timeout_ms=page_timeout_ms,
        )
    )

    assert len(observed_budgets) == 3
    if expected_budget_s is None:
        assert all(budget is None for budget in observed_budgets)
    else:
        assert observed_budgets[0] == pytest.approx(expected_budget_s, abs=0.5)
    assert captured["config"].page_timeout == (page_timeout_ms or PAGE_TIMEOUT)
    assert captured["config"].page_termination_timeout == 5.0


@pytest.mark.parametrize("kind", ["fit", "bm25"])
def test_filtered_markdown_never_writes_shared_cache(monkeypatch, kind):
    from crawl4ai import CacheMode
    from utils import load_config
    captured = {}
    _stub_markdown_crawl(monkeypatch, captured=captured)
    asyncio.run(api.handle_markdown_request(
        object(), "https://example.test/", api.FilterType(kind),
        cache="1", config=load_config(),
    ))
    assert captured["config"].cache_mode is CacheMode.BYPASS


@pytest.mark.parametrize("requests", [
    [("bm25", "apples"), ("bm25", "oranges")],
    [("bm25", "oranges"), ("bm25", "apples")],
    [("raw", None), ("fit", None)],
])
def test_md_cache_does_not_reuse_filtered_markdown(monkeypatch, requests):
    from crawl4ai import CacheMode
    from utils import load_config

    html = ("<html><body><h2>Apples harvest guide</h2>"
            "<p>Apples grow in orchards and ripen during autumn harvest.</p>"
            "<h2>Oranges harvest guide</h2>"
            "<p>Oranges grow in groves and ripen during winter harvest.</p>"
            "<p>Bananas grow in tropical climates with abundant sunshine.</p>"
            "<p>Grapes grow on vines and are cultivated around the world.</p>"
            "<p>Pears grow on trees and provide a sweet seasonal crop.</p>"
            "</body></html>")
    cached = None
    _stub_markdown_crawl(monkeypatch)

    async def crawl(_crawler, *, url, config, **_kwargs):
        nonlocal cached
        if config.cache_mode == CacheMode.ENABLED and cached is not None:
            return cached
        markdown = config.markdown_generator.generate_markdown(html, base_url=url)
        cached = CrawlResult(url=url, html=html, success=True, markdown=markdown)
        return cached

    monkeypatch.setattr(api, "_crawler_arun", crawl)
    outputs = []
    for kind, query in requests:
        markdown, _ = asyncio.run(api.handle_markdown_request(
            object(), "https://example.test/", api.FilterType(kind),
            query=query, cache="1", config=load_config(),
        ))
        outputs.append(markdown)
    if requests[0][0] == "bm25":
        assert requests[0][1] in outputs[0].lower()
        assert requests[1][1] in outputs[1].lower()
        assert outputs[0] != outputs[1]
    else:
        assert outputs[1]
        assert outputs[1] == cached.markdown.fit_markdown


def test_md_page_timeout_returns_classified_502_page_timeout(
    stock_client, server_module, monkeypatch, caplog
):
    from test_api_crawl_failures import _markdown_terminal_events

    _stub_markdown_crawl(
        monkeypatch,
        result=CrawlResult(
            url="https://example.test/",
            html="",
            success=False,
            error_message="Error: Page timeout after 12000ms at async_crawler_strategy.py:807",
        ),
    )
    caplog.set_level("INFO", logger=server_module.__name__)

    response = stock_client.post(
        "/md",
        json={"url": "https://example.test/", "f": "raw", "page_timeout_ms": 12000},
        headers=_auth_headers(),
    )

    assert response.status_code == 502
    assert "Page timeout after 12000ms" in response.json()["detail"]
    event, = _markdown_terminal_events(caplog)
    assert " reason=page_timeout " in event
