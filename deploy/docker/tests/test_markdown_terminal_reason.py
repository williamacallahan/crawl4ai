import pytest
from fastapi import HTTPException
from crawl4ai.models import CrawlResult

from test_api_crawl_failures import _install_markdown_crawler, _markdown_terminal_events
from utils import failure_reason


@pytest.mark.parametrize("detail,status,expected", [
    ("", 502, "unknown"),
    (None, 502, "unknown"),
    ("Upstream refused https://example.invalid/?tag=net::ERR_PRIVATE_MARKER", 502, "unclassified"),
    ("Crawl failed: net::ERR_PRIVATE_MARKER", 502, "navigation_error_other"),
    ("Crawl failed: Page timeout after 60000ms (correlation_id=abcdef012345)", 502, "page_timeout"),
    ("Crawl failed: Target closed: browser drained by the resource watchdog "
     "(correlation_id=abcdef012345)", 502, "browser_drained"),
    ("Crawl failed: net::ERR_NAME_NOT_RESOLVED (correlation_id=abcdef012345)", 502,
     "err_name_not_resolved"),
    ("Crawl failed: Timeout 30000ms exceeded", 502, "navigation_timeout"),
    ("Error: Page timeout after 60000ms", 502, "page_timeout"),
    ("Blocked by anti-bot protection: challenge at https://private.example/x", 502, "anti_bot"),
    ("see https://x.example/anti-bot", 502, "unclassified"),
    ("Target navigation refused: Page.goto: net::ERR_CERT_AUTHORITY_INVALID at https://example.invalid/",
     502, "err_cert_authority_invalid"),
    ("Target navigation refused: Page.goto: net::ERR_PRIVATE_MARKER at https://example.invalid/",
     502, "navigation_error_other"),
    ("Target navigation refused: Download is starting", 502, "unclassified"),
    ("Every crawled URL failed", 500, "all_urls_failed"),
    ("Crawl job exhausted its retry budget before execution", 500, "retry_budget_exhausted"),
    ("result_too_large: 99 bytes", 500, "result_too_large"),
    ("Durable crawl job payload is missing", 500, "payload_missing"),
    ("Crawl failed (correlation_id=abcdef012345)", 502, "withheld_server_fault"),
    ("Crawl exceeded the time limit", 504, "time_limit"),
    ("something upstream said https://private.example/x", 502, "unclassified"),
])
def test_failure_reason_is_a_closed_token(detail, status, expected):
    assert failure_reason(detail, status) == expected


def test_markdown_terminal_event_carries_reason_without_upstream_text(
    stock_client, server_module, monkeypatch, caplog
):
    raw_error = "Blocked by anti-bot protection: challenge"
    _install_markdown_crawler(
        monkeypatch,
        CrawlResult(url="https://private.example/x", html="", success=False, error_message=raw_error),
    )
    from auth import create_access_token

    caplog.set_level("INFO", logger=server_module.__name__)
    token = create_access_token({"sub": "test@example.com"})
    response = stock_client.post(
        "/md",
        json={"url": "https://private.example/x", "f": "raw"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 502
    event, = _markdown_terminal_events(caplog)
    assert " reason=anti_bot" in event
    correlation_id = response.json()["correlation_id"]
    assert f"correlation_id={correlation_id}" in event
    assert response.json()["detail"] == raw_error
    assert raw_error not in event


@pytest.mark.parametrize("raw_error,reason", [
    ("Upstream refused https://example.invalid/?tag=net::ERR_PRIVATE_MARKER", "unclassified"),
    ("Page timeout after 60000ms at async_crawler_strategy.py:1270", "page_timeout"),
])
def test_markdown_terminal_event_reason_is_fixed_for_hostile_and_withheld_text(
    stock_client, server_module, monkeypatch, caplog, raw_error, reason
):
    _install_markdown_crawler(
        monkeypatch,
        CrawlResult(url="https://private.example/x", html="", success=False,
                    error_message=(f"Error: {raw_error}" if reason == "page_timeout" else raw_error)),
    )
    from auth import create_access_token

    caplog.set_level("INFO", logger=server_module.__name__)
    token = create_access_token({"sub": "test@example.com"})
    response = stock_client.post(
        "/md", json={"url": "https://private.example/x", "f": "raw"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 502
    event, = _markdown_terminal_events(caplog)
    assert f" reason={reason} " in event
    assert "private_marker" not in event.lower()


def test_markdown_non_render_5xx_responses_share_the_terminal_event_id(
    stock_client, server_module, monkeypatch, caplog
):
    import api
    from egress_broker import TargetResolutionUnavailable
    from auth import create_access_token

    async def deadline_spent(*args, **kwargs):
        raise HTTPException(status_code=504, detail="Crawl exceeded the time limit")

    async def dns_unavailable(*args, **kwargs):
        raise TargetResolutionUnavailable("resolver down")

    caplog.set_level("INFO", logger=server_module.__name__)
    token = create_access_token({"sub": "test@example.com"})
    for raiser, expected_status, headers in (
        (deadline_spent, 504, False), (dns_unavailable, 503, True),
    ):
        caplog.clear()
        monkeypatch.setattr(server_module, "handle_markdown_request", raiser)
        response = stock_client.post(
            "/md", json={"url": "https://private.example/x", "f": "raw"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert response.status_code == expected_status
        event, = _markdown_terminal_events(caplog)
        assert f"correlation_id={response.json()['correlation_id']}" in event
        assert f"status={expected_status} " in event
        assert (response.headers.get("Retry-After") == "30") is headers


def test_last_attempt_runtime_failure_logs_the_retry_budget_reason(caplog):
    import asyncio

    from crawl_job_worker import CrawlJobWorker
    from test_crawl_job_queue import FakeRedis, NoopWebhook, enqueue, queue_config

    redis = FakeRedis()
    config = queue_config(max_attempts=2)
    queue, _task_id = enqueue(redis, config)
    entry = asyncio.run(queue.read_new("worker-a"))[0]

    async def crawl(_payload):
        raise RuntimeError("upstream unavailable")

    worker = CrawlJobWorker(queue, config, "worker-a", crawl=crawl, webhook_service=NoopWebhook())
    with caplog.at_level("INFO", logger="crawl_job_queue"):
        asyncio.run(worker.process(entry))
        assert not [r for r in caplog.records if "event=job_terminal" in r.getMessage()]
        asyncio.run(worker.process(entry))
    [terminal] = [r.getMessage() for r in caplog.records if "event=job_terminal" in r.getMessage()]
    assert "status=failed" in terminal
    assert "reason=retry_budget_exhausted" in terminal
