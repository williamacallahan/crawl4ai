"""Tests for structured renderer-crash telemetry in logs, terminal events, and Sentry."""

import asyncio
import json
import logging
import re
from unittest.mock import AsyncMock

import pytest
import sentry_sdk
from sentry_sdk.integrations.logging import LoggingIntegration

from crawl4ai.models import CrawlResult, MarkdownGenerationResult
from crawl_job_queue import _log_job_terminal
from error_reporting import sanitize_renderer_crash_telemetry
from md_terminal import MarkdownTerminalMiddleware, note_failure
from utils import (
    format_renderer_crash_fields,
    public_crawl_error,
    sanitize_log_url,
)

SAMPLE_TELEMETRY = {
    "renderer_crashed": True,
    "crash_count": 2,
    "crash_reason": "oom",
    "crash_status": "oom",
    "error_code": 5,
    "target_id": "TARGET-42",
    "browser_pid": 1234,
    "renderer_pids": [401, 402],
    "browser_connected": True,
}


def test_sanitize_log_url_strips_query_fragment_and_userinfo():
    assert sanitize_log_url("https://target.example/product") == "https://target.example/product"
    assert (
        sanitize_log_url("https://alice:topsecret@target.example:8443/product?api_key=sk-123#frag")
        == "https://target.example:8443/product"
    )
    assert sanitize_log_url("raw:<html>secret</html>") == "raw:<omitted>"
    assert sanitize_log_url(None) == "unknown"


def test_public_crawl_error_logs_structured_crash_fields_and_sentry_tags_and_extras(caplog):
    captured_events = []

    class _CaptureTransport(sentry_sdk.transport.Transport):
        def capture_envelope(self, envelope):
            for item in envelope.items:
                if item.type == "event":
                    captured_events.append(item.get_event())

    sentry_sdk.init(
        dsn="https://public@example.invalid/1",
        transport=_CaptureTransport(),
        integrations=[LoggingIntegration(level=logging.INFO, event_level=logging.ERROR)],
    )
    try:
        raw = 'Unexpected error in _crawl_web at line 1515 in /app/crawl4ai/async_crawler_strategy.py: Error: Target page crashed'
        target_url = "https://user:secret@target.example/product?token=topsecret"
        with caplog.at_level("WARNING", logger="utils"):
            detail = public_crawl_error(raw, target_url, crash_telemetry=SAMPLE_TELEMETRY)
    finally:
        sentry_sdk.init(dsn=None)

    match = re.fullmatch(r"Crawl failed \(correlation_id=([0-9a-f]{12})\)", detail)
    assert match is not None
    cid = match.group(1)
    assert detail.correlation_id == cid

    [record] = [r for r in caplog.records if r.name == "utils"]
    message = record.getMessage()
    assert record.levelname == "ERROR"
    assert f"[cid={cid}]" in message
    assert "url=https://target.example/product" in message
    for expected in (
        "renderer_crashed=true",
        "crash_count=2",
        "crash_reason=oom",
        "crash_status=oom",
        "error_code=5",
        "target_id=TARGET-42",
        "browser_pid=1234",
        "renderer_pids=401,402",
        "browser_connected=true",
    ):
        assert expected in message
    for secret in ("topsecret", "user:secret", "token="):
        assert secret not in message

    assert len(captured_events) == 1
    event = captured_events[0]
    assert event["tags"]["renderer_crashed"] == "true"
    assert event["tags"]["crash_reason"] == "oom"
    assert event["tags"]["crash_status"] == "oom"
    assert event["tags"]["crash_error_code"] == "5"
    assert event["tags"]["browser_connected"] == "true"
    assert event["extra"]["correlation_id"] == cid
    assert event["extra"]["target_url"] == "https://target.example/product"
    assert event["extra"]["browser_pid"] == 1234
    assert event["extra"]["renderer_pids"] == [401, 402]
    assert event["extra"]["target_id"] == "TARGET-42"
    assert event["contexts"]["renderer_crash"]["error_code"] == 5
    serialized_event = json.dumps(event)
    assert "topsecret" not in serialized_event
    assert "user:secret" not in serialized_event


def test_public_crawl_error_without_crash_telemetry_keeps_existing_behavior(caplog):
    with caplog.at_level("WARNING", logger="utils"):
        detail = public_crawl_error("Blocked by anti-bot protection: challenge", "https://target.example/p")
    assert detail == "Blocked by anti-bot protection: challenge"
    assert not caplog.records


def test_sanitize_and_format_crash_telemetry_degrades_safely():
    assert sanitize_renderer_crash_telemetry(None) is None
    assert sanitize_renderer_crash_telemetry({"renderer_crashed": False}) is None
    assert format_renderer_crash_fields(None) == []
    fields = format_renderer_crash_fields({
        "renderer_crashed": True,
        "crash_status": "oom\r\nforged=1",
        "browser_pid": True,
        "renderer_pids": [101, "bad", -1, True, 202],
        "last_renderer_rss_bytes": 700_000_000,
    })
    assert "renderer_crashed=true" in fields
    assert "crash_status=oomforged1" in fields
    assert "renderer_pids=101,202" in fields
    assert "last_renderer_rss_bytes=700000000" in fields
    assert not any(field.startswith("browser_pid=") for field in fields)
    assert "last_renderer_rss_bytes" not in (
        sanitize_renderer_crash_telemetry({"renderer_crashed": True, "last_renderer_rss_bytes": -1}) or {}
    )


def test_md_terminal_middleware_forwards_crash_telemetry_without_breaking_success():
    emitted = []

    async def inner(scope, _receive, send):
        note_failure(
            scope.setdefault("state", {}),
            correlation_id="abcdef012345",
            detail="Crawl failed (correlation_id=abcdef012345)",
            status_code=502,
            crash_telemetry=SAMPLE_TELEMETRY,
        )
        await send({"type": "http.response.start", "status": 502, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    middleware = MarkdownTerminalMiddleware(
        inner,
        emit=lambda *args: emitted.append(args),
        correlation=lambda _scope: ("trace1", "client1"),
    )

    async def run():
        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(_msg):
            pass

        await middleware({"type": "http", "path": "/md"}, receive, send)

    asyncio.run(run())
    assert len(emitted) == 1
    assert emitted[0][1] == 502
    assert emitted[0][5] == "abcdef012345"
    assert emitted[0][7] == SAMPLE_TELEMETRY


def test_job_terminal_logger_emits_renderer_crash_telemetry_and_correlation_id(caplog):
    payload = {
        "created_at": "2026-12-05T08:00:00",
        "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736",
    }
    with caplog.at_level("INFO", logger="crawl_job_queue"):
        _log_job_terminal(
            "crawl_abc123",
            payload,
            1,
            "failed",
            "Every crawled URL failed",
            crash_telemetry=SAMPLE_TELEMETRY,
            correlation_id="abcdef012345",
        )
    [terminal] = [r.getMessage() for r in caplog.records if "event=job_terminal" in r.getMessage()]
    for expected in (
        "task_id=crawl_abc123",
        "status=failed",
        "reason=all_urls_failed",
        "trace_id=4bf92f3577b34da6a3ce929d0e0e4736",
        "correlation_id=abcdef012345",
        "renderer_crashed=true",
        "crash_count=2",
        "crash_reason=oom",
        "crash_status=oom",
        "error_code=5",
        "target_id=TARGET-42",
        "browser_pid=1234",
        "renderer_pids=401,402",
        "browser_connected=true",
    ):
        assert expected in terminal


def test_job_terminal_worker_complete_logs_renderer_crash_telemetry(caplog):
    from api import CrawlResponse
    from crawl_job_worker import CrawlJobWorker
    from test_crawl_job_queue import FakeRedis, NoopWebhook, enqueue, queue_config

    redis = FakeRedis()
    config = queue_config()
    queue, task_id = enqueue(redis, config)

    async def crashing_crawl(_payload):
        return CrawlResponse(
            {"success": False, "results": [{"url": "https://target.example/p", "success": False, "error_message": "Crawl failed (correlation_id=abcdef012345)"}]},
            crash_telemetry=SAMPLE_TELEMETRY,
            correlation_id="abcdef012345",
        )

    async def exercise():
        entry = (await queue.read_new("worker-a"))[0]
        worker = CrawlJobWorker(queue, config, "worker-a", crawl=crashing_crawl, webhook_service=NoopWebhook())
        with caplog.at_level("INFO", logger="crawl_job_queue"):
            await worker.process(entry)

    asyncio.run(exercise())
    [terminal] = [r.getMessage() for r in caplog.records if "event=job_terminal" in r.getMessage()]
    for expected in (
        f"task_id={task_id}",
        "status=failed",
        "correlation_id=abcdef012345",
        "renderer_crashed=true",
        "crash_count=2",
        "crash_reason=oom",
        "crash_status=oom",
        "error_code=5",
        "target_id=TARGET-42",
        "browser_pid=1234",
        "renderer_pids=401,402",
        "browser_connected=true",
    ):
        assert expected in terminal


def test_md_and_crawl_routes_emit_crash_telemetry_without_client_leak(
    stock_client, server_module, monkeypatch, caplog
):
    import api
    import crawler_pool
    import egress_broker
    from auth import create_access_token

    raw_error = 'Unexpected error in _crawl_web at line 1515 in /app/crawl4ai/async_crawler_strategy.py: Error: Target page crashed'
    crashed_result = CrawlResult(
        url="https://target.example/product?token=topsecret",
        html="",
        success=False,
        error_message=raw_error,
        renderer_crash_telemetry=dict(SAMPLE_TELEMETRY),
    )

    class CrashingCrawler:
        async def arun(self, *args, **kwargs):
            return crashed_result

    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(crawler_pool, "get_crawler", AsyncMock(return_value=CrashingCrawler()))
    monkeypatch.setattr(crawler_pool, "release_crawler", AsyncMock())
    monkeypatch.setattr(egress_broker, "enforce_egress", lambda _cfg: None)

    token = create_access_token({"sub": "test@example.com"})
    headers = {"Authorization": f"Bearer {token}"}

    caplog.set_level("INFO")
    md_response = stock_client.post(
        "/md",
        json={"url": "https://target.example/product?token=topsecret", "f": "raw"},
        headers=headers,
    )
    assert md_response.status_code == 502
    assert "TARGET-42" not in md_response.text
    assert "browser_pid" not in md_response.text
    md_cid = md_response.json()["correlation_id"]

    [md_terminal] = [
        r.getMessage() for r in caplog.records
        if r.getMessage().startswith("event=md_terminal ")
    ]
    assert f"correlation_id={md_cid}" in md_terminal
    assert "renderer_crashed=true" in md_terminal
    assert "crash_status=oom" in md_terminal
    assert "error_code=5" in md_terminal
    assert "target_id=TARGET-42" in md_terminal
    assert "browser_pid=1234" in md_terminal
    assert "renderer_pids=401,402" in md_terminal
    assert "browser_connected=true" in md_terminal
    assert "topsecret" not in md_terminal

    caplog.clear()
    crawl_response = stock_client.post(
        "/crawl",
        json={"urls": ["https://target.example/product?token=topsecret"]},
        headers=headers,
    )
    assert crawl_response.status_code == 502
    assert "TARGET-42" not in crawl_response.text
    assert "browser_pid" not in crawl_response.text
    [crawl_failure] = [r for r in caplog.records if r.name == "utils"]
    assert crawl_failure.levelname == "ERROR"
    assert "url=https://target.example/product" in crawl_failure.getMessage()
    assert "renderer_crashed=true" in crawl_failure.getMessage()
    assert "target_id=TARGET-42" in crawl_failure.getMessage()
    assert "topsecret" not in crawl_failure.getMessage()


def test_md_success_omits_crash_telemetry_fields(stock_client, server_module, monkeypatch, caplog):
    import api
    import crawler_pool
    import egress_broker
    from auth import create_access_token

    ok_result = CrawlResult(
        url="https://target.example/ok",
        html="<p>ok</p>",
        success=True,
        markdown=MarkdownGenerationResult(
            raw_markdown="ok", fit_markdown="ok",
            markdown_with_citations="ok", references_markdown="",
        ),
    )

    class OkCrawler:
        async def arun(self, *args, **kwargs):
            return ok_result

    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(crawler_pool, "get_crawler", AsyncMock(return_value=OkCrawler()))
    monkeypatch.setattr(crawler_pool, "release_crawler", AsyncMock())
    monkeypatch.setattr(egress_broker, "enforce_egress", lambda _cfg: None)

    token = create_access_token({"sub": "test@example.com"})
    caplog.set_level("INFO", logger=server_module.__name__)
    response = stock_client.post(
        "/md",
        json={"url": "https://target.example/ok", "f": "raw"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    [md_terminal] = [
        r.getMessage() for r in caplog.records
        if r.getMessage().startswith("event=md_terminal ")
    ]
    assert "renderer_crashed=" not in md_terminal
    assert "browser_pid=" not in md_terminal
