"""Tests for Sentry error fingerprinting and non-streaming unexpected-result handling."""

import asyncio
import logging
from unittest.mock import AsyncMock

import api
import crawler_pool
import sentry_sdk
from crawl4ai.models import CrawlResult
from sentry_sdk.integrations.logging import LoggingIntegration
from sentry_sdk.transport import Transport
from utils import public_crawl_error


def _capture_sentry_events(fn):
    events = []

    class _CaptureTransport(Transport):
        def capture_envelope(self, envelope):
            for item in envelope.items:
                if item.type == "event":
                    events.append(item.get_event())

    sentry_sdk.init(
        dsn="https://public@example.invalid/1",
        transport=_CaptureTransport(),
        integrations=[LoggingIntegration(level=logging.INFO, event_level=logging.ERROR)],
    )
    try:
        return fn(), events
    finally:
        sentry_sdk.init(dsn=None)


def _minimal_config(base_config=None):
    return {
        "crawler": {
            "base_config": base_config or {},
            "pool": {"max_pages": 2},
            "memory_threshold_percent": 95,
            "recovery_threshold_percent": 80,
            "rate_limiter": {"enabled": False, "base_delay": [0, 0]},
            "browser": {"kwargs": {}, "extra_args": []},
            "timeouts": {"stream_init": 30.0, "batch_process": 300.0},
        },
        "limits": {"wall_clock_s": 60},
    }


def test_correlated_errors_emit_distinct_sentry_fingerprints_per_failure_class():
    raw = 'Unexpected error in _crawl_web at line 10 (/app/x.py): boom'

    def emit():
        public_crawl_error(
            raw,
            "https://target.example/a",
            crash_telemetry={"renderer_crashed": True, "crash_reason": "oom", "error_code": 5},
        )
        public_crawl_error(
            raw,
            "https://target.example/b",
            crash_telemetry={"renderer_crashed": True, "crash_reason": "crashed", "error_code": 139},
        )
        public_crawl_error(
            raw,
            "https://target.example/c",
            failure_telemetry={"hop": "target", "phase": "admit_page"},
        )
        public_crawl_error(
            raw,
            "https://target.example/d",
            failure_telemetry={"hop": "target", "phase": "navigation"},
        )

    _, events = _capture_sentry_events(emit)
    fingerprints = [event["fingerprint"] for event in events]
    assert fingerprints == [
        ["crawl4ai", "renderer_crash", "oom", "5"],
        ["crawl4ai", "renderer_crash", "crashed", "139"],
        ["crawl4ai", "crawl_failure", "withheld_server_fault", "target", "admit_page"],
        ["crawl4ai", "crawl_failure", "withheld_server_fault", "target", "navigation"],
    ]


def test_nonstream_crawl_closes_and_fingerprints_unexpected_async_generator(monkeypatch, caplog):
    closed = []

    async def unexpected_stream():
        try:
            yield CrawlResult(url="https://target.example/a", html="ok", success=True)
        finally:
            closed.append(True)

    generator = unexpected_stream()

    class BadCrawler:
        async def arun_many(self, *args, **kwargs):
            return generator

    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(crawler_pool, "get_crawler", AsyncMock(return_value=BadCrawler()))
    monkeypatch.setattr(crawler_pool, "release_crawler", AsyncMock())

    async def run():
        # Prime the generator so its finally block executes on aclose().
        await generator.__anext__()
        return await api.handle_crawl_request(
            urls=["https://target.example/a", "https://target.example/b"],
            browser_config={},
            crawler_config={"stream": True},
            config=_minimal_config(),
        )

    caplog.set_level(logging.ERROR, logger="utils")
    result, events = _capture_sentry_events(lambda: asyncio.run(run()))

    assert closed == [True]
    assert result["success"] is False
    assert result["results"][0]["error_message"].startswith("Crawl failed (correlation_id=")
    assert "async_generator" not in result["results"][0]["error_message"]
    assert [event["fingerprint"] for event in events] == [
        ["crawl4ai", "unexpected_result_type", "async_generator"],
    ]
    assert any("unexpected result type [cid=" in r.getMessage() for r in caplog.records)


def test_nonstream_crawl_forces_stream_false_after_server_defaults(monkeypatch):
    seen_stream = []

    class RecordingCrawler:
        async def arun_many(self, urls, *, config, **kwargs):
            seen_stream.append(config.stream)
            return [CrawlResult(url=url, html="ok", success=True) for url in urls]

    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(crawler_pool, "get_crawler", AsyncMock(return_value=RecordingCrawler()))
    monkeypatch.setattr(crawler_pool, "release_crawler", AsyncMock())

    result = asyncio.run(
        api.handle_crawl_request(
            urls=["https://target.example/a", "https://target.example/b"],
            browser_config={},
            crawler_config={"stream": True},
            config=_minimal_config(base_config={"stream": True}),
        )
    )
    assert seen_stream == [False]
    assert result["success"] is True
    assert len(result["results"]) == 2
