"""Regression tests for async /crawl/job job_terminal hop, phase, and reason telemetry."""

import asyncio
import json
import logging
import zlib
from types import SimpleNamespace
from uuid import uuid4

import pytest
from archive_budget import ArchiveBudgetSpent, ArchiveRedirectLimit
from fastapi import HTTPException
from redis import asyncio as aioredis
from crawl4ai.models import CrawlResult
from crawl_job_queue import CrawlJobQueue
from crawl_job_worker import CrawlJobWorker
from utils import DestinationRefusedError, load_config
from test_crawl_job_queue_redis import redis_url  # noqa: F401


def _test_config(stream: str, *, max_attempts: int = 2) -> dict:
    cfg = load_config()
    cj = {
        **cfg["crawl_jobs"],
        "stream": stream,
        "group": f"workers-{uuid4().hex[:6]}",
        "max_attempts": max_attempts,
    }
    return {**cfg, "crawl_jobs": cj, "redis": {**cfg["redis"], "task_ttl_seconds": 120}}


def _job_terminal_logs(caplog):
    return [
        record.message
        for record in caplog.records
        if record.name == "crawl_job_queue" and "event=job_terminal" in record.message
    ]


def _field_map(message: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for token in message.split():
        if "=" in token:
            key, value = token.split("=", 1)
            fields[key] = value
    return fields


def test_async_crawl_job_worker_logs_actual_url_reason_hop_phase_keeping_public_error(
    redis_url, monkeypatch, caplog  # noqa: F811
):
    import api
    import crawler_pool
    import egress_proxy

    egress_proxy._dial_failures.clear()
    egress_proxy._dial_telemetry.clear()
    egress_proxy._record_dial_outcome(
        "cdn.redirected.test",
        443,
        ConnectionRefusedError(),
        hop="target",
        phase="connect",
        proxy_route="egress_proxy",
    )
    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr("crawl_job_queue.validate_url_destination", lambda _url: None)

    async def admit_failed_crawler(_cfg):
        async def arun(url, config=None, **_kwargs):
            return CrawlResult(
                url=url,
                redirected_url="https://cdn.redirected.test/b?pw=123",
                html="",
                success=False,
                error_message=f"Page.goto: net::ERR_TUNNEL_CONNECTION_FAILED at {url}",
                failure_telemetry={
                    "phase": "navigation",
                    "failed_request_url": "https://cdn.redirected.test/b?pw=123",
                    "redirect_hops": 1,
                },
            )

        return SimpleNamespace(arun=arun)

    monkeypatch.setattr(crawler_pool, "_get_admitted_crawler", admit_failed_crawler)

    stream = f"crawl-jobs-telemetry-{uuid4().hex}"

    async def run_job():
        redis = aioredis.from_url(redis_url, decode_responses=False)
        cfg = _test_config(stream, max_attempts=2)
        queue = CrawlJobQueue(redis, cfg)
        await queue.ensure_group()
        task_id = None
        try:
            task_id = await queue.enqueue(
                ["https://seed.example/a?token=secret"],
                {"headless": True},
                {},
                None,
                None,
            )
            entry = (await queue.read_new("worker-telemetry"))[0]
            payload = await queue.load_payload(entry.task_id)
            attempt = await queue.start_attempt(entry, payload, "worker-telemetry")

            worker = CrawlJobWorker(
                queue, cfg, "worker-telemetry", webhook_service=object()
            )
            status, _result, error = await worker._process_attempt(entry, payload, attempt=attempt)
            stored = await redis.hgetall(f"task:{task_id}")
            return status, error, {k.decode(): (v.decode(errors="replace") if isinstance(v, bytes) else v) for k, v in stored.items()}
        finally:
            if task_id:
                await redis.delete(f"task:{task_id}", f"crawl-job:v3:{task_id}")
            await redis.delete(f"{stream}:v3", f"{stream}:webhooks")
            await redis.aclose()

    caplog.set_level(logging.INFO, logger="crawl_job_queue")
    caplog.clear()
    status, error, stored = asyncio.run(run_job())

    assert status == "failed"
    assert error == "Every crawled URL failed"
    assert stored["error"] == "Every crawled URL failed"

    logs = _job_terminal_logs(caplog)
    assert len(logs) == 1
    fields = _field_map(logs[0])
    assert fields["status"] == "failed"
    assert fields["reason"] == "err_connection_refused"
    assert fields["hop"] == "target"
    assert fields["phase"] == "connect"
    assert fields["proxy_route"] == "egress_proxy"
    assert fields["redirect_hops"] == "1"
    for forbidden in ("https://", "seed.example", "cdn.redirected.test", "secret", "pw=123"):
        assert forbidden not in logs[0]


@pytest.mark.parametrize(
    ("exc_factory", "max_attempts", "expected_reason", "expected_hop", "expected_phase"),
    [
        (
            lambda: ArchiveBudgetSpent(120, "worker-node-1"),
            2,
            "archive_budget_spent",
            "archive_cache",
            "prefetch",
        ),
        (
            ArchiveRedirectLimit,
            2,
            "archive_redirect_limit",
            "archive_cache",
            "prefetch",
        ),
        (
            lambda: HTTPException(status_code=504, detail="Page timeout after 30s"),
            1,
            "retry_budget_exhausted",
            "target",
            "navigation",
        ),
        (
            lambda: DestinationRefusedError("URL blocked"),
            2,
            "destination_refused",
            "egress_policy",
            "validate_destination",
        ),
    ],
)
def test_async_crawl_job_worker_exception_logs_reason_hop_and_phase(
    redis_url, monkeypatch, caplog, exc_factory, max_attempts, expected_reason, expected_hop, expected_phase  # noqa: F811
):
    monkeypatch.setattr("crawl_job_queue.validate_url_destination", lambda _url: None)
    stream = f"crawl-jobs-exc-{uuid4().hex}"

    async def run_job():
        redis = aioredis.from_url(redis_url, decode_responses=True)
        cfg = _test_config(stream, max_attempts=max_attempts)
        queue = CrawlJobQueue(redis, cfg)
        await queue.ensure_group()
        task_id = None
        try:
            task_id = await queue.enqueue(["https://example.com"], {}, {}, None, None)
            entry = (await queue.read_new("worker-exc"))[0]
            payload = await queue.load_payload(entry.task_id)
            attempt = await queue.start_attempt(entry, payload, "worker-exc")

            async def raise_err(_payload):
                raise exc_factory()

            worker = CrawlJobWorker(queue, cfg, "worker-exc", crawl=raise_err, webhook_service=object())
            return await worker._process_attempt(entry, payload, attempt=attempt)
        finally:
            if task_id:
                await redis.delete(f"task:{task_id}", f"crawl-job:v3:{task_id}")
            await redis.delete(f"{stream}:v3", f"{stream}:webhooks")
            await redis.aclose()

    caplog.set_level(logging.INFO, logger="crawl_job_queue")
    caplog.clear()
    status, _result, error = asyncio.run(run_job())
    assert status == "failed"
    if expected_reason == "archive_redirect_limit":
        assert error == "archive redirect exceeded max_redirect_hops"

    logs = _job_terminal_logs(caplog)
    assert len(logs) == 1
    fields = _field_map(logs[0])
    assert fields["reason"] == expected_reason
    assert fields["hop"] == expected_hop
    assert fields["phase"] == expected_phase


@pytest.mark.parametrize("dimension, limit", [("serialized_bytes", 128), ("stored_bytes", 32)])
def test_job_queue_result_too_large_overrides_reason_and_emits_redis_telemetry(
    redis_url, monkeypatch, caplog, dimension, limit  # noqa: F811
):
    monkeypatch.setattr("crawl_job_queue.validate_url_destination", lambda _url: None)
    stream = f"crawl-jobs-big-{uuid4().hex}"
    urls = ["https://example.com/a", "https://example.com/b"]
    oversized = {"success": True, "results": [{"url": url, "markdown": "x" * 70_000} for url in urls]}
    serialized = json.dumps(oversized).encode("utf-8")

    async def run_job():
        redis = aioredis.from_url(redis_url, decode_responses=True)
        cfg = _test_config(stream)
        cfg["crawl_jobs"][f"max_{dimension.removesuffix('_bytes')}_result_bytes"] = limit
        queue = CrawlJobQueue(redis, cfg)
        await queue.ensure_group()
        task_id = None
        try:
            task_id = await queue.enqueue(urls, {}, {}, None, None)
            entry = (await queue.read_new("worker-big"))[0]
            payload = await queue.load_payload(entry.task_id)
            attempt = await queue.start_attempt(entry, payload, "worker-big")
            return await queue.complete(
                entry,
                payload,
                attempt,
                result=oversized,
                error="Crawl failed",
                reason="retry_budget_exhausted",
            )
        finally:
            if task_id:
                await redis.delete(f"task:{task_id}", f"crawl-job:v3:{task_id}")
            await redis.delete(f"{stream}:v3", f"{stream}:webhooks")
            await redis.aclose()

    caplog.set_level(logging.INFO, logger="crawl_job_queue")
    caplog.clear()
    status, _result, error = asyncio.run(run_job())
    assert status == "failed"
    assert "result_too_large:" in error

    logs = _job_terminal_logs(caplog)
    assert len(logs) == 1
    fields = _field_map(logs[0])
    assert fields["reason"] == "result_too_large"
    assert fields["hop"] == "redis"
    assert fields["phase"] == "result_store"
    rejected = [r.getMessage() for r in caplog.records if "event=job_result_rejected" in r.getMessage()]
    assert len(rejected) == 1
    assert _field_map(rejected[0])["task_id"] == fields["task_id"]
    fields = _field_map(rejected[0])
    assert fields["page_count"] == "2"
    assert fields["serialized_bytes"] == str(len(serialized))
    assert fields["compressed_bytes"] == str(len(zlib.compress(serialized, level=6)))
    assert fields["limit_dimension"] == dimension
    assert fields["limit_bytes"] == str(limit)


def test_job_queue_keeps_all_urls_failed_fallback_when_no_specific_cause(
    redis_url, monkeypatch, caplog  # noqa: F811
):
    monkeypatch.setattr("crawl_job_queue.validate_url_destination", lambda _url: None)
    stream = f"crawl-jobs-allfail-{uuid4().hex}"

    async def run_job():
        redis = aioredis.from_url(redis_url, decode_responses=True)
        cfg = _test_config(stream, max_attempts=2)
        queue = CrawlJobQueue(redis, cfg)
        await queue.ensure_group()
        task_id = None
        try:
            task_id = await queue.enqueue(["https://example.com"], {}, {}, None, None)
            entry = (await queue.read_new("worker-allfail"))[0]
            payload = await queue.load_payload(entry.task_id)
            attempt = await queue.start_attempt(entry, payload, "worker-allfail")
            return await queue.complete(
                entry,
                payload,
                attempt,
                result={"success": False, "results": [{"url": "https://example.com", "success": False, "error_message": "Crawl failed"}]},
                error="Every crawled URL failed",
            )
        finally:
            if task_id:
                await redis.delete(f"task:{task_id}", f"crawl-job:v3:{task_id}")
            await redis.delete(f"{stream}:v3", f"{stream}:webhooks")
            await redis.aclose()

    caplog.set_level(logging.INFO, logger="crawl_job_queue")
    caplog.clear()
    status, _result, error = asyncio.run(run_job())
    assert status == "failed"
    assert error == "Every crawled URL failed"

    logs = _job_terminal_logs(caplog)
    assert len(logs) == 1
    assert _field_map(logs[0])["reason"] == "all_urls_failed"
