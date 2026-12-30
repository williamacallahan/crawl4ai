"""Unit and HTTP integration tests for crawl4ai request metrics and sanitized source failure logs."""

from __future__ import annotations

import logging

from auth import create_access_token
import request_metrics


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {create_access_token({'sub': 'metrics@example.com'})}"}


def _sample_value(name: str, labels: dict[str, str]) -> float:
    from prometheus_client import REGISTRY

    value = REGISTRY.get_sample_value(name, labels)
    return 0.0 if value is None else float(value)


def test_sanitized_target_host_strips_secrets_ports_paths_and_rejects_raw():
    assert request_metrics.sanitized_target_host("https://User:Pass@Sub.Example.COM:8443/p?token=xyz#h") == "sub.example.com"
    assert request_metrics.sanitized_target_host("http://example.org.") == "example.org"
    assert request_metrics.sanitized_target_host("raw:<html>hi</html>") is None
    assert request_metrics.sanitized_target_host("ftp://files.example.org/a") is None
    assert request_metrics.sanitized_target_host("") is None
    assert request_metrics.sanitized_target_host(None) is None


def test_observe_crawl4ai_request_records_histogram_counter_and_failure_log(caplog):
    before_count = _sample_value(
        "crawl4ai_requests_outcome_total",
        {"endpoint": "/crawl", "outcome": "blocked", "error_class": "anti_bot"},
    )
    before_bucket_count = _sample_value(
        "crawl4ai_request_duration_seconds_count",
        {"endpoint": "/crawl", "outcome": "blocked", "error_class": "anti_bot"},
    )

    with caplog.at_level(logging.WARNING, logger="crawl4ai.source_failure"):
        request_metrics.observe_crawl4ai_request(
            "/crawl",
            "blocked",
            "anti_bot",
            1.25,
            target_url="https://Private.Target.com:8443/report?api_key=DO_NOT_LOG",
            http_status=403,
            trace_id="0123456789abcdef0123456789abcdef",
        )

    after_count = _sample_value(
        "crawl4ai_requests_outcome_total",
        {"endpoint": "/crawl", "outcome": "blocked", "error_class": "anti_bot"},
    )
    after_bucket_count = _sample_value(
        "crawl4ai_request_duration_seconds_count",
        {"endpoint": "/crawl", "outcome": "blocked", "error_class": "anti_bot"},
    )
    assert after_count == before_count + 1.0
    assert after_bucket_count == before_bucket_count + 1.0

    logs = [r.message for r in caplog.records if r.name == "crawl4ai.source_failure"]
    assert len(logs) == 1
    msg = logs[0]
    assert msg.startswith("event=web_source_failure provider=crawl4ai operation=crawl placement=home_swarm ")
    assert "target_host=private.target.com" in msg
    assert "error_class=anti_bot" in msg
    assert "http_status=403" in msg
    assert "DO_NOT_LOG" not in msg
    assert "/report" not in msg
    assert "https://" not in msg


def test_cancelled_or_invalid_host_emits_no_source_failure_log(caplog):
    with caplog.at_level(logging.WARNING, logger="crawl4ai.source_failure"):
        request_metrics.observe_crawl4ai_request(
            "/md",
            "cancelled",
            "client_cancelled",
            0.4,
            target_url="https://cancelled.example/",
            http_status=499,
        )
        request_metrics.observe_crawl4ai_request(
            "/md",
            "error",
            "bad_input",
            0.1,
            target_url="raw:inline-html",
            http_status=400,
        )
    logs = [r.message for r in caplog.records if r.name == "crawl4ai.source_failure"]
    assert logs == []


def test_md_and_crawl_routes_expose_closed_prometheus_metrics_without_polluting_md_terminal(
    stock_client, server_module, monkeypatch, caplog
):
    from api import MarkdownFailure
    from crawl4ai.models import CrawlResult
    from fastapi import HTTPException

    result = CrawlResult(
        url="https://blocked.example/secret?token=abc",
        redirected_url="https://blocked.example/secret?token=abc",
        redirected_status_code=403,
        status_code=403,
        html="",
        success=False,
        error_message="Forbidden",
        failure_telemetry={"reason": "anti_bot"},
    )

    async def _fail_md(*_args, **_kwargs):
        raise MarkdownFailure(HTTPException(status_code=502, detail="blocked"), result)

    monkeypatch.setattr(server_module, "handle_markdown_request", _fail_md)

    before_md = _sample_value(
        "crawl4ai_requests_outcome_total",
        {"endpoint": "/md", "outcome": "blocked", "error_class": "anti_bot"},
    )
    with caplog.at_level(logging.INFO):
        res = stock_client.post(
            "/md",
            json={"url": "https://blocked.example/secret?token=abc", "f": "fit"},
            headers=_auth_headers(),
        )
    assert res.status_code == 502

    after_md = _sample_value(
        "crawl4ai_requests_outcome_total",
        {"endpoint": "/md", "outcome": "blocked", "error_class": "anti_bot"},
    )
    assert after_md == before_md + 1.0

    # md_terminal remains strictly free of target_host while crawl4ai.source_failure emits it
    md_terminal_logs = [
        r.message
        for r in caplog.records
        if r.name == server_module.logger.name and "event=md_terminal" in r.message
    ]
    assert len(md_terminal_logs) == 1
    assert "blocked.example" not in md_terminal_logs[0]

    failure_logs = [r.message for r in caplog.records if r.name == "crawl4ai.source_failure"]
    assert any("target_host=blocked.example" in m and "operation=md" in m for m in failure_logs)

    metrics_res = stock_client.get("/metrics", headers=_auth_headers())
    assert metrics_res.status_code == 200
    assert 'crawl4ai_request_duration_seconds_bucket' in metrics_res.text
    assert 'le="120.0"' in metrics_res.text


def test_emit_job_terminal_source_failure_sanitizes_urls_and_skips_completed(caplog):
    from datetime import datetime, timezone

    now_iso = datetime.now(timezone.utc).isoformat()
    with caplog.at_level(logging.WARNING, logger="crawl4ai.source_failure"):
        request_metrics.emit_job_terminal_source_failure(
            {"urls": ["https://Job.Target.example/secret?token=xyz"], "created_at": now_iso, "trace_id": "abcdef1234567890"},
            "completed",
            None,
            None,
            None,
        )
        request_metrics.emit_job_terminal_source_failure(
            {"urls": ["https://Job.Target.example/secret?token=xyz"], "created_at": now_iso, "trace_id": "abcdef1234567890"},
            "failed",
            "timeout",
            "time_limit",
            {"reason": "time_limit"},
        )
    logs = [r.message for r in caplog.records if r.name == "crawl4ai.source_failure"]
    assert len(logs) == 1
    assert "operation=crawl_job" in logs[0]
    assert "error_class=time_limit" in logs[0]
    assert "target_host=job.target.example" in logs[0]
    assert "http_status=504" in logs[0]
    assert "token=xyz" not in logs[0]


def test_crawl_job_enqueue_preserves_direct_call_and_records_http_target_host(
    stock_client, monkeypatch
):
    import asyncio
    import job
    from fastapi import BackgroundTasks

    monkeypatch.setattr(job, "_config", {})

    async def _fake_handle_crawl_job(*_args, **_kwargs):
        return {"task_id": "crawl_test_123"}

    monkeypatch.setattr(job, "handle_crawl_job", _fake_handle_crawl_job)

    payload = job.CrawlJobPayload.model_validate(
        {"urls": ["https://Direct.Call.example/path?secret=1"]}
    )
    direct = asyncio.run(job.crawl_job_enqueue(payload, BackgroundTasks(), None))
    assert direct == {"task_id": "crawl_test_123"}

    before_count = _sample_value(
        "crawl4ai_requests_outcome_total",
        {"endpoint": "/crawl/job", "outcome": "success", "error_class": "none"},
    )
    res = stock_client.post(
        "/crawl/job",
        json={"urls": ["https://Route.Call.example/private?token=secret"]},
        headers=_auth_headers(),
    )
    assert res.status_code == 202
    assert res.json() == {"task_id": "crawl_test_123"}
    after_count = _sample_value(
        "crawl4ai_requests_outcome_total",
        {"endpoint": "/crawl/job", "outcome": "success", "error_class": "none"},
    )
    assert after_count == before_count + 1.0
