"""Closed-cardinality Prometheus request metrics and sanitized source failure logs."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from datetime import datetime, timezone
import logging
import re
import time
from typing import Any
from urllib.parse import urlsplit

from prometheus_client import Counter, Histogram
from utils import TaskStatus, failure_reason, trace_id_from_traceparent

CRAWL4AI_DURATION_BUCKETS = (
    0.1,
    0.25,
    0.5,
    1.0,
    2.0,
    3.0,
    5.0,
    10.0,
    20.0,
    30.0,
    60.0,
    90.0,
    120.0,
)

CLOSED_ENDPOINTS = frozenset(
    {"/md", "/crawl", "/crawl/stream", "/crawl/job", "/screenshot", "/html", "/pdf"}
)
CLOSED_OUTCOMES = frozenset({"success", "error", "timeout", "blocked", "empty", "cancelled"})
_ENDPOINT_OPERATIONS = {
    "/md": "md",
    "/crawl": "crawl",
    "/crawl/stream": "crawl_stream",
    "/crawl/job": "crawl_job",
    "/screenshot": "screenshot",
    "/html": "html",
    "/pdf": "pdf",
}
_BLOCKED_STATUSES = frozenset({401, 403, 429, 451})
_SAFE_HOST_RE = re.compile(r"^[a-z0-9](?:[a-z0-9.:-]{0,251}[a-z0-9])?$")
_SAFE_TOKEN_RE = re.compile(r"[^a-z0-9_.:/-]+")
_SAFE_TRACE_ID_RE = re.compile(r"^[0-9a-fA-F-]{8,64}$")

failure_logger = logging.getLogger("crawl4ai.source_failure")

crawl4ai_request_duration_seconds = Histogram(
    "crawl4ai_request_duration_seconds",
    "Request duration in seconds for crawl4ai HTTP endpoints.",
    ("endpoint", "outcome", "error_class"),
    buckets=CRAWL4AI_DURATION_BUCKETS,
)

crawl4ai_requests_outcome_total = Counter(
    "crawl4ai_requests_outcome_total",
    "Completed crawl4ai requests partitioned by endpoint, outcome, and error class.",
    ("endpoint", "outcome", "error_class"),
)


def _normalize_token(raw: str | None, fallback: str) -> str:
    if not isinstance(raw, str):
        return fallback
    cleaned = _SAFE_TOKEN_RE.sub("_", raw.strip().lower()).strip("_")
    return cleaned[:64] if cleaned else fallback


def sanitized_target_host(raw_url: str | None) -> str | None:
    """Return lowercase hostname from an HTTP(S) URL, stripping schemes, credentials, ports, paths, and queries."""
    if not isinstance(raw_url, str):
        return None
    stripped = raw_url.strip()
    if not stripped:
        return None
    try:
        parsed = urlsplit(stripped)
    except ValueError:
        return None
    if parsed.scheme.lower() not in ("http", "https"):
        return None
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host or not _SAFE_HOST_RE.fullmatch(host):
        return None
    return host


def map_terminal_outcome(
    status_code: int,
    terminal_outcome: str | None = None,
    reason: str | None = None,
) -> tuple[str, str]:
    """Map an HTTP status and optional terminal reason onto closed source outcomes."""
    if terminal_outcome in ("cancelled", "client_cancelled") or status_code == 499:
        return "cancelled", "client_cancelled"
    if terminal_outcome == "success" or (terminal_outcome is None and 200 <= status_code < 400):
        return "success", "none"
    if status_code == 504 or reason == "time_limit":
        return "timeout", _normalize_token(reason, "time_limit")
    if status_code in _BLOCKED_STATUSES or reason in ("anti_bot", "rate_limited", "archive_budget_spent"):
        return "blocked", _normalize_token(reason, f"http_{status_code}")
    if reason == "empty_page":
        return "empty", "empty_page"
    if terminal_outcome in ("server_shutdown", "no_response"):
        return "error", terminal_outcome
    fallback = f"http_{status_code}" if status_code >= 400 else "crawl_failed"
    return "error", _normalize_token(reason, fallback)


def emit_crawl4ai_source_failure(
    *,
    operation: str,
    error_class: str,
    target_url: str | None,
    duration_ms: float,
    http_status: int | None = None,
    trace_id: str | None = None,
) -> None:
    """Emit one hostname-only source failure log line for Loki aggregation (no path/query/userinfo)."""
    host = sanitized_target_host(target_url)
    if host is None:
        return
    op = _normalize_token(operation, "crawl")
    err = _normalize_token(error_class, "crawl_failed")
    status_val = int(http_status) if http_status is not None else 0
    fields = [
        "event=web_source_failure",
        "provider=crawl4ai",
        f"operation={op}",
        "placement=home_swarm",
        f"error_class={err}",
        f"target_host={host}",
        f"http_status={status_val}",
        f"duration_ms={max(0.0, float(duration_ms)):.3f}",
    ]
    if isinstance(trace_id, str) and _SAFE_TRACE_ID_RE.fullmatch(trace_id.strip()):
        fields.append(f"trace_id={trace_id.strip()}")
    failure_logger.warning(" ".join(fields))


def observe_crawl4ai_request(
    endpoint: str,
    outcome: str,
    error_class: str,
    elapsed_seconds: float,
    *,
    target_url: str | None = None,
    http_status: int | None = None,
    trace_id: str | None = None,
) -> None:
    """Record histogram duration, outcome counter, and optional hostname-only failure event."""
    if endpoint not in CLOSED_ENDPOINTS:
        return
    safe_outcome = outcome if outcome in CLOSED_OUTCOMES else "error"
    safe_err = "none" if safe_outcome == "success" else _normalize_token(error_class, "crawl_failed")
    bounded_elapsed = max(0.0, float(elapsed_seconds))
    crawl4ai_request_duration_seconds.labels(
        endpoint=endpoint,
        outcome=safe_outcome,
        error_class=safe_err,
    ).observe(bounded_elapsed)
    crawl4ai_requests_outcome_total.labels(
        endpoint=endpoint,
        outcome=safe_outcome,
        error_class=safe_err,
    ).inc()
    if safe_outcome not in ("success", "cancelled"):
        emit_crawl4ai_source_failure(
            operation=_ENDPOINT_OPERATIONS[endpoint],
            error_class=safe_err,
            target_url=target_url,
            duration_ms=bounded_elapsed * 1_000.0,
            http_status=http_status,
            trace_id=trace_id,
        )


def emit_job_terminal_source_failure(
    payload: Mapping[str, Any],
    status: str,
    error: str | None,
    reason: str | None,
    terminal_ft: Mapping[str, Any] | None,
) -> None:
    """Emit sanitized crawl_job failure telemetry after terminal completion without inflating crawl_job_queue LOC."""
    if status != TaskStatus.FAILED.value:
        return
    urls = payload.get("urls") or []
    created_raw = payload.get("created_at")
    duration_ms = 0.0
    if isinstance(created_raw, str):
        queued_at = datetime.fromisoformat(created_raw).replace(tzinfo=timezone.utc)
        duration_ms = max(0.0, (datetime.now(timezone.utc) - queued_at).total_seconds() * 1_000.0)
    effective_reason = (
        (terminal_ft.get("reason") if isinstance(terminal_ft, Mapping) else None)
        or reason
        or failure_reason(error, 500)
    )
    emit_crawl4ai_source_failure(
        operation="crawl_job",
        error_class=effective_reason,
        target_url=urls[0] if urls else None,
        duration_ms=duration_ms,
        http_status=504 if effective_reason == "time_limit" else 502,
        trace_id=payload.get("trace_id"),
    )


def _header_trace_id(scope: dict) -> str | None:
    for raw_name, raw_value in scope.get("headers", ()):
        if raw_name.lower() == b"traceparent":
            try:
                return trace_id_from_traceparent(raw_value.decode("latin-1"))
            except UnicodeDecodeError:
                return None
    return None


class RequestMetricsMiddleware:
    """Pure ASGI middleware observing closed-cardinality metrics for synchronous crawl4ai endpoints."""

    def __init__(self, app, *, paths: frozenset[str]):
        self.app = app
        self.paths = paths

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] not in self.paths:
            await self.app(scope, receive, send)
            return

        endpoint = scope["path"]
        started = time.monotonic()
        sent_status: int | None = None
        completed = False
        disconnected = False

        async def watched_receive():
            nonlocal disconnected
            message = await receive()
            if message["type"] == "http.disconnect" and not completed:
                disconnected = True
            return message

        async def watched_send(message):
            nonlocal sent_status, completed
            if message["type"] == "http.response.start":
                sent_status = int(message["status"])
            elif message["type"] == "http.response.body" and not message.get("more_body", False):
                completed = True
            await send(message)

        scope.setdefault("state", {})
        try:
            await self.app(scope, watched_receive, watched_send)
        except asyncio.CancelledError:
            state = scope.get("state") or {}
            status_code = 499 if disconnected else 503
            term = "client_cancelled" if disconnected else "server_shutdown"
            outcome, err = map_terminal_outcome(status_code, term, state.get("source_error_class"))
            observe_crawl4ai_request(
                endpoint,
                outcome,
                err,
                time.monotonic() - started,
                target_url=state.get("source_target_url"),
                http_status=status_code,
                trace_id=_header_trace_id(scope),
            )
            raise
        except Exception:
            state = scope.get("state") or {}
            outcome, err = map_terminal_outcome(500, "error", state.get("source_error_class"))
            observe_crawl4ai_request(
                endpoint,
                outcome,
                err,
                time.monotonic() - started,
                target_url=state.get("source_target_url"),
                http_status=500,
                trace_id=_header_trace_id(scope),
            )
            raise

        state = scope.get("state") or {}
        if disconnected:
            status_code = 499
            outcome, err = ("cancelled", "client_cancelled")
        elif not completed or sent_status is None:
            status_code = 500
            outcome, err = map_terminal_outcome(500, "no_response", state.get("source_error_class"))
        else:
            status_code = sent_status
            outcome, err = map_terminal_outcome(
                status_code,
                state.get("source_outcome"),
                state.get("source_error_class"),
            )
        observe_crawl4ai_request(
            endpoint,
            outcome,
            err,
            time.monotonic() - started,
            target_url=state.get("source_target_url"),
            http_status=status_code,
            trace_id=_header_trace_id(scope),
        )
