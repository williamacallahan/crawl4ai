"""Sentry enrollment for the Docker server processes."""

from contextlib import contextmanager
import os
import re
from collections.abc import Mapping
from typing import Any

import sentry_sdk
from sentry_sdk.integrations.fastapi import FastApiIntegration
from sentry_sdk.integrations.starlette import StarletteIntegration

_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9_.:-]+")
_MAX_RENDERER_PIDS = 16


def _safe_token(value: object, *, max_length: int = 64) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = _SAFE_TOKEN_RE.sub("", value.strip())
    return cleaned[:max_length] if cleaned else None


def _safe_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def sanitize_renderer_crash_telemetry(
    crash_telemetry: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Normalize renderer-crash telemetry into bounded, injection-safe primitives."""
    if not isinstance(crash_telemetry, Mapping) or not crash_telemetry.get("renderer_crashed"):
        return None
    clean: dict[str, Any] = {"renderer_crashed": True}
    crash_count = _safe_int(crash_telemetry.get("crash_count"))
    if crash_count is not None and crash_count >= 0:
        clean["crash_count"] = crash_count
    for key in ("crash_reason", "crash_status", "target_id", "watchdog_kill_reason"):
        token = _safe_token(crash_telemetry.get(key))
        if token is not None:
            clean[key] = token
    for key in ("error_code", "browser_pid", "watchdog_renderer_pid"):
        number = _safe_int(crash_telemetry.get(key))
        if number is not None:
            clean[key] = number
    last_rss = _safe_int(crash_telemetry.get("last_renderer_rss_bytes"))
    if last_rss is not None and last_rss >= 0:
        clean["last_renderer_rss_bytes"] = last_rss
    raw_pids = crash_telemetry.get("renderer_pids")
    if isinstance(raw_pids, (list, tuple)):
        pids = [
            pid for pid in (_safe_int(item) for item in raw_pids)
            if pid is not None and pid > 0
        ][:_MAX_RENDERER_PIDS]
        if pids:
            clean["renderer_pids"] = pids
    connected = crash_telemetry.get("browser_connected")
    if isinstance(connected, bool):
        clean["browser_connected"] = connected
    return clean


def _populate_crash_scope(
    scope: Any,
    clean: dict[str, Any],
    *,
    correlation_id: str | None = None,
    target_url: str | None = None,
) -> None:
    scope.set_tag("renderer_crashed", "true")
    if "crash_reason" in clean:
        scope.set_tag("crash_reason", clean["crash_reason"])
    if "crash_status" in clean:
        scope.set_tag("crash_status", clean["crash_status"])
    if "error_code" in clean:
        scope.set_tag("crash_error_code", str(clean["error_code"]))
    if "browser_connected" in clean:
        scope.set_tag("browser_connected", "true" if clean["browser_connected"] else "false")
    if "watchdog_kill_reason" in clean:
        scope.set_tag("watchdog_kill_reason", clean["watchdog_kill_reason"])

    context_payload: dict[str, Any] = {}
    if correlation_id:
        context_payload["correlation_id"] = correlation_id
    if target_url:
        context_payload["target_url"] = target_url
    for key in (
        "crash_reason",
        "crash_status",
        "error_code",
        "target_id",
        "browser_pid",
        "renderer_pids",
        "browser_connected",
        "crash_count",
    ):
        if key in clean:
            context_payload[key] = clean[key]
    scope.set_context("renderer_crash", context_payload)

    # Stay within sentry_sdk's MAX_DATABAG_BREADTH=10 (counting sys.argv) so no
    # crash attribution key is silently dropped during event serialization.
    extras: dict[str, Any] = {}
    if correlation_id:
        extras["correlation_id"] = correlation_id
    if target_url:
        extras["target_url"] = target_url
    for key in (
        "browser_pid",
        "renderer_pids",
        "target_id",
        "crash_status",
        "error_code",
        "crash_count",
        "browser_connected",
    ):
        if key in clean:
            extras[key] = clean[key]
    for key, value in extras.items():
        scope.set_extra(key, value)


@contextmanager
def renderer_crash_sentry_scope(
    crash_telemetry: Mapping[str, Any] | None,
    *,
    correlation_id: str | None = None,
    target_url: str | None = None,
    fingerprint: tuple[str, ...] | None = None,
):
    """Attach bounded renderer-crash tags, extras, and fingerprint to an isolated Sentry scope."""
    clean = sanitize_renderer_crash_telemetry(crash_telemetry)
    clean_fingerprint = (
        [token for token in (_safe_token(part) for part in fingerprint) if token is not None]
        if fingerprint
        else []
    )
    if clean is None and not clean_fingerprint:
        yield
        return
    scope_cm = None
    try:
        scope_cm = sentry_sdk.new_scope()
        scope = scope_cm.__enter__()
        if clean_fingerprint:
            scope.fingerprint = clean_fingerprint
        if clean is not None:
            _populate_crash_scope(
                scope, clean, correlation_id=correlation_id, target_url=target_url,
            )
    except Exception:
        if scope_cm is not None:
            try:
                scope_cm.__exit__(None, None, None)
            except Exception:
                pass
            scope_cm = None
    try:
        yield
    finally:
        if scope_cm is not None:
            try:
                scope_cm.__exit__(None, None, None)
            except Exception:
                pass


def init_error_reporting() -> None:
    """Enroll this process in Sentry when the deployment provides a DSN.

    Both server processes (gunicorn and the crawl job worker) reach this through
    setup_logging. Only the production Dokploy app carries a DSN, so local and
    test runs report nothing.

    Events come only from ERROR logs. A 5xx response is not captured on its own:
    the server's 500 handler and exc_info logs already report real defects, while
    502/503/504 are target-site failures and designed backpressure. Frame locals
    and request bodies stay out because they carry caller webhook headers and the
    LLM key under names the key-based scrubber does not match.
    """
    dsn = os.environ.get("SENTRY_DSN", "").strip()
    if not dsn:
        return
    sentry_sdk.init(
        dsn=dsn,
        environment="production",
        release=f"crawl4ai@{os.environ['C4AI_GIT_SHA']}",
        include_local_variables=False,
        max_request_body_size="never",
        integrations=[
            StarletteIntegration(failed_request_status_codes=set()),
            FastApiIntegration(failed_request_status_codes=set()),
        ],
    )
