"""The one ``md_terminal`` record per /md request, emitted where the final outcome is known."""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Callable

from request_metrics import map_terminal_outcome, observe_crawl4ai_request
from utils import (
    failure_reason,
    resolve_failure_telemetry,
    sanitize_failure_telemetry,
)

MARKDOWN_PATH = "/md"
CLIENT_CLOSED_REQUEST = 499
STATE_CORRELATION_ID = "md_correlation_id"
STATE_REASON = "md_reason"
STATE_CRASH_TELEMETRY = "md_crash_telemetry"
STATE_FAILURE_TELEMETRY = "md_failure_telemetry"


def note_failure(
    state,
    *,
    correlation_id: str | None,
    detail: object,
    status_code: int,
    crash_telemetry=None,
    failure_telemetry=None,
    error: BaseException | None = None,
) -> str:
    """Record the id and sanitized telemetry a /md 5xx response and its terminal event share."""
    cid = correlation_id or state.get(STATE_CORRELATION_ID) or uuid.uuid4().hex[:12]
    state[STATE_CORRELATION_ID] = cid
    resolved = resolve_failure_telemetry(
        detail=detail,
        status_code=status_code,
        failure_telemetry=failure_telemetry,
        crash_telemetry=crash_telemetry,
        error=error,
    )
    state[STATE_REASON] = resolved.get("reason") or failure_reason(detail, status_code)
    if crash_telemetry is not None:
        state[STATE_CRASH_TELEMETRY] = crash_telemetry
    clean_ft = sanitize_failure_telemetry(resolved)
    if clean_ft is not None:
        state[STATE_FAILURE_TELEMETRY] = clean_ft
    return cid


class MarkdownTerminalMiddleware:
    """Outermost ASGI layer for /md: sees the status that was sent and any earlier disconnect.

    A disconnect observed before the response finished is ``client_cancelled``
    (499) whatever the route had decided; a cancellation that reaches this layer
    without one is the server shutting down.
    """

    def __init__(self, app, emit: Callable[..., None], correlation: Callable[[dict], tuple]):
        self.app = app
        self.emit = emit
        self.correlation = correlation

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != MARKDOWN_PATH:
            await self.app(scope, receive, send)
            return
        started = time.monotonic()
        sent_status: int | None = None
        completed = disconnected = False

        async def watched_receive():
            nonlocal disconnected
            message = await receive()
            if message["type"] == "http.disconnect" and not completed:
                disconnected = True
            return message

        async def watched_send(message):
            nonlocal sent_status, completed
            if message["type"] == "http.response.start":
                sent_status = message["status"]
            elif message["type"] == "http.response.body" and not message.get("more_body", False):
                completed = True
            await send(message)

        state = scope.setdefault("state", {})
        trace_id, client_request_id = self.correlation(scope)

        def emit(
            status_code: int,
            outcome: str,
            correlation_id=None,
            reason=None,
            crash_telemetry=None,
            failure_telemetry=None,
        ):
            elapsed_seconds = max(0.0, time.monotonic() - started)
            if failure_telemetry is not None:
                self.emit(
                    started, status_code, outcome, trace_id, client_request_id,
                    correlation_id, reason, crash_telemetry, failure_telemetry,
                )
            elif crash_telemetry is not None:
                self.emit(
                    started, status_code, outcome, trace_id, client_request_id,
                    correlation_id, reason, crash_telemetry,
                )
            else:
                self.emit(started, status_code, outcome, trace_id, client_request_id, correlation_id, reason)
            mapped_outcome, mapped_error = map_terminal_outcome(
                status_code, outcome, reason or state.get("source_error_class")
            )
            observe_crawl4ai_request(
                MARKDOWN_PATH,
                mapped_outcome,
                mapped_error,
                elapsed_seconds,
                target_url=state.get("source_target_url"),
                http_status=status_code,
                trace_id=trace_id,
            )

        try:
            await self.app(scope, watched_receive, watched_send)
        except asyncio.CancelledError:
            if disconnected:
                emit(CLIENT_CLOSED_REQUEST, "client_cancelled")
            else:
                emit(503, "server_shutdown")
            raise
        except Exception as error:
            cid = note_failure(
                state,
                correlation_id=getattr(error, "correlation_id", None),
                detail=None,
                status_code=500,
                failure_telemetry=getattr(error, "failure_telemetry", None),
                error=error,
            )
            error.correlation_id = cid
            emit(
                500,
                "crawl_failure",
                cid,
                state[STATE_REASON],
                state.get(STATE_CRASH_TELEMETRY),
                state.get(STATE_FAILURE_TELEMETRY),
            )
            raise
        if disconnected:
            emit(CLIENT_CLOSED_REQUEST, "client_cancelled")
        elif not completed or sent_status is None:
            emit(500, "no_response")
        elif sent_status >= 500:
            emit(
                sent_status,
                "crawl_failure",
                state.get(STATE_CORRELATION_ID),
                state.get(STATE_REASON),
                state.get(STATE_CRASH_TELEMETRY),
                state.get(STATE_FAILURE_TELEMETRY),
            )
        elif sent_status >= 400:
            emit(sent_status, "client_error")
        else:
            emit(sent_status, "success")
