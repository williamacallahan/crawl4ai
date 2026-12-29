import asyncio
import base64
import json
import logging
import sys
import time
from base64 import b64encode
from contextlib import aclosing, asynccontextmanager, nullcontext, suppress
from datetime import datetime
from functools import partial
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple, cast
from urllib.parse import unquote, urljoin, urlparse
from uuid import uuid4

import aiohttp
import psutil
from crawl_job_queue import (
    CrawlJobPayloadRejected,
    CrawlJobPrincipalQuotaExceeded,
    CrawlJobQueue,
    CrawlJobQueueFull,
)
from egress_broker import (
    ALLOW_INSECURE_TLS,
    DESTINATION_REFUSED,
    EgressBlocked,
    TargetResolutionUnavailable,
    get_egress_proxy,
    resolve_and_pin_async,
)
from fastapi import HTTPException, Request, status
from fastapi.background import BackgroundTasks
from fastapi.responses import JSONResponse
from hook_registry import HookValidationError, build_declarative_hooks
from llm_broker import LLMProviderNotAllowed
from prometheus_client import Counter
from redis import asyncio as aioredis
from redis.exceptions import RedisError
from redis_config import run_lua_script
from utils import (
    CorrelatedError,
    CrawlResourceSettings,
    FilterType,
    ResultEncoding,
    TaskStatus,
    decode_redis_hash,
    decode_task_result,
    ResultTooLarge,
    encode_task_result,
    get_base_url,
    get_browser_extra_args,
    get_redis_task_ttl,
    is_task_id,
    DestinationRefusedError,
    public_error_detail,
    correlated_error,
    public_crawl_error,
    resolve_failure_telemetry,
    validate_llm_provider,
    validate_url_destination,
    validate_webhook_url,
)
from webhook import WebhookDeliveryService
from archive_transport import acquire_crawler, collect_results, grouped_results, prefetch_archive
from governor import wall_clock_seconds

from crawl4ai import (
    AsyncWebCrawler,
    BrowserConfig,
    CacheMode,
    CrawlerRunConfig,
    LLMConfig,
    LLMExtractionStrategy,
    MemoryAdaptiveDispatcher,
    RateLimiter,
)
from crawl4ai.async_configs import Provenance, UntrustedConfigError
from crawl4ai.content_filter_strategy import (
    BM25ContentFilter,
    PruningContentFilter,
)
from crawl4ai.content_scraping_strategy import LXMLWebScrapingStrategy
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator
from crawl4ai.models import CrawlResult, CrawlResultContainer, MarkdownGenerationResult
from crawl4ai.picture_stream import active_preview
from crawl4ai.processors.pdf.processor import (
    DEFAULT_MAX_PDF_BYTES,
    DEFAULT_MAX_PDF_PAGES,
    filter_pdf_markdown,
    has_pdf_inspector,
    run_pdf_inspector_isolated,
)
from crawl4ai.table_extraction import NoTableExtraction
from archive_budget import (
    ArchiveBudgetSpent,
    PinnedResolver as _PinnedResolver,
    fetch as archive_fetch,
    is_archive_url,
)
from crawl4ai.prompts import PROMPT_FILTER_CONTENT
from crawl4ai.utils import (
    aperform_completion_with_backoff,
    escape_json_string,
    extract_xml_data,
    sanitize_html,
)

logger = logging.getLogger(__name__)

# Server app instances share this module and its process-wide collector.
if "PREVIEWS" not in globals():
    PREVIEWS = Counter("crawl4ai_previews_total", "Early picture outcome", ["reason"])

LLM_PERMIT_KEY = "crawl4ai:llm:permit:v1"
# redis-py resends a command whose reply was lost, so acquisition must be
# idempotent per token: a replayed SET NX would find our own permit and report
# the cluster busy while that orphaned permit blocks every replica until TTL.
_ACQUIRE_LLM_PERMIT = """
local holder = redis.call('GET', KEYS[1])
if holder == ARGV[1] then
  return 1
end
if holder then
  return 0
end
redis.call('SET', KEYS[1], ARGV[1], 'EX', ARGV[2])
return 1
"""
_RELEASE_LLM_PERMIT = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  return redis.call('DEL', KEYS[1])
end
return 0
"""
_RENEW_LLM_PERMIT = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
  return redis.call('EXPIRE', KEYS[1], ARGV[2])
end
return 0
"""


class LlmCapacityBusy(HTTPException):
    """Expected shared-permit backpressure, not a server failure."""


@asynccontextmanager
async def llm_permit(redis, config):
    token = uuid4().hex
    ttl = config["llm"].get("permit_ttl_seconds", 300)
    # Start before the command: network latency must not extend our local
    # view of a lease Redis may already be counting down.
    confirmed_expiry = time.monotonic() + ttl
    try:
        acquired = await run_lua_script(redis, _ACQUIRE_LLM_PERMIT, 1, LLM_PERMIT_KEY, token, ttl)
    except BaseException:
        # The script may have run before its reply was lost; release our token
        # so a failed or cancelled acquisition never strands the global permit.
        await _release_llm_permit(redis, token)
        raise
    if not acquired:
        raise LlmCapacityBusy(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Crawl4AI LLM capacity is busy",
            headers={"Retry-After": "30"},
        )
    owner = asyncio.current_task()
    lease_lost = asyncio.Event()

    async def renew_permit():
        nonlocal confirmed_expiry
        safety_margin = min(1.0, ttl / 10)
        delay = ttl / 3
        try:
            while True:
                retry_deadline = confirmed_expiry - safety_margin
                await asyncio.sleep(min(delay, max(0, retry_deadline - time.monotonic())))
                if time.monotonic() >= retry_deadline:
                    # Leave room for the last in-flight renewal, but do not
                    # cancel protected work while the confirmed lease lives.
                    await asyncio.sleep(max(0, confirmed_expiry - time.monotonic()))
                    break
                renewal_started = time.monotonic()
                try:
                    renewed = await asyncio.wait_for(
                        run_lua_script(redis, _RENEW_LLM_PERMIT, 1, LLM_PERMIT_KEY, token, ttl),
                        timeout=confirmed_expiry - renewal_started,
                    )
                except (RedisError, asyncio.TimeoutError):
                    # An unacknowledged renewal does not invalidate the last
                    # confirmed lease. Keep trying within that lease only.
                    logger.warning("LLM permit renewal failed; retrying within lease", exc_info=True)
                    delay = min(1.0, ttl / 10)
                    continue
                if not renewed or time.monotonic() >= confirmed_expiry:
                    break
                confirmed_expiry = renewal_started + ttl
                delay = ttl / 3
        except Exception:
            logger.exception("LLM permit renewal failed unexpectedly")
        lease_lost.set()
        if owner is not None:
            owner.cancel()

    heartbeat = asyncio.create_task(renew_permit())
    try:
        if time.monotonic() >= confirmed_expiry:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Crawl4AI LLM capacity lease was lost",
            )
        yield
    except asyncio.CancelledError:
        if lease_lost.is_set():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Crawl4AI LLM capacity lease was lost",
            )
        raise
    finally:
        heartbeat.cancel()
        with suppress(asyncio.CancelledError):
            await heartbeat
        await _release_llm_permit(redis, token)


async def _release_llm_permit(redis, token):
    try:
        await run_lua_script(redis, _RELEASE_LLM_PERMIT, 1, LLM_PERMIT_KEY, token)
    except Exception:
        # Cleanup must never mask the result of the protected work; the
        # permit self-releases via TTL when the Lua compare-and-del fails.
        logger.exception("Failed to release LLM permit during cleanup")


async def _enqueue_job(background_tasks, factory, principal=None, on_cancel=None):
    """Submit a background job to the bounded work queue (per-principal quota).

    Falls back to FastAPI BackgroundTasks when the queue isn't running (tests /
    no lifespan). Maps queue/quota limits to HTTP 503 / 429.
    """
    from work_queue import QueueFull, QuotaExceeded, get_job_queue

    queue = get_job_queue()
    if queue is None or not queue.started:
        background_tasks.add_task(factory)
        return
    try:
        await queue.submit(factory, principal, on_cancel)
    except QuotaExceeded:
        raise HTTPException(status_code=429, detail="Too many concurrent jobs for this caller")
    except QueueFull:
        raise HTTPException(
            status_code=503,
            detail="Server busy, retry later",
            headers={"Retry-After": "5"},
        )


def _attach_declarative_hooks(crawler, hooks: dict) -> dict:
    """Attach the server-authored functions already validated for this request."""
    for hook_point, fn in hooks.items():
        crawler.crawler_strategy.set_hook(hook_point, fn)
    return {"status": "success", "attached": list(hooks.keys())}


async def _crawler_arun(crawler: AsyncWebCrawler, *args, **kwargs):
    """Call the instance-decorated arun installed by AsyncWebCrawler.__init__."""
    return await getattr(crawler, "arun")(*args, **kwargs)


def _apply_server_browser_policy(browser_config, config):
    """Apply server-owned launch flags and limits to caller browser config.

    Upstream's egress_broker/governor guards cover SSRF and deep-crawl budgets,
    not Chromium's own memory growth or its ad and tracker traffic.
    """
    browser_defaults = config["crawler"]["browser"].get("kwargs", {})
    browser_config.extra_args = get_browser_extra_args(config)

    # Not text_mode: it changes the image scores back-end reads; server-built configs keep it.
    if browser_defaults.get("avoid_ads", False):
        browser_config.avoid_ads = True
    # extra_args owns the heap cap; a caller's memory_saving_mode would add a
    # second, lower one and give the request its own pool browser.
    browser_config.memory_saving_mode = False

    recycle_limit = browser_defaults.get("max_pages_before_recycle", 0)
    requested_recycle_limit = browser_config.max_pages_before_recycle
    if recycle_limit > 0 and (
        not isinstance(requested_recycle_limit, int)
        or isinstance(requested_recycle_limit, bool)
        or requested_recycle_limit <= 0
        or requested_recycle_limit > recycle_limit
    ):
        browser_config.max_pages_before_recycle = recycle_limit

    return browser_config


def with_server_browser_defaults(request_config, config):
    """Name the server's viewport and user agent where a wire browser config omits them.

    Without them a caller renders at the SDK's 1080x600 and sends its Chrome 116
    user agent, which contradicts the Chrome 156 client hints the browser reports.
    The defaults join the wire params before load because BrowserConfig derives
    its client hints from the user agent when it is constructed.
    """
    browser_defaults = config["crawler"]["browser"].get("kwargs", {})
    request_config = request_config or {}
    typed = request_config.get("type") == "BrowserConfig"
    requested = request_config.get("params") if typed else request_config
    # A malformed envelope, or one of another type, goes to the loader as sent so
    # it is rejected or read exactly as before.
    if not isinstance(requested, dict) or (not typed and "type" in requested):
        return request_config
    filled = dict(requested)
    # A viewport object missing a dimension takes it from these fields.
    for field in ("viewport_width", "viewport_height"):
        if field in browser_defaults:
            filled.setdefault(field, browser_defaults[field])
    if "user_agent" in browser_defaults and not filled.keys() & {"user_agent", "user_agent_mode"}:
        filled["user_agent"] = browser_defaults["user_agent"]
    return {**request_config, "params": filled} if typed else filled


def apply_server_crawler_defaults(loaded_config, request_config, config):
    """Apply server defaults only when the wire request omitted the field."""
    request_config = request_config or {}
    request_params = (
        request_config.get("params", {})
        if request_config.get("type") == "CrawlerRunConfig"
        else request_config
    )
    if not isinstance(request_params, dict):
        request_params = {}
    for key, value in config["crawler"]["base_config"].items():
        if (key == "max_html_bytes" or key not in request_params) and hasattr(loaded_config, key):
            setattr(loaded_config, key, value)
    # Per-URL progress lines are console chatter, not records: each crawl would
    # otherwise switch the shared crawler logger back to verbose.
    loaded_config.verbose = False
    limits = CrawlResourceSettings.from_config(config)
    loaded_config.max_iframes = min(loaded_config.max_iframes, limits.max_iframes)
    loaded_config.page_termination_timeout = min(
        loaded_config.page_termination_timeout, limits.page_termination_timeout
    )
    return loaded_config


def server_crawler_config(config, **kwargs):
    """Construct a server-owned crawler config with canonical defaults."""
    return apply_server_crawler_defaults(CrawlerRunConfig(**kwargs), kwargs, config)


class ReplicaPageDispatcher(MemoryAdaptiveDispatcher):
    """Charge concurrent pages against the replica, reusing admission once.

    Each factory instance belongs to one admitted request. Its crawler lease
    covers one running page; that credit is handed on as soon as the page ends.
    One request runs at most crawler.pool.request_max_pages at once, so a batch
    job cannot starve new /md admissions, which back-end does not retry after
    a 503.
    """

    def __init__(self, **kwargs):
        from crawler_pool import ADMISSION

        super().__init__(**kwargs)
        self._first_page = asyncio.Event()
        self._first_page.set()
        self._extra_pages = asyncio.Semaphore(ADMISSION.request_max_pages - 1)

    async def _extra_lease(self):
        from crawler_pool import (
            PAGE_BUDGET,
            _admission_wait_seconds,
            finish_queue_wait,
            start_queue_wait,
        )

        wait_id, wait_started = start_queue_wait()
        try:
            await self._extra_pages.acquire()
            try:
                return await PAGE_BUDGET.acquire(_admission_wait_seconds())
            except BaseException:
                self._extra_pages.release()
                raise
        finally:
            finish_queue_wait(wait_id, wait_started)

    def _close_extra(self, lease) -> None:
        lease.close()
        self._extra_pages.release()

    @asynccontextmanager
    async def _page_slot(self):
        from crawler_pool import BrowserCapacityError

        lease = None
        using_first = False
        try:
            while True:
                # No await between checking and claiming the request's credit.
                if self._first_page.is_set():
                    self._first_page.clear()
                    using_first = True
                    break
                acquisition = asyncio.create_task(self._extra_lease())
                credit = asyncio.create_task(self._first_page.wait())
                try:
                    await asyncio.wait((acquisition, credit), return_when=asyncio.FIRST_COMPLETED)
                    # Event completion wakes all waiters; only the loop's
                    # synchronous check-and-clear grants the first-page credit.
                    if self._first_page.is_set():
                        continue
                    if acquisition.done():
                        try:
                            lease = acquisition.result()
                        except BrowserCapacityError:
                            continue  # Contention must not fail a URL.
                        break
                finally:
                    for task in (acquisition, credit):
                        if not task.done():
                            task.cancel()
                    try:
                        await asyncio.gather(acquisition, credit, return_exceptions=True)
                    finally:
                        # Cancellation may race with successful acquisition.
                        if acquisition.done() and not acquisition.cancelled() and acquisition.exception() is None:
                            unused = acquisition.result()
                            if unused is not lease:
                                self._close_extra(unused)
            yield
        finally:
            if using_first:
                self._first_page.set()
            if lease is not None:
                self._close_extra(lease)

    async def _run_page(self, url, config, session_id):
        async with self._page_slot():
            return await super()._run_page(url, config, session_id)

    def run_urls_stream(self, urls, crawler, config):
        # arun_many's result transformer does not close its inner iterator.
        # Keep it so the request owner can drain tasks before releasing admission.
        self._stream = super().run_urls_stream(urls, crawler, config)
        return self._stream

    async def aclose(self):
        stream = getattr(self, "_stream", None)
        if stream is not None:
            await stream.aclose()


def _memory_dispatcher(config):
    """Build the shared dispatcher policy for both crawl response modes."""
    rate_config = config["crawler"]["rate_limiter"]
    return ReplicaPageDispatcher(
        max_session_permit=config["crawler"]["pool"]["max_pages"],
        memory_threshold_percent=config["crawler"]["memory_threshold_percent"],
        recovery_threshold_percent=config["crawler"]["recovery_threshold_percent"],
        rate_limiter=(
            RateLimiter(base_delay=tuple(rate_config["base_delay"]))
            if rate_config["enabled"]
            else None
        ),
    )


_SCREENSHOT_ONLY_STRIPPED_FIELDS = (
    "html",
    "cleaned_html",
    "fit_html",
    "markdown",
    "media",
    "links",
)


def _is_screenshot_only_payload(cfg) -> bool:
    return bool(
        cfg is not None
        and getattr(cfg, "screenshot_only_payload", False)
        and getattr(cfg, "screenshot", False)
    )


def _resolve_result_config(effective_config, url: Optional[str], index: int):
    if not isinstance(effective_config, list):
        return effective_config
    if url:
        for cfg in effective_config:
            if hasattr(cfg, "is_match") and cfg.is_match(url):
                return cfg
    if 0 <= index < len(effective_config):
        return effective_config[index]
    return None


def _strip_screenshot_only_payload(result_dict: Dict[str, Any]) -> Dict[str, Any]:
    for field in _SCREENSHOT_ONLY_STRIPPED_FIELDS:
        result_dict.pop(field, None)
    return result_dict


def _project_crawl_result(result, result_fields):
    """Narrow a crawl result to the caller's requested fields."""
    if not result_fields:
        return result
    return {field: result[field] for field in result_fields if field in result}


def markdown_capture(result: CrawlResult) -> dict:
    """Observations from the same render, without its headers or internal diagnostics."""
    capture = result.model_dump(include={
        "html", "status_code", "redirected_url", "redirected_status_code",
    })
    capture.update(
        html_truncated=result.html_truncated,
        html_original_bytes=result.html_original_bytes,
    )
    if result.url.startswith(("raw:", "raw://")):
        capture.update(status_code=None, redirected_url=None, redirected_status_code=None)
    markdown = result.markdown
    capture["raw_markdown"] = markdown.raw_markdown if markdown is not None else None
    return capture


class MarkdownFailure(HTTPException):
    """An HTTP failure retaining the available render for the central error handler."""

    def __init__(self, error: HTTPException, result: CrawlResult):
        super().__init__(status_code=error.status_code, detail=error.detail, headers=error.headers)
        self.code = getattr(error, "code", None)
        self.correlation_id = error.detail.correlation_id if isinstance(error.detail, CorrelatedError) else None
        self.result = result
        self.failure_telemetry = (
            getattr(error, "failure_telemetry", None)
            or getattr(result, "failure_telemetry", None)
        )
        original_bytes = result.html_original_bytes
        if result.html_truncated and original_bytes is not None:
            self.headers = {**(self.headers or {}), "X-Crawl4ai-Html-Truncated": str(original_bytes)}


class CrawlResponse(dict):
    """Serialized crawl results with trusted metadata for the HTTP and worker adapters."""

    def __init__(
        self,
        data: Dict[str, Any],
        *,
        crash_telemetry: Optional[Dict[str, Any]] = None,
        correlation_id: Optional[str] = None,
        robots_refusal: Optional[CrawlResult] = None,
        failure_telemetry: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(data)
        self.crash_telemetry = crash_telemetry
        self.correlation_id = correlation_id
        self.robots_refusal = robots_refusal
        self.failure_telemetry = failure_telemetry


def _raise_for_crawl_failure(result, *, url: Optional[str] = None, correlate_error: bool = False):
    if not result.success:
        failure_telemetry = getattr(result, "failure_telemetry", None)
        crash_telemetry = getattr(result, "renderer_crash_telemetry", None)
        resolved_ft = resolve_failure_telemetry(
            raw_message=result.error_message,
            status_code=getattr(result, "status_code", None) or 502,
            url=url or getattr(result, "url", None),
            redirected_url=getattr(result, "redirected_url", None),
            failure_telemetry=failure_telemetry,
            crash_telemetry=crash_telemetry,
        )
        if getattr(result, "robots_policy_refused", False):
            exc = HTTPException(
                status_code=result.status_code,
                detail=result.error_message,
                headers=result.response_headers,
            )
            exc.failure_telemetry = resolved_ft  # type: ignore[attr-defined]
            raise exc
        failing_url = (
            (failure_telemetry or {}).get("failed_request_url")
            if isinstance(failure_telemetry, dict)
            else None
        ) or getattr(result, "redirected_url", None) or url or getattr(result, "url", None)
        detail = (
            public_crawl_error(
                result.error_message,
                url,
                crash_telemetry=crash_telemetry,
                failure_telemetry=failure_telemetry,
            )
            if correlate_error
            else public_error_detail(result.error_message, failing_url=failing_url)
        )
        if public_error_detail(result.error_message, failing_url=failing_url) == f"Crawl failed: {DESTINATION_REFUSED}":
            exc = DestinationRefusedError(detail)
            exc.failure_telemetry = resolved_ft  # type: ignore[attr-defined]
            raise exc
        exc = HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=detail)
        exc.failure_telemetry = resolved_ft  # type: ignore[attr-defined]
        raise exc


# --- Helper to get memory ---
def _get_memory_mb():
    try:
        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception as e:
        logger.warning(f"Could not get memory info: {e}")
        return None


def _terminal_task_status(status: Any) -> bool:
    """True when a task write records completed or failed."""
    if isinstance(status, TaskStatus):
        status = status.value
    return status in (TaskStatus.COMPLETED.value, TaskStatus.FAILED.value)


async def hset_with_ttl(redis, key: str, mapping: dict, config: dict):
    """Write a task hash, expiring it only once the write is terminal.

    In-flight writes leave the key with no TTL, matching the crawl-job queue
    until its completion script. Redis runs ``noeviction``, so no task hash is
    ever evicted; a write past maxmemory fails instead. A ``completed`` or
    ``failed`` status applies ``redis.task_ttl_seconds``. A TTL of 0 still
    disables that expiry.

    Args:
        redis: Redis client instance
        key: Redis key (e.g., "task:abc123")
        mapping: Hash field-value mapping
        config: Application config containing redis.task_ttl_seconds
    """
    await redis.hset(key, mapping=mapping)
    if not _terminal_task_status(mapping.get("status")):
        return
    ttl = get_redis_task_ttl(config)
    if ttl > 0:
        await redis.expire(key, ttl)


# Redis TIME stamps and judges heartbeats, so clock skew between replica hosts
# cannot fail a live job.
_LLM_TASK_HEARTBEAT_SCRIPT = """
-- crawl4ai:llm-task-heartbeat
if redis.call('HGET', KEYS[1], 'status') ~= 'processing' then
  return 0
end
redis.call('HSET', KEYS[1], 'heartbeat_at', redis.call('TIME')[1])
return 1
"""

_FINISH_LLM_TASK_SCRIPT = """
-- crawl4ai:finish-llm-task
if redis.call('HGET', KEYS[1], 'status') ~= 'processing' then
  return 0
end
redis.call('HSET', KEYS[1], unpack(ARGV, 2))
if tonumber(ARGV[1]) > 0 then
  redis.call('EXPIRE', KEYS[1], ARGV[1])
end
return 1
"""

# A hash with no heartbeat_at came from a release that never heartbeats; during
# a rolling deploy its worker may still be running on an old replica, so it is
# never judged lost.
_RECOVER_LLM_TASK_SCRIPT = """
-- crawl4ai:recover-llm-task
local recovered = 0
if redis.call('HGET', KEYS[1], 'status') == 'processing' then
  local last_seen = tonumber(redis.call('HGET', KEYS[1], 'heartbeat_at'))
  local now = tonumber(redis.call('TIME')[1])
  if last_seen and last_seen < now - tonumber(ARGV[1]) then
    redis.call('HSET', KEYS[1], 'status', 'failed',
      'error', 'worker lost before completion')
    if tonumber(ARGV[2]) > 0 then
      redis.call('EXPIRE', KEYS[1], ARGV[2])
    end
    recovered = 1
  end
end
return {recovered, redis.call('HGETALL', KEYS[1])}
"""


def llm_task_heartbeat_seconds(config: dict) -> int:
    interval = config.get("llm", {}).get("task_heartbeat_seconds", 30)
    if isinstance(interval, bool) or not isinstance(interval, int) or interval <= 0:
        raise ValueError("llm.task_heartbeat_seconds must be a positive integer")
    return interval


def llm_orphan_scan_settings(config: dict) -> Tuple[int, int]:
    llm = config.get("llm", {})
    interval = llm.get("orphan_scan_seconds", 60)
    count = llm.get("orphan_scan_count", 100)
    for name, value in (("orphan_scan_seconds", interval), ("orphan_scan_count", count)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"llm.{name} must be a positive integer")
    return interval, count


async def _recover_llm_task(redis, task_id: str, config: dict) -> dict:
    recovered, fields = await run_lua_script(
        redis, _RECOVER_LLM_TASK_SCRIPT, 1, f"task:{task_id}",
        3 * llm_task_heartbeat_seconds(config), get_redis_task_ttl(config),
    )
    task = decode_redis_hash(dict(zip(fields[::2], fields[1::2])))
    if recovered:
        # Only the atomic transition winner notifies, even when a status read
        # and several replicas' reapers race each other or worker completion.
        # Sent in the background: a poll or reaper page must not wait through
        # a slow receiver's whole retry budget.
        webhook_config = task.get("webhook_config")
        _notify_llm_failure_later(
            config, task_id, task["url"],
            json.loads(webhook_config) if webhook_config else None, task["error"],
        )
    return task


_LLM_NOTIFICATIONS: set[asyncio.Task] = set()


def _notify_llm_failure_later(config, task_id, url, webhook_config, error) -> None:
    notification = asyncio.create_task(WebhookDeliveryService(config).notify_job_completion(
        task_id=task_id, task_type="llm_extraction", status="failed",
        urls=[url], webhook_config=webhook_config, error=error,
    ))
    _LLM_NOTIFICATIONS.add(notification)
    notification.add_done_callback(_LLM_NOTIFICATIONS.discard)


async def scan_llm_orphans(redis, config: dict, cursor: int = 0) -> int:
    """Recover one SCAN page; the caller carries the cursor between passes."""
    _, count = llm_orphan_scan_settings(config)
    cursor, keys = await redis.scan(cursor=cursor, match="task:llm_*", count=count)
    for key in keys:
        if isinstance(key, bytes):
            key = key.decode("utf-8")
        try:
            # The script checks processing/heartbeat atomically and leaves
            # live, terminal, and pre-heartbeat-release hashes untouched.
            await _recover_llm_task(redis, key.removeprefix("task:"), config)
        except RedisError:
            raise
        except Exception:
            logger.exception("Failed to recover LLM task %s", key)
    return cursor


async def reap_llm_tasks(redis, config: dict) -> None:
    interval, _ = llm_orphan_scan_settings(config)
    cursor = 0
    while True:
        try:
            cursor = await scan_llm_orphans(redis, config, cursor)
        except RedisError:
            logger.warning("LLM orphan scan failed; retrying next interval", exc_info=True)
        await asyncio.sleep(interval)


async def _heartbeat_llm_task(redis, task_id: str, config: dict) -> None:
    interval = llm_task_heartbeat_seconds(config)
    delay = interval
    while True:
        await asyncio.sleep(delay)
        try:
            if not await run_lua_script(redis, _LLM_TASK_HEARTBEAT_SCRIPT, 1, f"task:{task_id}"):
                return
            delay = interval
        except RedisError:
            # A Redis restart lasts seconds; ending the loop here would let a
            # later poll fail this live job once three intervals pass, and
            # waiting a full interval after Redis returns risks the same.
            logger.warning("LLM task %s heartbeat failed; retrying", task_id, exc_info=True)
            delay = 1.0


async def _stop_llm_heartbeat(heartbeat: asyncio.Task) -> None:
    heartbeat.cancel()
    with suppress(asyncio.CancelledError):
        await heartbeat


async def _finish_llm_task(redis, key: str, mapping: dict, config: dict) -> bool:
    fields = [item for pair in mapping.items() for item in pair]
    return bool(await run_lua_script(
        redis, _FINISH_LLM_TASK_SCRIPT, 1, key, get_redis_task_ttl(config), *fields,
    ))


async def handle_llm_qa(
    url: str,
    query: str,
    config: dict,
    provider: Optional[str] = None,
    temperature: Optional[float] = None,
    base_url: Optional[str] = None,
    *,
    redis=None,
) -> str:
    """Process QA using LLM with crawled content as context."""
    from crawler_pool import get_crawler, release_crawler
    crawler: Optional[AsyncWebCrawler] = None
    try:
        if not url.startswith(('http://', 'https://')) and not url.startswith(("raw:", "raw://")):
            url = 'https://' + url
        await asyncio.to_thread(validate_url_destination, url)

        # Get markdown content (use default config)
        from utils import load_config
        cfg = load_config()
        browser_cfg = BrowserConfig(
            extra_args=get_browser_extra_args(cfg),
            **cfg["crawler"]["browser"].get("kwargs", {}),
        )
        from egress_broker import enforce_egress
        enforce_egress(browser_cfg)
        crawler = await get_crawler(browser_cfg)
        crawler_config = server_crawler_config(cfg)
        result = await _crawler_arun(
            crawler,
            url=url,
            config=crawler_config,
        )
        _raise_for_crawl_failure(result)
        content = result.markdown.fit_markdown or result.markdown.raw_markdown

        # The crawler is no longer needed: only the materialised `content`
        # string feeds the LLM call below. Release the pooled browser and its
        # ADMISSION_SEM permit now, before the slow LLM roundtrip, so a
        # browser-pool slot is not held idle for the whole permit window.
        # `crawler = None` is load-bearing: release_crawler is not
        # idempotent for healthy pooled crawlers (it never sets
        # _docker_admission_released), so the finally block must not
        # release it a second time -- that would leak a semaphore permit
        # and over-report pool capacity.
        await release_crawler(crawler)
        crawler = None

        # Create prompt and get LLM response
        prompt = f"""Use the following content as context to answer the question.
    Content:
    {content}

    Question: {query}

    Answer:"""

        # Provider by name only; base_url/api_token are server-derived. A
        # request-supplied base_url is ignored (it was the key-exfil vector).
        from llm_broker import LLMWorkload, resolve_llm
        llm = resolve_llm(config, provider, workload=LLMWorkload.PAGE_QUESTION)
        if redis is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Crawl4AI LLM admission is unavailable",
            )
        effective_temperature = (
            temperature if temperature is not None else llm["temperature"]
        )
        qa_extra_args = dict(llm["extra_args"])
        if effective_temperature is not None:
            qa_extra_args["temperature"] = effective_temperature
        async with llm_permit(redis, config):
            response = await aperform_completion_with_backoff(
                provider=llm["provider"],
                prompt_with_variables=prompt,
                api_token=llm["api_token"],
                base_url=llm["base_url"],
                extra_args=qa_extra_args,
                base_delay=config["llm"].get("backoff_base_delay", 2),
                max_attempts=config["llm"].get("backoff_max_attempts", 1),
                exponential_factor=config["llm"].get("backoff_exponential_factor", 2)
            )

        return response.choices[0].message.content
    except (HTTPException, TargetResolutionUnavailable):
        raise
    except LLMProviderNotAllowed as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"QA processing error: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )
    finally:
        if crawler:
            await release_crawler(crawler)

class LlmExtractionRejected(RuntimeError):
    """Provider-reported extraction errors.

    Unlike everything else the catch-all below sees, this text comes from the
    LLM response, not from the server, so it is already client-facing and must
    reach the caller intact.
    """


async def process_llm_extraction(
    redis: aioredis.Redis,
    config: dict,
    task_id: str,
    url: str,
    instruction: str,
    schema: Optional[str] = None,
    cache: str = "0",
    provider: Optional[str] = None,
    webhook_config: Optional[Dict] = None,
    temperature: Optional[float] = None,
    base_url: Optional[str] = None,
    heartbeat: Optional[asyncio.Task] = None,
) -> None:
    """Process LLM extraction in background."""
    heartbeat = heartbeat or asyncio.create_task(_heartbeat_llm_task(redis, task_id, config))
    try:
        webhook_service = WebhookDeliveryService(config)
        # Recovery may have won while this factory was waiting in the queue.
        if not await run_lua_script(redis, _LLM_TASK_HEARTBEAT_SCRIPT, 1, f"task:{task_id}"):
            return
        # Validate provider
        is_valid, error_msg = validate_llm_provider(config, provider)
        if not is_valid:
            if not await _finish_llm_task(redis, f"task:{task_id}", {
                "status": TaskStatus.FAILED,
                "error": error_msg
            }, config):
                return

            # Send webhook notification on failure
            await webhook_service.notify_job_completion(
                task_id=task_id,
                task_type="llm_extraction",
                status="failed",
                urls=[url],
                webhook_config=webhook_config,
                error=error_msg
            )
            return
        # Provider by name only; base_url/api_token server-derived (no exfil).
        from llm_broker import LLMWorkload, resolve_llm
        _llm = resolve_llm(config, provider, workload=LLMWorkload.JOB_EXTRACTION)
        job_extra_args = {
            **_llm["extra_args"],
            "timeout": config["llm"].get("job_request_timeout_seconds", 120),
            "num_retries": config["llm"].get("job_request_retries", 0),
            "max_tokens": config["llm"].get("job_max_output_tokens", 4096),
        }
        effective_temperature = (
            temperature if temperature is not None else _llm["temperature"]
        )
        if effective_temperature is not None:
            job_extra_args["temperature"] = effective_temperature
        llm_strategy = LLMExtractionStrategy(
            llm_config=LLMConfig(
                provider=_llm["provider"],
                api_token=_llm["api_token"],
                temperature=effective_temperature,
                base_url=_llm["base_url"],
                backoff_max_attempts=config["llm"].get("backoff_max_attempts", 1),
            ),
            instruction=instruction,
            schema=cast(Dict, json.loads(schema) if schema else None),
            apply_chunking=False,
            extra_args=job_extra_args,
        )

        cache_mode = CacheMode.ENABLED if cache == "1" else CacheMode.WRITE_ONLY

        # Re-validate the destination at fetch time (the enqueue-time check is a
        # TOCTOU seed-only guard) and pin egress so the background fetch cannot
        # be rebound/redirected to an internal target.
        await asyncio.to_thread(validate_url_destination, url)
        from utils import load_config as _load_config
        _wcfg = await asyncio.to_thread(_load_config)
        worker_browser_cfg = BrowserConfig(
            extra_args=get_browser_extra_args(_wcfg),
            **_wcfg["crawler"]["browser"].get("kwargs", {}),
        )
        from egress_broker import enforce_egress
        enforce_egress(worker_browser_cfg)
        from crawler_pool import get_crawler, release_crawler
        async with llm_permit(redis, config):
            # The pool admits this browser and its renderer watchdog samples it;
            # a private AsyncWebCrawler would run outside both.
            crawler = await get_crawler(worker_browser_cfg)
            try:
                crawler_config = server_crawler_config(
                    _wcfg,
                    extraction_strategy=llm_strategy,
                    scraping_strategy=LXMLWebScrapingStrategy(),
                    cache_mode=cache_mode,
                )
                result = await _crawler_arun(
                    crawler,
                    url=url,
                    config=crawler_config,
                )
            finally:
                await release_crawler(crawler)

        if not result.success:
            error_message = public_crawl_error(
                result.error_message,
                url,
                crash_telemetry=getattr(result, "renderer_crash_telemetry", None),
            )
            if not await _finish_llm_task(redis, f"task:{task_id}", {
                "status": TaskStatus.FAILED,
                "error": error_message
            }, config):
                return

            # Send webhook notification on failure
            await webhook_service.notify_job_completion(
                task_id=task_id,
                task_type="llm_extraction",
                status="failed",
                urls=[url],
                webhook_config=webhook_config,
                error=error_message
            )
            return

        try:
            content = json.loads(result.extracted_content)
        except json.JSONDecodeError:
            content = result.extracted_content
        if isinstance(content, list):
            extraction_errors = [
                str(block.get("content") or "LLM extraction failed")
                for block in content
                if isinstance(block, dict) and block.get("error")
            ]
            if extraction_errors:
                raise LlmExtractionRejected("; ".join(extraction_errors))

        result_data = {"extracted_content": content}

        if not await _finish_llm_task(redis, f"task:{task_id}", {
            "status": TaskStatus.COMPLETED,
            "result": encode_task_result(content, ResultEncoding.IDENTITY)
        }, config):
            return

        # Send webhook notification on successful completion
        await webhook_service.notify_job_completion(
            task_id=task_id,
            task_type="llm_extraction",
            status="completed",
            urls=[url],
            webhook_config=webhook_config,
            result=result_data
        )

    except Exception as e:
        # This runs as a background task, so the central 500 handler never sees
        # it: str(e) would land verbatim in the task hash that /llm/job/{id}
        # returns and in the caller-supplied webhook.
        from crawler_pool import BrowserCapacityError
        expected = (LlmCapacityBusy, BrowserCapacityError, TargetResolutionUnavailable)
        level = logging.WARNING if isinstance(e, expected) else logging.ERROR
        # A pool refusal is retryable; say so instead of the generic failure.
        reason = (
            "Crawler browser pool is at capacity"
            if isinstance(e, BrowserCapacityError) else "LLM extraction failed"
        )
        error_message = (
            str(e)
            if isinstance(e, LlmExtractionRejected)
            else correlated_error(reason, e, f"llm extraction task={task_id}", level=level)
        )
        logger.log(level, "LLM extraction error: %s", e, exc_info=True)
        if not await _finish_llm_task(redis, f"task:{task_id}", {
            "status": TaskStatus.FAILED,
            "error": error_message
        }, config):
            return

        # Send webhook notification on failure
        await webhook_service.notify_job_completion(
            task_id=task_id,
            task_type="llm_extraction",
            status="failed",
            urls=[url],
            webhook_config=webhook_config,
            error=error_message
        )
    finally:
        await _stop_llm_heartbeat(heartbeat)

_PDF_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_PDF_MAX_REDIRECTS = 5
_PDF_CHUNK_BYTES = 65536
_PDF_MAGIC = b"%PDF-"


def _looks_like_pdf_url(url: str) -> bool:
    parsed = urlparse(str(url))
    if (parsed.scheme or "").lower() not in ("http", "https"):
        return False
    path = (parsed.path or "").lower()
    return path.endswith(".pdf") or "/pdf/" in path


def _is_pdf_payload(content_type: str, head: bytes) -> bool:
    mime = (content_type or "").split(";", 1)[0].strip().lower()
    return mime == "application/pdf" or _PDF_MAGIC in head[:1024]


def _pdf_limits(config: dict) -> tuple[int, int]:
    configured_bytes = int(config.get("limits", {}).get("max_body_bytes", 0) or 0)
    max_bytes = min(configured_bytes, DEFAULT_MAX_PDF_BYTES) if configured_bytes > 0 else DEFAULT_MAX_PDF_BYTES
    configured_pages = int(
        config.get("crawler", {}).get("base_config", {}).get("max_pdf_pages", DEFAULT_MAX_PDF_PAGES)
        or DEFAULT_MAX_PDF_PAGES
    )
    return max_bytes, configured_pages


def _remaining_timeout(
    timeout_seconds: Optional[float],
    deadline: Optional[float],
    *,
    default: float = 60.0,
) -> float:
    budget = default if timeout_seconds is None else float(timeout_seconds)
    if deadline is not None:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise asyncio.TimeoutError("PDF request exceeded deadline")
        budget = min(budget, remaining)
    if budget <= 0:
        raise asyncio.TimeoutError("PDF request exceeded timeout")
    return budget


def _config_supports_pdf_fast_path(cfg: Any) -> bool:
    """Return False when a CrawlerRunConfig asks for browser-only behavior."""
    from crawl4ai.extraction_strategy import NoExtractionStrategy

    if getattr(cfg, "screenshot", False) or getattr(cfg, "pdf", False):
        return False
    if getattr(cfg, "capture_mhtml", False):
        return False
    if getattr(cfg, "capture_network_requests", False) or getattr(cfg, "capture_console_messages", False):
        return False
    extraction = getattr(cfg, "extraction_strategy", None)
    if extraction is not None and not isinstance(extraction, NoExtractionStrategy):
        return False
    if getattr(cfg, "js_code", None) or getattr(cfg, "js_code_before_wait", None) or getattr(cfg, "c4a_script", None):
        return False
    if getattr(cfg, "wait_for", None) or getattr(cfg, "wait_for_images", False):
        return False
    if getattr(cfg, "css_selector", None) or getattr(cfg, "target_elements", None):
        return False
    if getattr(cfg, "deep_crawl_strategy", None) is not None:
        return False
    if getattr(cfg, "virtual_scroll_config", None) is not None:
        return False
    if getattr(cfg, "process_in_browser", False):
        return False
    if (getattr(cfg, "method", "GET") or "GET").upper() != "GET":
        return False
    if getattr(cfg, "cache_mode", None) == CacheMode.READ_ONLY:
        return False
    if getattr(cfg, "check_robots_txt", False):
        return False
    if getattr(cfg, "screenshot_quotes", None):
        return False
    md_gen = getattr(cfg, "markdown_generator", None)
    if md_gen is not None and getattr(md_gen, "content_filter", None) is not None:
        return False
    return True


def _filter_pdf_markdown(
    raw_markdown: str,
    filter_type: FilterType,
    query: Optional[str],
) -> str:
    """Apply the requested /md content filter to extracted PDF Markdown."""
    return filter_pdf_markdown(raw_markdown, filter_type.value, query)


def _build_pdf_crawl_result(
    *,
    initial_url: str,
    final_url: str,
    initial_status: Optional[int],
    final_status: int,
    response_headers: dict,
    extracted: dict,
    include_html: bool = True,
) -> CrawlResult:
    markdown = extracted["markdown"]
    fit_markdown = extracted.get("fit_markdown", markdown)
    cleaned_html = (
        "<html><body>"
        + "".join(
            f'<div class="pdf-page" data-page="{page.page_number}">{page.html}</div>'
            for page in extracted["pages"]
        )
        + "</body></html>"
        if include_html
        else ""
    )
    return CrawlResult(
        url=initial_url,
        html="",
        cleaned_html=cleaned_html,
        success=True,
        status_code=initial_status,
        redirected_url=final_url,
        redirected_status_code=final_status,
        response_headers=response_headers,
        metadata=extracted["metadata"],
        markdown=MarkdownGenerationResult(
            raw_markdown=markdown,
            markdown_with_citations=markdown,
            references_markdown="",
            fit_markdown=fit_markdown,
        ),
    )


async def _fetch_archive_pdf_or_html(
    redis,
    config: dict,
    url: str,
    *,
    max_bytes: int,
    max_pages: int,
    deadline: Optional[float],
    remaining_hops: int,
    timeout_seconds: Optional[float],
    include_html: bool,
    filter_mode: Optional[str] = None,
    filter_query: Optional[str] = None,
) -> tuple[Optional[CrawlResult], Optional[dict]]:
    archive_hops = int(config.get("archive", {}).get("max_redirect_hops", remaining_hops))
    effective_hops = min(remaining_hops, archive_hops)
    effective_timeout = _remaining_timeout(timeout_seconds, deadline, default=60.0)
    fetched = await archive_fetch(
        redis,
        config,
        url,
        binary=True,
        include_headers=True,
        max_body_bytes=max_bytes,
        max_redirect_hops=effective_hops,
        overflow_status_code=status.HTTP_413_CONTENT_TOO_LARGE,
        timeout_seconds=effective_timeout,
        enforce_egress=True,
    )
    raw_bytes = base64.b64decode(fetched["bodyBase64"])
    content_type = fetched.get("contentType") or ""
    final_status = int(fetched["status"])
    initial_status = fetched.get("initialStatus")
    response_headers = fetched.get("responseHeaders") or {}
    if _is_pdf_payload(content_type, raw_bytes):
        if not (200 <= final_status < 300):
            return (
                CrawlResult(
                    url=url,
                    html="",
                    success=False,
                    status_code=initial_status,
                    redirected_url=fetched["url"],
                    redirected_status_code=final_status,
                    response_headers=response_headers,
                    error_message=f"HTTP {final_status}",
                ),
                None,
            )
        if len(raw_bytes) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"PDF exceeds max_body_bytes ({max_bytes} bytes)",
            )
        extract_timeout = _remaining_timeout(None, deadline, default=60.0)
        extracted = await run_pdf_inspector_isolated(
            raw_bytes,
            max_pdf_bytes=max_bytes,
            max_pdf_pages=max_pages,
            include_html=include_html,
            include_pages=include_html,
            filter_mode=filter_mode,
            filter_query=filter_query,
            timeout_s=extract_timeout,
        )
        return (
            _build_pdf_crawl_result(
                initial_url=url,
                final_url=fetched["url"],
                initial_status=initial_status,
                final_status=final_status,
                response_headers=response_headers,
                extracted=extracted,
                include_html=include_html,
            ),
            None,
        )
    if final_status < 200 or final_status >= 400:
        return (
            CrawlResult(
                url=url,
                html="",
                success=False,
                status_code=initial_status,
                redirected_url=fetched["url"],
                redirected_status_code=final_status,
                response_headers=response_headers,
                error_message=f"HTTP {final_status}",
            ),
            None,
        )
    return (
        None,
        {
            "url": fetched["url"],
            "status": final_status,
            "initialStatus": initial_status,
            "contentType": content_type,
            "responseHeaders": response_headers,
            "body": raw_bytes.decode("utf-8", errors="replace"),
        },
    )


async def _try_fetch_pdf_result(
    redis,
    config: dict,
    url: str,
    *,
    deadline: Optional[float] = None,
    timeout_seconds: Optional[float] = None,
    include_html: bool = True,
    filter_mode: Optional[str] = None,
    filter_query: Optional[str] = None,
    max_redirects: int = _PDF_MAX_REDIRECTS,
) -> tuple[Optional[CrawlResult], Optional[dict]]:
    """Pre-browser PDF fast-path with SSRF pinning, redirects, caps, and archive budget."""
    if not has_pdf_inspector() or not _looks_like_pdf_url(url):
        return None, None
    max_bytes, max_pages = _pdf_limits(config)
    if is_archive_url(url):
        return await _fetch_archive_pdf_or_html(
            redis,
            config,
            url,
            max_bytes=max_bytes,
            max_pages=max_pages,
            deadline=deadline,
            remaining_hops=max_redirects,
            timeout_seconds=timeout_seconds,
            include_html=include_html,
            filter_mode=filter_mode,
            filter_query=filter_query,
        )

    current = url
    initial_status: Optional[int] = None
    proxy_url = get_egress_proxy()
    total_timeout = _remaining_timeout(timeout_seconds, deadline, default=60.0)
    client_timeout = aiohttp.ClientTimeout(connect=min(10.0, total_timeout), total=total_timeout)
    ssl_opt = False if ALLOW_INSECURE_TLS else None

    for hop in range(max_redirects + 1):
        remaining_hops = max_redirects - hop
        await asyncio.to_thread(validate_url_destination, current)
        if is_archive_url(current):
            return await _fetch_archive_pdf_or_html(
                redis,
                config,
                current,
                max_bytes=max_bytes,
                max_pages=max_pages,
                deadline=deadline,
                remaining_hops=remaining_hops,
                timeout_seconds=timeout_seconds,
                include_html=include_html,
                filter_mode=filter_mode,
                filter_query=filter_query,
            )
        if proxy_url:
            connector = aiohttp.TCPConnector(ssl=ssl_opt)
            request_kwargs: dict[str, Any] = {"proxy": proxy_url}
        else:
            target = await resolve_and_pin_async(current)
            connector = aiohttp.TCPConnector(
                resolver=_PinnedResolver(target.host, target.port, target.ip),
                ssl=ssl_opt,
            )
            request_kwargs = {}
        try:
            async with aiohttp.ClientSession(connector=connector, timeout=client_timeout) as session:
                async with session.get(current, allow_redirects=False, **request_kwargs) as response:
                    if initial_status is None:
                        initial_status = response.status
                    location = response.headers.get("location")
                    if response.status in _PDF_REDIRECT_STATUSES and location:
                        if remaining_hops <= 0:
                            raise HTTPException(
                                status_code=status.HTTP_502_BAD_GATEWAY,
                                detail="Too many redirects downloading PDF",
                            )
                        current = urljoin(current, location)
                        continue
                    if response.status >= 400:
                        return None, None
                    content_type = response.headers.get("content-type") or ""
                    mime = content_type.split(";", 1)[0].strip().lower()
                    content_length = response.headers.get("content-length")
                    if mime == "application/pdf" and max_bytes > 0 and content_length:
                        try:
                            declared = int(content_length)
                        except ValueError:
                            declared = -1
                        if declared > max_bytes:
                            raise HTTPException(
                                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                                detail=f"PDF exceeds max_body_bytes ({max_bytes} bytes)",
                            )
                    chunks: list[bytes] = []
                    total = 0
                    decided = False
                    async for chunk in response.content.iter_chunked(_PDF_CHUNK_BYTES):
                        chunks.append(chunk)
                        total += len(chunk)
                        if not decided and total >= 1024:
                            head = b"".join(chunks)
                            if not _is_pdf_payload(content_type, head):
                                return None, None
                            decided = True
                        if total > max_bytes:
                            if not decided and not _is_pdf_payload(content_type, b"".join(chunks)):
                                return None, None
                            raise HTTPException(
                                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                                detail=f"PDF exceeds max_body_bytes ({max_bytes} bytes)",
                            )
                    raw_bytes = b"".join(chunks)
                    if not decided and not _is_pdf_payload(content_type, raw_bytes):
                        return None, None
                    final_status = response.status
                    response_headers = dict(response.headers)
                    break
        except (HTTPException, DestinationRefusedError, EgressBlocked, TargetResolutionUnavailable, ArchiveBudgetSpent):
            raise
        except asyncio.TimeoutError:
            if timeout_seconds is not None:
                raise
            return None, None
        except (aiohttp.ClientError, OSError):
            return None, None
    else:
        return None, None

    extract_timeout = _remaining_timeout(None, deadline, default=60.0)
    extracted = await run_pdf_inspector_isolated(
        raw_bytes,
        max_pdf_bytes=max_bytes,
        max_pdf_pages=max_pages,
        include_html=include_html,
        include_pages=include_html,
        filter_mode=filter_mode,
        filter_query=filter_query,
        timeout_s=extract_timeout,
    )
    return (
        _build_pdf_crawl_result(
            initial_url=url,
            final_url=current,
            initial_status=initial_status,
            final_status=final_status,
            response_headers=response_headers,
            extracted=extracted,
            include_html=include_html,
        ),
        None,
    )


async def handle_markdown_request(
    redis,
    url: str,
    filter_type: FilterType,
    query: Optional[str] = None,
    cache: str = "0",
    config: Optional[dict] = None,
    provider: Optional[str] = None,
    temperature: Optional[float] = None,
    base_url: Optional[str] = None,
    oversize_policy: Optional[str] = None,
    page_timeout_ms: Optional[int] = None,
) -> Tuple[Optional[str], CrawlResult]:
    """Return selected markdown alongside the render that produced it."""
    config = config or {}
    crawler: Optional[AsyncWebCrawler] = None
    result: Optional[CrawlResult] = None
    llm = None
    try:
        # Validate provider if using LLM filter
        if filter_type == FilterType.LLM:
            is_valid, error_msg = validate_llm_provider(config, provider)
            if not is_valid:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=error_msg
                )
            from llm_broker import LLMWorkload, resolve_llm

            llm = resolve_llm(config, provider, workload=LLMWorkload.MARKDOWN_FILTER)
        decoded_url = unquote(url)
        if not decoded_url.startswith(('http://', 'https://')) and not decoded_url.startswith(("raw:", "raw://")):
            decoded_url = 'https://' + decoded_url
        await asyncio.to_thread(validate_url_destination, decoded_url)

        from utils import load_config as _load_config
        _cfg = config or _load_config()
        cache_mode = CacheMode.ENABLED if cache == "1" else CacheMode.WRITE_ONLY
        # Check cache before probing/fetching PDFs so cache hits skip download and parse.
        cached_hit = False
        if cache_mode == CacheMode.ENABLED and not decoded_url.startswith(("raw:", "raw://")):
            from crawl4ai.async_webcrawler import async_db_manager

            cached = await async_db_manager.aget_cached_url(decoded_url)
            if (
                cached is not None
                and cached.success
                and cached.get_markdown_generation_result() is not None
            ):
                if filter_type == FilterType.RAW:
                    return cached.markdown.raw_markdown, cached
                if filter_type in {FilterType.FIT, FilterType.BM25}:
                    cached_fit = cached.markdown.fit_markdown
                    if cached_fit:
                        return cached_fit, cached
                    selected_md = await asyncio.to_thread(
                        _filter_pdf_markdown, cached.markdown.raw_markdown, filter_type, query
                    )
                    return selected_md, cached
                result = cached
                cached_hit = True

        # Keep the request wall-clock deadline untouched for PDF fast-path,
        # archive prefetch, pool admission, and teardown; `_crawl_web` enforces
        # `page_timeout` + `page_termination_timeout` inside `_crawler_arun`.
        seconds = wall_clock_seconds(_cfg)
        deadline = asyncio.get_running_loop().time() + seconds if seconds > 0 else None
        pdf_result: Optional[CrawlResult] = None
        archive_entry: Optional[dict] = None
        pdf_from_fast_path = False
        if not cached_hit and has_pdf_inspector() and _looks_like_pdf_url(decoded_url):
            pdf_result, archive_entry = await _await_before_deadline(
                _try_fetch_pdf_result(
                    redis,
                    _cfg,
                    decoded_url,
                    deadline=deadline,
                    timeout_seconds=(page_timeout_ms / 1000.0 if page_timeout_ms is not None else None),
                    include_html=(filter_type == FilterType.LLM),
                    filter_mode=filter_type.value,
                    filter_query=query,
                ),
                deadline,
            )
        if cached_hit:
            pass
        elif pdf_result is not None:
            result = pdf_result
            pdf_from_fast_path = True
        else:
            if filter_type in {FilterType.RAW, FilterType.LLM}:
                md_generator = DefaultMarkdownGenerator()
            else:
                content_filter = {
                    FilterType.FIT: PruningContentFilter(),
                    FilterType.BM25: BM25ContentFilter(user_query=query or ""),
                }[filter_type]
                md_generator = DefaultMarkdownGenerator(content_filter=content_filter)

            browser_cfg = BrowserConfig(
                extra_args=get_browser_extra_args(_cfg),
                **_cfg["crawler"]["browser"].get("kwargs", {}),
            )
            from egress_broker import enforce_egress
            enforce_egress(browser_cfg)
            crawler_kwargs = {
                "markdown_generator": md_generator,
                "scraping_strategy": LXMLWebScrapingStrategy(),
                # Safe across shared SQLite cache rows: arun pops media["tables"]
                # before acache_url runs, and crawled_data has no tables column.
                "table_extraction": NoTableExtraction(),
                "cache_mode": cache_mode,
            }
            if page_timeout_ms is not None:
                crawler_kwargs["page_timeout"] = page_timeout_ms
            crawler_config = server_crawler_config(_cfg, **crawler_kwargs)
            # Fetch archive URLs through the node budget before taking a pooled
            # browser: the crawl runs on the raw body, so no browser touches
            # archive.org. A spent budget raises ArchiveBudgetSpent (429) here.
            responses = (
                {decoded_url: archive_entry}
                if archive_entry is not None
                else await _await_before_deadline(
                    prefetch_archive(redis, _cfg, [decoded_url]), deadline
                )
            )
            crawler = await _await_before_deadline(acquire_crawler(browser_cfg, responses), deadline)
            result = await _await_before_deadline(_crawler_arun(
                crawler,
                url=decoded_url,
                config=crawler_config,
                include_schema_html=False,
                truncate_html=(oversize_policy or _cfg["crawler"]["base_config"].get("oversize_policy")) == "truncate",
            ), deadline)

        _raise_for_crawl_failure(result, url=decoded_url, correlate_error=True)

        if pdf_from_fast_path and cache_mode == CacheMode.ENABLED and result.success:
            from crawl4ai.async_webcrawler import async_db_manager

            await async_db_manager.acache_url(result)

        if pdf_from_fast_path and filter_type in {FilterType.FIT, FilterType.BM25}:
            return result.markdown.fit_markdown or "", result

        if filter_type == FilterType.LLM:
            prompt = PROMPT_FILTER_CONTENT.replace(
                "{HTML}",
                escape_json_string(sanitize_html(result.cleaned_html)),
            ).replace(
                "{REQUEST}",
                query or "Extract main content",
            )
            # The crawler is no longer needed: only the materialised `prompt`
            # string feeds the LLM call below. Release the pooled browser and
            # its ADMISSION_SEM permit now, before the slow LLM roundtrip, so
            # a browser-pool slot is not held idle for the whole permit window.
            # `crawler = None` is load-bearing: release_crawler is not
            # idempotent for healthy pooled crawlers (it never sets
            # _docker_admission_released), so the finally block must not
            # release it a second time -- that would leak a semaphore permit
            # and over-report pool capacity.
            await _dispose_crawler(crawler)
            crawler = None
            effective_temperature = (
                temperature if temperature is not None else llm["temperature"]
            )
            md_extra_args = dict(llm["extra_args"])
            if effective_temperature is not None:
                md_extra_args["temperature"] = effective_temperature
            async with llm_permit(redis, config):
                response = await aperform_completion_with_backoff(
                    provider=llm["provider"],
                    prompt_with_variables=prompt,
                    api_token=llm["api_token"],
                    base_url=llm["base_url"],
                    extra_args=md_extra_args,
                    max_attempts=1,
                )
            markdown = extract_xml_data(
                ["content"],
                response.choices[0].message.content or "",
            )["content"]
            if not markdown:
                empty_err = HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="LLM markdown filter returned no content",
                )
                empty_err.failure_telemetry = {  # type: ignore[attr-defined]
                    "reason": "llm_filter_empty",
                    "hop": "llm_filter",
                    "phase": "markdown_filter",
                }
                raise empty_err
            return markdown, result

        return (
            result.markdown.raw_markdown
            if filter_type == FilterType.RAW
            else result.markdown.fit_markdown,
            result,
        )

    except TargetResolutionUnavailable:
        raise
    except Exception as error:
        orig_ft = getattr(error, "failure_telemetry", None)
        if isinstance(error, asyncio.TimeoutError):
            timeout_ft = dict(orig_ft) if isinstance(orig_ft, dict) else resolve_failure_telemetry(
                raw_message=str(error),
                status_code=504,
                error=error,
            )
            timeout_ft.setdefault("reason", "page_timeout")
            error = HTTPException(status_code=504, detail="Crawl exceeded the time limit")
            error.failure_telemetry = timeout_ft  # type: ignore[attr-defined]
        elif isinstance(error, LLMProviderNotAllowed):
            error = HTTPException(status_code=400, detail=str(error))
        elif not isinstance(error, HTTPException):
            logger.error("Markdown error: %s", error, exc_info=True)
            resolved_ft = dict(orig_ft) if isinstance(orig_ft, dict) else resolve_failure_telemetry(
                raw_message=str(error),
                status_code=500,
                error=error,
            )
            wrapped = HTTPException(status_code=500, detail=str(error))
            wrapped.failure_telemetry = resolved_ft  # type: ignore[attr-defined]
            error = wrapped
        if result is None:
            raise error
        raise MarkdownFailure(error, result) from error
    finally:
        if crawler:
            await _dispose_crawler(crawler)

async def handle_llm_request(
    redis: aioredis.Redis,
    background_tasks: BackgroundTasks,
    request: Request,
    input_path: str,
    query: Optional[str] = None,
    schema: Optional[str] = None,
    cache: str = "0",
    config: Optional[dict] = None,
    provider: Optional[str] = None,
    webhook_config: Optional[Dict] = None,
    temperature: Optional[float] = None,
    api_base_url: Optional[str] = None,
    requester: Optional[str] = None,
    is_admin: bool = False,
) -> JSONResponse:
    """Handle LLM extraction requests."""
    config = config or {}
    base_url = get_base_url(request)

    try:
        if is_task_id(input_path):
            return await handle_task_status(
                redis, input_path, base_url,
                collection="llm/job",
                requester=requester, is_admin=is_admin,
                config=config,
            )

        if not query:
            return JSONResponse({
                "message": "Please provide an instruction",
                "_links": {
                    "example": {
                        "href": f"{base_url}/llm/{input_path}?q=Extract+main+content",
                        "title": "Try this example"
                    }
                }
            })

        return await create_new_task(
            redis,
            background_tasks,
            input_path,
            query,
            schema,
            cache,
            base_url,
            config,
            provider,
            webhook_config,
            temperature,
            api_base_url,
            owner=requester,
        )

    except (HTTPException, TargetResolutionUnavailable):
        raise  # 429/503 (queue/quota), 400, etc. - don't mask as 500
    except Exception:
        logger.exception("LLM endpoint failed")
        raise

async def handle_task_status(
    redis: aioredis.Redis,
    task_id: str,
    base_url: str,
    *,
    collection: str,
    keep: bool = False,
    requester: Optional[str] = None,
    is_admin: bool = False,
    config: Optional[dict] = None,
) -> JSONResponse:
    """Handle task status check requests.

    Enforces ownership: a task records the `owner` (principal sub) that created
    it; a different requester gets 404 (not 403, so task existence is not
    revealed). Admin-scope principals may read any task.

    Terminal reads preserve expiry. Recovering an orphan is a terminal write,
    so it arms the same retention as worker completion. ``keep`` never changes
    retention.
    """
    task = await redis.hgetall(f"task:{task_id}")
    if not task:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Task not found"
        )

    task = decode_redis_hash(cast(Dict[bytes, bytes], task))

    owner = task.get("owner")
    if owner and not is_admin and owner != requester:
        # Do not leak existence of someone else's task.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Task not found"
        )

    # Only LLM tasks heartbeat; a crawl job read through this route keeps its
    # own lease-based recovery.
    config = config or {}
    if (
        collection == "llm/job" and task_id.startswith("llm_")
        and task["status"] == TaskStatus.PROCESSING and "heartbeat_at" in task
    ):
        # Redis TIME is the sole clock for both stamps and recovery verdicts.
        task = await _recover_llm_task(redis, task_id, config)
        if not task:
            raise HTTPException(status_code=404, detail="Task not found")

    response = create_task_response(task, task_id, base_url, collection)

    return JSONResponse(response)

async def create_new_task(
    redis: aioredis.Redis,
    background_tasks: BackgroundTasks,
    input_path: str,
    query: str,
    schema: Optional[str],
    cache: str,
    base_url: str,
    config: dict,
    provider: Optional[str] = None,
    webhook_config: Optional[Dict] = None,
    temperature: Optional[float] = None,
    api_base_url: Optional[str] = None,
    owner: Optional[str] = None,
) -> JSONResponse:
    """Create and initialize a new task."""
    decoded_url = unquote(input_path)
    if not decoded_url.startswith(('http://', 'https://')) and not decoded_url.startswith(("raw:", "raw://")):
        decoded_url = 'https://' + decoded_url
    await asyncio.to_thread(validate_url_destination, decoded_url)

    llm_task_heartbeat_seconds(config)
    task_id = f"llm_{uuid4().hex}"

    task_data = {
        "status": TaskStatus.PROCESSING,
        "created_at": datetime.now().isoformat(),
        "url": decoded_url
    }
    if owner:
        task_data["owner"] = owner

    # Store webhook config if provided
    if webhook_config:
        task_data["webhook_config"] = json.dumps(webhook_config)

    # heartbeat_at marks this hash recoverable from accept, so work waiting in
    # the local queue is covered. Use the same clock as renewal and recovery.
    task_data["heartbeat_at"] = (await redis.time())[0]
    await hset_with_ttl(redis, f"task:{task_id}", task_data, config)
    heartbeat = asyncio.create_task(_heartbeat_llm_task(redis, task_id, config))

    async def cancel_task() -> None:
        error = "LLM extraction interrupted by server shutdown"
        try:
            if await _finish_llm_task(redis, f"task:{task_id}", {
                "status": TaskStatus.FAILED, "error": error,
            }, config):
                # The reaper skips terminal tasks, so this is the only notice
                # a webhook-only client gets; bounded so shutdown cannot hang.
                with suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(
                        WebhookDeliveryService(config).notify_job_completion(
                            task_id=task_id, task_type="llm_extraction", status="failed",
                            urls=[decoded_url], webhook_config=webhook_config, error=error,
                        ),
                        timeout=10,
                    )
        finally:
            await _stop_llm_heartbeat(heartbeat)

    try:
        await _enqueue_job(
            background_tasks,
            lambda: process_llm_extraction(
                redis, config, task_id, decoded_url, query, schema, cache,
                provider, webhook_config, temperature, api_base_url,
                heartbeat=heartbeat,
            ),
            principal=owner,
            on_cancel=cancel_task,
        )
    except BaseException:
        # Admission failures have no worker to own the heartbeat or hash.
        try:
            await redis.delete(f"task:{task_id}")
        finally:
            await _stop_llm_heartbeat(heartbeat)
        raise

    task_url = f"{base_url.rstrip('/')}/llm/job/{task_id}"
    return JSONResponse({
        "task_id": task_id,
        "status": TaskStatus.PROCESSING,
        "url": decoded_url,
        "_links": {
            "self": {"href": task_url},
            "status": {"href": task_url}
        }
    }, status_code=status.HTTP_202_ACCEPTED)

def create_task_response(task: dict, task_id: str, base_url: str, collection: str) -> dict:
    """Create response for task status check."""
    task_url = f"{base_url.rstrip('/')}/{collection}/{task_id}"
    response = {
        "task_id": task_id,
        "status": task["status"],
        "created_at": task["created_at"],
        "url": task["url"],
        "_links": {
            "self": {"href": task_url},
            "refresh": {"href": task_url}
        }
    }

    # A crawl job whose URLs all failed is terminal-failed but still carries
    # its per-URL diagnostics, so result and error are not exclusive.
    try:
        result = decode_task_result(task, task_id)
    except ResultTooLarge as error:
        # Stored before results were bounded: poll it as a terminal failure
        # instead of inflating it past the read budget into a 500.
        response["status"] = TaskStatus.FAILED.value
        response["error"] = f"result_too_large: {error}"
        return response
    if task.get("result"):
        response["result"] = result
    if task["status"] == TaskStatus.FAILED:
        response["error"] = task["error"]

    return response


async def _new_hook_crawler(browser_config) -> AsyncWebCrawler:
    """Create an isolated crawler for request-local declarative hooks.

    A pooled crawler can serve concurrent requests, so mutating its strategy hook
    map cannot be made request-local by snapshot/restore. Hook-bearing requests
    use a dedicated crawler; ordinary requests keep the shared pool throughput.
    """
    from crawler_pool import get_dedicated_crawler

    return await get_dedicated_crawler(browser_config)


async def _dispose_crawler(crawler: Optional[AsyncWebCrawler]) -> None:
    if crawler is None:
        return
    if getattr(crawler, "_docker_admission_released", False):
        return
    if getattr(crawler, "_docker_request_owned", False):
        from crawler_pool import release_dedicated_crawler

        await release_dedicated_crawler(crawler)
        return
    from crawler_pool import release_crawler

    await release_crawler(crawler)


async def _stream_before_deadline(
    results_gen: AsyncGenerator,
    deadline_at: float,
) -> AsyncGenerator:
    """Bound the full generator lifetime using a deadline set before setup."""
    iterator = aiter(results_gen)
    try:
        while True:
            remaining = deadline_at - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise asyncio.TimeoutError
            try:
                result = await asyncio.wait_for(anext(iterator), timeout=remaining)
            except StopAsyncIteration:
                return
            yield result
    finally:
        close = getattr(iterator, "aclose", None)
        if close:
            with suppress(Exception):
                await close()


async def _await_before_deadline(awaitable, deadline_at: Optional[float]):
    if deadline_at is None:
        return await awaitable
    remaining = deadline_at - asyncio.get_running_loop().time()
    if remaining <= 0:
        close = getattr(awaitable, "close", None)
        if close:
            close()
        raise asyncio.TimeoutError
    return await asyncio.wait_for(awaitable, timeout=remaining)


async def _track_request_start(endpoint: str, urls: List[str], browser_config: dict) -> str:
    """Register a request on the monitor; the monitor is never critical."""
    request_id = f"req_{uuid4().hex[:8]}"
    try:
        from monitor import get_monitor
        await get_monitor().track_request_start(
            request_id, endpoint, urls[0] if urls else "batch", browser_config
        )
    except Exception:
        pass
    return request_id


async def _close_aborted_request(request_id: str, pending: Optional[BaseException]) -> None:
    """Close a still-active monitor entry from the exception that aborted it.

    Every exit that skipped an explicit track_request_end — SSRF 400s,
    request-validation 400s, deadline 504s, client cancellation — would
    otherwise leave the entry "active" forever (issue #2). Deliberate-status
    HTTPException details are already client-safe; anything else gets a type
    name only, because /monitor/* returns this text to any data-scope principal.
    """
    try:
        from monitor import get_monitor
        monitor = get_monitor()
        # The still-active guard is load-bearing, not redundant with the one
        # inside track_request_end: when the caller already recorded (e.g. the
        # correlated, sanitized 500), this must never overwrite it with the
        # in-flight exception's detail — the generic 500 carries raw str(e).
        if request_id not in monitor.active_requests:
            return
        if isinstance(pending, HTTPException) and pending.status_code != 500:
            aborted_status = pending.status_code
            aborted_error = str(pending.detail)[:500]
        elif isinstance(pending, TargetResolutionUnavailable):
            aborted_status = 503
            aborted_error = "Temporary URL resolution failure"
        else:
            aborted_status = 500
            aborted_error = (
                f"request aborted: {type(pending).__name__}" if pending else "request aborted"
            )
        await monitor.track_request_end(
            request_id, success=False, error=aborted_error, status_code=aborted_status
        )
    except BaseException:
        # Monitor not critical — and nothing here may shadow the caller's
        # crawler disposal, cancellation included.
        pass


async def stream_results(
    crawler: Optional[AsyncWebCrawler],
    results_gen: AsyncGenerator,
    request_id: Optional[str] = None,
    *,
    result_fields: Optional[List[str]] = None,
    screenshot_only_payload: bool = False,
) -> AsyncGenerator[bytes, None]:
    """Stream results with heartbeats and completion markers.

    The HTTP status is already 200 once bytes flow, so the monitor record
    carries the crawl verdict: success when any URL succeeded and the stream
    reached its completion marker (issue #78).
    """
    from utils import datetime_handler
    any_url_succeeded = False
    first_error: Optional[str] = None
    if result_fields:
        result_fields = list(dict.fromkeys(result_fields))
    # Cleared only when the completion marker is produced: a consumer that
    # closes the generator early (client gone while parked on a write) must
    # not be recorded as a success.
    terminal_error: Optional[str] = "Stream closed before completion"
    preview = active_preview.get()
    try:
        if preview is not None:
            yield b""  # Flush lazy ASGI headers before a droppable body write.
        async for result in results_gen:
            if preview is not None:
                # Previews require one URL. Release the crawl before its result can block on the reader.
                await results_gen.aclose()
            try:
                server_memory_mb = _get_memory_mb()
                crash_telemetry = getattr(result, "renderer_crash_telemetry", None)
                failure_telemetry = getattr(result, "failure_telemetry", None)
                result_dict = await asyncio.to_thread(result.model_dump)
                if result_dict.get("error_message"):
                    result_dict["error_message"] = public_crawl_error(
                        result_dict["error_message"],
                        result_dict.get("url"),
                        crash_telemetry=crash_telemetry,
                        failure_telemetry=failure_telemetry,
                    )
                if result_dict.get("success"):
                    any_url_succeeded = True
                elif first_error is None:
                    first_error = result_dict.get("error_message") or "Crawl failed"
                logger.info(f"Streaming result for {result_dict.get('url', 'unknown')}")
                if screenshot_only_payload:
                    _strip_screenshot_only_payload(result_dict)
                result_dict = _project_crawl_result(result_dict, result_fields)
                if preview is not None and (preview.reason == 'replaced' or (preview.reason == 'sent' and not result.success)):
                    result_dict['preview_void'] = True
                result_dict['server_memory_mb'] = server_memory_mb
                if "fit_html" in result_dict and not (result_dict["fit_html"] is None or isinstance(result_dict["fit_html"], str)):
                    result_dict["fit_html"] = None
                if result_dict.get('pdf') is not None:
                    result_dict['pdf'] = b64encode(result_dict['pdf']).decode('utf-8')
                data = await asyncio.to_thread(
                    lambda: (json.dumps(result_dict, default=datetime_handler) + "\n").encode("utf-8")
                )
                yield data
            except Exception as e:
                streamed_url = getattr(result, 'url', 'unknown')
                error_response = {
                    "error": correlated_error("Result serialization failed", e, f"stream url={streamed_url}"),
                    "url": streamed_url,
                }
                yield (json.dumps(error_response) + "\n").encode('utf-8')

        terminal_error = None
        yield json.dumps({"status": "completed"}).encode('utf-8')

    except asyncio.TimeoutError:
        logger.warning("Streaming crawl exceeded its wall-clock deadline")
        terminal_error = "Crawl exceeded the time limit"
        yield (json.dumps({"status": "failed", "error": terminal_error, "status_code": 504}) + "\n").encode("utf-8")
    except HTTPException as error:
        terminal_error = (
            correlated_error("Streaming crawl failed", error.detail)
            if error.status_code == 500 else str(error.detail)
        )
        yield (json.dumps({
            "status": "failed", "error": terminal_error, "status_code": error.status_code,
        }) + "\n").encode("utf-8")
    except Exception:
        logger.exception("Streaming crawl failed")
        terminal_error = "Streaming crawl failed"
        yield (json.dumps({"status": "failed", "error": terminal_error, "status_code": 500}) + "\n").encode("utf-8")
    except asyncio.CancelledError:
        logger.warning("Client disconnected during streaming")
        terminal_error = "Client disconnected during streaming"
    finally:
        if request_id is not None:
            try:
                from monitor import get_monitor
                async with asyncio.timeout(1) if preview is not None else nullcontext():
                    await get_monitor().track_request_end(
                        request_id,
                        success=any_url_succeeded and terminal_error is None,
                        error=terminal_error or (None if any_url_succeeded else first_error or "Crawl failed"),
                        status_code=200,
                    )
            except BaseException:
                pass  # Monitor not critical; never shadow the disposal below.
        try:
            close = getattr(results_gen, "aclose", None)
            if close:
                await close()
        finally:
            await _dispose_crawler(crawler)


async def _normalize_and_validate_seeds(urls: List[str]) -> List[str]:
    """Prefix bare hosts with https:// and SSRF-validate every seed URL's
    destination. Shared by the streaming and non-streaming crawl handlers so a
    new entry point cannot silently skip the destination check."""
    urls = [('https://' + url) if not url.startswith(('http://', 'https://')) and not url.startswith(("raw:", "raw://")) else url for url in urls]
    for url in urls:
        await asyncio.to_thread(validate_url_destination, url)
    return urls


async def handle_crawl_request(
    urls: List[str],
    browser_config: dict,
    crawler_config: dict,
    config: dict,
    hooks_config: Optional[dict] = None,
    crawler_configs: Optional[List[dict]] = None,
    result_fields: Optional[List[str]] = None,
    redis=None,
) -> dict:
    """Handle non-streaming crawl requests with optional hooks."""
    deadline_seconds = wall_clock_seconds(config)
    deadline_at = (
        asyncio.get_running_loop().time() + deadline_seconds
        if deadline_seconds > 0
        else None
    )
    request_id = await _track_request_start("/crawl", urls, browser_config)
    crawler: Optional[AsyncWebCrawler] = None

    start_mem_mb = _get_memory_mb() # <--- Get memory before
    start_time = time.time()
    mem_delta_mb = None
    peak_mem_mb = start_mem_mb

    try:
        urls = await _normalize_and_validate_seeds(urls)
        loaded_browser_config = BrowserConfig.load(
            with_server_browser_defaults(browser_config, config),
            provenance=Provenance.UNTRUSTED,
        )
        _apply_server_browser_policy(loaded_browser_config, config)
        loaded_crawler_config = CrawlerRunConfig.load(
            crawler_config,
            provenance=Provenance.UNTRUSTED,
        )
        from egress_broker import enforce_egress
        enforce_egress(loaded_browser_config)
        from governor import clamp_deep_crawl
        clamp_deep_crawl(loaded_crawler_config)

        # Every request input must validate before a reservation is spent:
        # per-URL crawler overrides and declarative hook specs both reject
        # with 400, so they are loaded ahead of the archive materialization.
        if crawler_configs and len(urls) > 1:
            # Per-URL config list: deserialize each and apply base_config
            config_list = [CrawlerRunConfig.load(cc, provenance=Provenance.UNTRUSTED) for cc in crawler_configs]
            for cfg, request_config in zip(config_list, crawler_configs):
                apply_server_crawler_defaults(cfg, request_config, config)
            effective_config = config_list
        else:
            # Single config (original behavior)
            effective_config = apply_server_crawler_defaults(
                loaded_crawler_config,
                crawler_config,
                config,
            )

        # Validate hooks before spending a reservation or acquiring a browser.
        hooks = build_declarative_hooks(
            hooks_config.get("hooks", []) or []
        ) if hooks_config else {}

        pdf_results_by_index: Dict[int, CrawlResult] = {}
        prefetched_archive: Dict[str, dict] = {}
        remaining_indices: List[int] = []
        remaining_urls: List[str] = []
        for idx, url in enumerate(urls):
            if isinstance(effective_config, list):
                matched_cfg = next((c for c in effective_config if c.is_match(url)), None)
            else:
                matched_cfg = effective_config
            can_fast_path = (
                not hooks
                and matched_cfg is not None
                and _config_supports_pdf_fast_path(matched_cfg)
                and has_pdf_inspector()
                and _looks_like_pdf_url(url)
            )
            if can_fast_path:
                page_timeout = getattr(matched_cfg, "page_timeout", None)
                pdf_result, archive_entry = await _await_before_deadline(
                    _try_fetch_pdf_result(
                        redis,
                        config,
                        url,
                        deadline=deadline_at,
                        timeout_seconds=(page_timeout / 1000.0 if page_timeout else None),
                        include_html=True,
                    ),
                    deadline_at,
                )
            else:
                pdf_result, archive_entry = None, None
            if pdf_result is not None:
                pdf_results_by_index[idx] = pdf_result
            else:
                if archive_entry is not None:
                    prefetched_archive[url] = archive_entry
                remaining_indices.append(idx)
                remaining_urls.append(url)

        hooks_status = {}
        browser_results: List[Any] = []
        if remaining_urls:
            missing_archive_urls = [u for u in remaining_urls if u not in prefetched_archive]
            responses = dict(prefetched_archive)
            if missing_archive_urls:
                responses.update(
                    await _await_before_deadline(
                        prefetch_archive(redis, config, missing_archive_urls), deadline_at
                    )
                )
            # Keep the full matcher list intact; never index matcher configs by URL position.
            remaining_config = effective_config

            from crawler_pool import get_crawler

            if responses:
                if hooks_config:
                    hooks_status = {"status": "success", "attached": list(hooks)}
                browser_results = await _await_before_deadline(collect_results(grouped_results(
                    remaining_urls, loaded_browser_config, remaining_config, responses, hooks,
                    lambda: _memory_dispatcher(config),
                )), deadline_at)
            else:
                if hooks_config:
                    crawler = await _await_before_deadline(
                        _new_hook_crawler(loaded_browser_config), deadline_at
                    )
                    hooks_status = _attach_declarative_hooks(crawler, hooks)
                    logger.info(f"Hooks attachment status: {hooks_status['status']}")
                else:
                    crawler = await _await_before_deadline(
                        get_crawler(loaded_browser_config), deadline_at
                    )
                dispatcher = _memory_dispatcher(config)
                use_arun_many = isinstance(remaining_config, list) or len(remaining_urls) > 1
                func = getattr(crawler, "arun_many" if use_arun_many else "arun")
                partial_func = partial(
                    func,
                    remaining_urls if use_arun_many else remaining_urls[0],
                    config=remaining_config,
                    dispatcher=dispatcher,
                )
                browser_results = await _await_before_deadline(partial_func(), deadline_at)

            # A single arun call returns a container of CrawlResult instances.
            if isinstance(browser_results, CrawlResultContainer):
                browser_results = list(browser_results)
            elif not isinstance(browser_results, list):
                browser_results = [browser_results]

        if pdf_results_by_index:
            merged: List[Any] = [None] * len(urls)
            for idx, pdf_res in pdf_results_by_index.items():
                merged[idx] = pdf_res
            for idx, browser_res in zip(remaining_indices, browser_results):
                merged[idx] = browser_res
            results = [item for item in merged if item is not None]
        else:
            results = browser_results

        end_mem_mb = _get_memory_mb() # <--- Get memory after
        end_time = time.time()
        
        if start_mem_mb is not None and end_mem_mb is not None:
            mem_delta_mb = end_mem_mb - start_mem_mb # <--- Calculate delta
            peak_mem_mb = max(peak_mem_mb if peak_mem_mb else 0, end_mem_mb) # <--- Get peak memory
        logger.info(f"Memory usage: Start: {start_mem_mb} MB, End: {end_mem_mb} MB, Delta: {mem_delta_mb} MB, Peak: {peak_mem_mb} MB")

        # Process results to handle PDF bytes
        processed_results = []
        any_url_succeeded = False
        first_error = None
        first_crash_telemetry = None
        first_crash_correlation_id = None
        first_failure_telemetry = None
        first_failure_correlation_id = None
        robots_refusal = None
        for idx, result in enumerate(results):
            try:
                result_dict: Dict[str, Any]
                if len(urls) == 1 and isinstance(result, CrawlResult) and result.robots_policy_refused:
                    robots_refusal = result
                crash_telemetry = getattr(result, "renderer_crash_telemetry", None)
                failure_telemetry = getattr(result, "failure_telemetry", None)
                # Check if result has model_dump method (is a proper CrawlResult)
                if hasattr(result, 'model_dump'):
                    result_dict = await asyncio.to_thread(result.model_dump)
                elif isinstance(result, dict):
                    result_dict = dict(result)
                else:
                    # Handle unexpected result type. Neither the class name nor
                    # the object's repr (which carries its address) belongs in a
                    # client body; both stay in the log behind the id below.
                    result_dict = {
                        "url": "unknown",
                        "success": False,
                        "error_message": correlated_error(
                            "Crawl failed", f"unexpected result type: {type(result)!r}"
                        ),
                    }

                # if fit_html is not a string, set it to None to avoid serialization errors
                if "fit_html" in result_dict and not (result_dict["fit_html"] is None or isinstance(result_dict["fit_html"], str)):
                    result_dict["fit_html"] = None

                # If PDF exists, encode it to base64
                pdf = result_dict.get('pdf')
                if isinstance(pdf, bytes):
                    result_dict['pdf'] = b64encode(pdf).decode('utf-8')

                # Sanitize before projection so a caller-requested
                # error_message field carries the client-safe text.
                raw_error_message = result_dict.get("error_message")
                if raw_error_message:
                    sanitized_error = public_crawl_error(
                        raw_error_message,
                        result_dict.get("url"),
                        crash_telemetry=crash_telemetry,
                        failure_telemetry=failure_telemetry,
                    )
                    result_dict["error_message"] = sanitized_error
                    if first_failure_correlation_id is None:
                        first_failure_correlation_id = getattr(sanitized_error, "correlation_id", None)
                    if crash_telemetry and first_crash_telemetry is None:
                        first_crash_telemetry = crash_telemetry
                        first_crash_correlation_id = getattr(sanitized_error, "correlation_id", None)
                elif crash_telemetry and first_crash_telemetry is None:
                    first_crash_telemetry = crash_telemetry
                if not result_dict.get("success") and first_failure_telemetry is None:
                    first_failure_telemetry = resolve_failure_telemetry(
                        raw_message=raw_error_message or getattr(result, "error_message", None),
                        status_code=result_dict.get("status_code") or 502,
                        url=result_dict.get("url"),
                        redirected_url=result_dict.get("redirected_url"),
                        failure_telemetry=failure_telemetry,
                        crash_telemetry=crash_telemetry,
                    )
                # Read the per-URL verdict before projection: result_fields may
                # omit "success", and the caller-visible aggregate below must
                # not depend on what the caller asked to see.
                any_url_succeeded = any_url_succeeded or bool(result_dict.get("success"))
                if not result_dict.get("success") and first_error is None:
                    first_error = result_dict.get("error_message") or "Crawl failed"

                if _is_screenshot_only_payload(
                    _resolve_result_config(effective_config, result_dict.get("url"), idx)
                ):
                    _strip_screenshot_only_payload(result_dict)

                if result_fields:
                    result_dict = _project_crawl_result(result_dict, result_fields)

                processed_results.append(result_dict)
            except Exception as e:
                error = correlated_error("Crawl failed", f"result serialization failed: {e}")
                if first_error is None:
                    first_error = error
                processed_results.append({
                    "url": "unknown",
                    "success": False,
                    "error_message": error,
                })

        if not any_url_succeeded and processed_results:
            # The /crawl route reads this field for its 502 detail. On total
            # failure it is envelope metadata, even when payload fields are
            # projected; jobs still receive the same unsuccessful response.
            processed_results[0]["error_message"] = first_error or "Crawl failed"

        response = {
            # Whether the crawl produced anything usable. Callers that project
            # result fields away still get an authoritative verdict here, and
            # /crawl/job stores it as the job's terminal state.
            "success": any_url_succeeded,
            "results": processed_results,
            "server_processing_time_s": end_time - start_time,
            "server_memory_delta_mb": mem_delta_mb,
            "server_peak_memory_mb": peak_mem_mb
        }

        # Track request completion. The handler owns the verdict: an
        # all-failed crawl is the caller's 502 (server.py /crawl) or a failed
        # job (crawl_job_worker), so recording it as success/200 here counted
        # every upstream failure as a success in /monitor (issue #18).
        try:
            from monitor import get_monitor
            await get_monitor().track_request_end(
                request_id,
                success=any_url_succeeded,
                error=None if any_url_succeeded else first_error or "Crawl failed",
                pool_hit=True,
                status_code=(
                    robots_refusal.status_code
                    if robots_refusal is not None and robots_refusal.status_code is not None
                    else 200 if any_url_succeeded else status.HTTP_502_BAD_GATEWAY
                ),
            )
        except Exception:
            pass

        # Add hooks information if hooks were used
        if hooks_config:
            response["hooks"] = hooks_status

        if (
            first_crash_telemetry is not None
            or robots_refusal is not None
            or first_failure_telemetry is not None
        ):
            return CrawlResponse(
                response,
                crash_telemetry=first_crash_telemetry,
                correlation_id=first_crash_correlation_id or first_failure_correlation_id,
                robots_refusal=robots_refusal,
                failure_telemetry=first_failure_telemetry,
            )
        return response

    except (UntrustedConfigError, HookValidationError) as e:
        # An untrusted request body tried to set a forbidden power-field,
        # construct a disallowed type, or specify an invalid hook. Client
        # error; the finally below records it on the monitor.
        raise HTTPException(status_code=400, detail=f"Rejected request: {e}")

    except asyncio.TimeoutError as error:
        # Per-crawl wall-clock deadline exceeded.
        timeout_exc = HTTPException(status_code=504, detail="Crawl exceeded the time limit")
        timeout_ft = getattr(error, "failure_telemetry", None)
        timeout_exc.failure_telemetry = (  # type: ignore[attr-defined]
            dict(timeout_ft)
            if isinstance(timeout_ft, dict)
            else {"reason": "page_timeout", "hop": "target", "phase": "navigation"}
        )
        raise timeout_exc

    except (HTTPException, TargetResolutionUnavailable):
        # Deliberate status (e.g. 400 SSRF "URL blocked") must pass through
        # rather than be genericized to 500 by the handler below.
        raise

    except Exception as e:
        logger.error(f"Crawl error: {str(e)}", exc_info=True)

        # /monitor/requests, /monitor/logs/errors and /monitor/ws return this
        # verbatim to any data-scope principal, so it cannot be str(e).
        monitor_error = correlated_error("Crawl failed", e, f"crawl request={request_id}")

        # Track request error
        try:
            from monitor import get_monitor
            await get_monitor().track_request_end(
                request_id, success=False, error=monitor_error, status_code=500
            )
        except Exception:
            pass

        # Measure memory even on error if possible
        end_mem_mb_error = _get_memory_mb()
        if start_mem_mb is not None and end_mem_mb_error is not None:
            mem_delta_mb = end_mem_mb_error - start_mem_mb

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=json.dumps({ # Send structured error
                "error": str(e),
                "server_memory_delta_mb": mem_delta_mb,
                "server_peak_memory_mb": max(peak_mem_mb if peak_mem_mb else 0, end_mem_mb_error or 0)
            })
        )
    finally:
        await _close_aborted_request(request_id, sys.exc_info()[1])
        await _dispose_crawler(crawler)

def stream_deadline(config: dict) -> float | None:
    seconds = wall_clock_seconds(config)
    return asyncio.get_running_loop().time() + seconds if seconds > 0 else None


async def handle_stream_crawl_request(
    urls: List[str],
    browser_config: dict,
    crawler_config: dict,
    config: dict,
    hooks_config: Optional[dict] = None,
    crawler_configs: Optional[List[dict]] = None,
    redis=None,
    *, preview_deadline_at: float | None = None,
) -> Tuple[Optional[AsyncWebCrawler], AsyncGenerator, Optional[Dict], str]:
    """Handle streaming crawl requests with optional hooks."""
    hooks_info = None

    deadline_at = stream_deadline(config) if preview_deadline_at is None else preview_deadline_at
    # The entry stays active until stream_results closes it (issue #78); only
    # a setup failure below closes it here.
    request_id = await _track_request_start("/crawl/stream", urls, browser_config)
    try:
        # SSRF guard: validate every seed URL's destination before fetching,
        # mirroring handle_crawl_request. The streaming path previously skipped
        # this, leaving /crawl/stream (and /crawl with stream=true) unguarded.
        urls = await _await_before_deadline(_normalize_and_validate_seeds(urls), preview_deadline_at)
        loaded_browser_config = BrowserConfig.load(
            with_server_browser_defaults(browser_config, config),
            provenance=Provenance.UNTRUSTED,
        )
        _apply_server_browser_policy(loaded_browser_config, config)
        # browser_config.verbose = True # Set to False or remove for production stress testing
        loaded_browser_config.verbose = False
        from egress_broker import enforce_egress
        enforce_egress(loaded_browser_config)
        loaded_crawler_config = CrawlerRunConfig.load(
            crawler_config,
            provenance=Provenance.UNTRUSTED,
        )
        apply_server_crawler_defaults(
            loaded_crawler_config,
            crawler_config,
            config,
        )
        from governor import clamp_deep_crawl
        clamp_deep_crawl(loaded_crawler_config)
        loaded_crawler_config.scraping_strategy = LXMLWebScrapingStrategy()
        loaded_crawler_config.stream = True

        # Deep crawl streaming supports exactly one start URL
        if loaded_crawler_config.deep_crawl_strategy is not None and len(urls) != 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "Deep crawling with stream currently supports exactly one URL per request. "
                    f"Received {len(urls)} URLs."
                ),
            )

        # Every request input must validate before a reservation is spent:
        # per-URL crawler overrides and declarative hook specs both reject
        # with 400, so they are loaded ahead of the archive materialization.
        if (
            crawler_configs
            and len(urls) > 1
            and loaded_crawler_config.deep_crawl_strategy is None
        ):
            # Match the shared streaming config's policy for every URL.
            effective_config = [
                CrawlerRunConfig.load(cc, provenance=Provenance.UNTRUSTED)
                for cc in crawler_configs
            ]
            for cfg, request_config in zip(effective_config, crawler_configs):
                apply_server_crawler_defaults(cfg, request_config, config)
                clamp_deep_crawl(cfg)
                cfg.scraping_strategy = LXMLWebScrapingStrategy()
                cfg.stream = True
        else:
            effective_config = loaded_crawler_config

        # Build hooks and prefetch under the same request deadline, before
        # either archive or ordinary dispatch acquires a browser.
        hooks = build_declarative_hooks(
            hooks_config.get("hooks", []) or []
        ) if hooks_config else {}
        responses = await _await_before_deadline(
            prefetch_archive(redis, config, urls), deadline_at
        )
        if responses:
            if hooks_config:
                hooks_info = {"status": {"status": "success", "attached": list(hooks)}}
            results_gen = grouped_results(
                urls, loaded_browser_config, effective_config, responses, hooks,
                lambda: _memory_dispatcher(config),
            )
            if deadline_at is not None:
                results_gen = _stream_before_deadline(results_gen, deadline_at)
            return None, results_gen, hooks_info, request_id

        if hooks_config:
            hooks_info = {"status": {"status": "success", "attached": list(hooks)}}

        async def owned_results():
            from crawler_pool import get_crawler

            crawler = None
            dispatcher = _memory_dispatcher(config)
            try:
                # Nothing is acquired until the response iterator is started.
                crawler = await _await_before_deadline(
                    _new_hook_crawler(loaded_browser_config) if hooks_config
                    else get_crawler(loaded_browser_config),
                    deadline_at,
                )
                if hooks_config:
                    _attach_declarative_hooks(crawler, hooks)

                # Deep crawl with a single URL uses arun(), mirroring the
                # library's streaming behavior; several URLs go through arun_many.
                if loaded_crawler_config.deep_crawl_strategy is not None and len(urls) == 1:
                    results = await _await_before_deadline(
                        crawler.arun(urls[0], config=loaded_crawler_config), deadline_at,
                    )
                else:
                    results = await _await_before_deadline(
                        crawler.arun_many(
                            urls=urls, config=effective_config, dispatcher=dispatcher,
                        ), deadline_at,
                    )
                async with aclosing(results):
                    async for result in results:
                        yield result
            except (UntrustedConfigError, HookValidationError) as error:
                raise HTTPException(400, detail=f"Rejected request: {error}")
            finally:
                try:
                    await dispatcher.aclose()
                finally:
                    await _dispose_crawler(crawler)

        results_gen = owned_results()
        if deadline_at is not None:
            results_gen = _stream_before_deadline(results_gen, deadline_at)
        return None, results_gen, hooks_info, request_id

    except (UntrustedConfigError, HookValidationError) as e:
        raise HTTPException(status_code=400, detail=f"Rejected request: {e}")

    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Crawl exceeded the time limit")

    except (HTTPException, TargetResolutionUnavailable):
        # Deliberate status (e.g. 400 SSRF "URL blocked") must pass through
        # rather than be genericized to 500 by the handler below.
        raise

    except Exception as e:
        logger.error(f"Stream crawl error: {str(e)}", exc_info=True)
        # Raising HTTPException here will prevent streaming response
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )
    finally:
        pending = sys.exc_info()[1]
        if pending is not None:
            await _close_aborted_request(request_id, pending)
        
async def handle_crawl_job(
    redis,
    urls: List[str],
    browser_config: Dict,
    crawler_config: Dict,
    config: Dict,
    result_fields: Optional[List[str]] = None,
    webhook_config: Optional[Dict] = None,
    owner: Optional[str] = None,
    trace_id: Optional[str] = None,
) -> Dict:
    """Persist a crawl request for the supervised Redis Stream workers.

    The durable queue owns both backlog capacity and per-principal fairness; the
    owner is persisted with the task so polling authorization remains valid after
    the API process or worker restarts.
    """
    try:
        if webhook_config:
            try:
                await asyncio.to_thread(validate_webhook_url, str(webhook_config["webhook_url"]))
            except ValueError as error:
                raise HTTPException(status_code=400, detail=str(error)) from error
        task_id = await CrawlJobQueue(redis, config).enqueue(
            urls=urls,
            browser_config=browser_config,
            crawler_config=crawler_config,
            result_fields=result_fields,
            webhook_config=webhook_config,
            owner=owner,
            trace_id=trace_id,
        )
    except TargetResolutionUnavailable:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Crawl job not queued: temporary URL resolution failure",
            headers={"Retry-After": "30"},
        ) from None
    except CrawlJobPayloadRejected as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
    except CrawlJobPrincipalQuotaExceeded as error:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(error)) from error
    except CrawlJobQueueFull as error:
        # Both refusals share the queue-full detail the back-end retries on.
        logger.warning("crawl job refused: %s", type(error).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error),
            headers={"Retry-After": "30"},
        ) from error
    return {"task_id": task_id}
