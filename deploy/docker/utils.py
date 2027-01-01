import asyncio
import json
import logging
import os
import re
import uuid
import zlib
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from datetime import datetime
from enum import Enum
from math import ceil, isfinite
from pathlib import Path
from typing import Any, Dict, Optional, assert_never

import dns.resolver
import yaml
from error_reporting import (
    init_error_reporting,
    renderer_crash_sentry_scope,
    sanitize_renderer_crash_telemetry,
)
from fastapi import HTTPException, Request
from redis.exceptions import OutOfMemoryError as RedisOutOfMemoryError, RedisError

from crawl4ai.utils import RobotsPolicyRefusal
from egress_broker import (
    DESTINATION_REFUSED,
    TargetResolutionUnavailable,
    TargetUnresolvable,
)
from egress_proxy import tunnel_failure_code, tunnel_failure_telemetry


class TaskStatus(str, Enum):
    PROCESSING = "processing"
    FAILED = "failed"
    COMPLETED = "completed"


class ResultEncoding(str, Enum):
    # Deploy these readers everywhere before enabling compressed writers.
    IDENTITY = "identity"
    ZLIB = "zlib"


MAX_SERIALIZED_RESULT_BYTES = 16 * 1024 * 1024
MAX_STORED_RESULT_BYTES = 4 * 1024 * 1024


class ResultTooLarge(ValueError):
    """A result exceeded its serialized or stored byte budget."""

    def __init__(
        self, dimension: str, actual: int, limit: int, *,
        serialized_bytes: int | None = None, compressed_bytes: int | None = None,
    ):
        self.dimension = dimension
        self.actual = actual
        self.limit = limit
        self.serialized_bytes = serialized_bytes
        self.compressed_bytes = compressed_bytes
        super().__init__(f"result {dimension} {actual} exceeds limit {limit}")

    def log_fields(self) -> str:
        return (
            f"serialized_bytes={self.serialized_bytes} compressed_bytes={self.compressed_bytes} "
            f"limit_dimension={self.dimension} limit_bytes={self.limit}"
        )


def encode_task_result(
    result: Any,
    encoding: ResultEncoding,
    *,
    max_serialized_bytes: int = MAX_SERIALIZED_RESULT_BYTES,
    max_stored_bytes: int = MAX_STORED_RESULT_BYTES,
) -> str | bytes:
    """Serialize task results at the hash-format owner."""
    serialized = json.dumps(result)
    serialized_bytes = serialized.encode("utf-8")
    serialized_size = len(serialized_bytes)
    if serialized_size > max_serialized_bytes:
        compressed_size = None
        if encoding is ResultEncoding.ZLIB:
            # Count the rejected stream without retaining an oversized compressed copy.
            compressor = zlib.compressobj(level=6)
            chunk_size = 64 * 1024
            view = memoryview(serialized_bytes)
            compressed_size = sum(
                len(compressor.compress(view[offset:offset + chunk_size]))
                for offset in range(0, serialized_size, chunk_size)
            ) + len(compressor.flush())
        raise ResultTooLarge(
            "serialized_bytes", serialized_size, max_serialized_bytes,
            serialized_bytes=serialized_size, compressed_bytes=compressed_size,
        )
    match encoding:
        case ResultEncoding.IDENTITY:
            stored = serialized
            stored_size = serialized_size
        case ResultEncoding.ZLIB:
            stored = zlib.compress(serialized_bytes, level=6)
            stored_size = len(stored)
        case _:
            assert_never(encoding)
    if stored_size > max_stored_bytes:
        raise ResultTooLarge(
            "stored_bytes", stored_size, max_stored_bytes, serialized_bytes=serialized_size,
            compressed_bytes=stored_size if encoding is ResultEncoding.ZLIB else None,
        )
    return stored


# A pasted-in file worth dropping from an oversized result; smaller icons stay.
MIN_OMITTED_INLINE_PAYLOAD_CHARS = 4096
# Percent escapes count only where they spell a base64 character, so encoded markup is never taken.
# Possessive repeats never give characters back, so one pass reads a payload of any size.
_INLINE_PAYLOAD = re.compile(
    r"(?<![\w.+-])((?i:data:[\w.+/-]{0,100}(?:;[\w.+=-]{1,100}){0,4};base64,))"
    r"((?:[A-Za-z0-9+/=_-]++|%2[BbFf]|%3[Dd])++)"
)


def _without_large_payload(match: re.Match[str]) -> str:
    return match[1] if len(match[2]) >= MIN_OMITTED_INLINE_PAYLOAD_CHARS else match[0]


def omit_inline_payloads(value: Any) -> Any:
    """Copy a result without the large base64 files that pages paste into their own markup.

    The `data:` prefix stays, so a reader still sees that an image or font was there.
    """
    match value:
        case str():
            return _INLINE_PAYLOAD.sub(_without_large_payload, value)
        case dict():
            return {key: omit_inline_payloads(item) for key, item in value.items()}
        case list() | tuple():
            return [omit_inline_payloads(item) for item in value]
        case _:
            return value


def encode_page_result(result: Any, **limits: int) -> tuple[str | bytes, ResultTooLarge | None]:
    """Encode a job result; one over budget is kept without its pasted-in files when that fits.

    Returns the budget error it worked around, or raises it when the page itself is too large.
    """
    try:
        return encode_task_result(result, ResultEncoding.ZLIB, **limits), None
    except ResultTooLarge as oversized:
        # The traceback's frames hold both oversized copies; release them before encoding again.
        oversized.__traceback__ = None
        reduced = omit_inline_payloads(result)
        if reduced == result:
            raise
        return encode_task_result(reduced, ResultEncoding.ZLIB, **limits), oversized


def decode_task_result(
    task: dict,
    task_id: str,
    *,
    max_serialized_bytes: int = MAX_SERIALIZED_RESULT_BYTES,
) -> Any:
    """Missing markers are legacy JSON; unknown markers must never be guessed."""
    if max_serialized_bytes < 0:
        raise ValueError("max_serialized_bytes must be nonnegative")
    marker = task.get("result_encoding", ResultEncoding.IDENTITY.value)
    try:
        if isinstance(marker, bytes):
            marker = marker.decode("utf-8")
        encoding = ResultEncoding(marker)
    except (UnicodeError, ValueError) as error:
        raise ValueError(f"task {task_id}: unknown result_encoding {marker!r}") from error
    result = task.get("result")
    if not result:
        return None
    match encoding:
        case ResultEncoding.IDENTITY:
            serialized_size = len(result.encode("utf-8") if isinstance(result, str) else result)
            if serialized_size > max_serialized_bytes:
                raise ResultTooLarge("serialized_bytes", serialized_size, max_serialized_bytes)
            return json.loads(result)
        case ResultEncoding.ZLIB:
            decompressor = zlib.decompressobj()
            # The extra byte detects overflow without expanding the entire result.
            serialized = decompressor.decompress(result, max_serialized_bytes + 1)
            if len(serialized) > max_serialized_bytes:
                raise ResultTooLarge("serialized_bytes", len(serialized), max_serialized_bytes)
            if not decompressor.eof:
                raise zlib.error("incomplete or truncated result stream")
            return json.loads(serialized.decode("utf-8"))
        case _:
            assert_never(encoding)


class FilterType(str, Enum):
    RAW = "raw"
    FIT = "fit"
    BM25 = "bm25"
    LLM = "llm"

DEFAULT_CONFIG = {
    "app": {
        "title": "Crawl4AI API",
        "version": "1.0.0",
        "host": "0.0.0.0",
        "port": 11235,
        "reload": False,
        "workers": 1,
        "timeout_keep_alive": 300,
    },
    "llm": {
        "provider": "openai/gpt-4o-mini",
    },
    "redis": {
        "host": "localhost",
        "port": 6379,
        "db": 0,
        "password": "",
        "task_ttl_seconds": 3600,
        "ssl": False,
    },
    "crawl_jobs": {
        "protocol_version": 3,
        "stream": "crawl-jobs",
        "group": "crawl-workers",
        "lease_seconds": 20,
        "heartbeat_seconds": 5,
        "read_block_ms": 1000,
        "max_attempts": 3,
        "max_pending_jobs": 1000,
        "max_attempt_seconds": 600,
        "max_payload_bytes": 262144,
        "redis_headroom_bytes": 100663296,
        "consumer_reap_batch": 100,
    },
    "rate_limiting": {
        "enabled": True,
        "default_limit": "1000/minute",
        "trusted_proxies": [],
        "storage_uri": "memory://",
    },
    "security": {
        "enabled": False,
        "jwt_enabled": False,
        "api_token": "",
        "https_redirect": False,
        "trusted_hosts": ["*"],
        "headers": {
            "x_content_type_options": "nosniff",
            "x_frame_options": "DENY",
            "content_security_policy": "default-src 'self'",
            "strict_transport_security": "max-age=63072000; includeSubDomains",
        },
    },
    "crawler": {
        "base_config": {"delay_before_return_html": 1.0},
        "memory_threshold_percent": 95.0,
        "rate_limiter": {"enabled": True, "base_delay": [1.0, 2.0]},
        "timeouts": {"stream_init": 30.0, "batch_process": 300.0},
        "pool": {
            "max_pages": 40,
            "idle_ttl_sec": 300,
            "replica_max_pages": 8,
            "request_max_pages": 4,
            "admission_wait_seconds": 25.0,
            "worker_admission_wait_seconds": 300.0,
        },
        "browser": {
            "kwargs": {"headless": True, "text_mode": True, "avoid_ads": True},
            "screenshot_kwargs": {"text_mode": False},
            "extra_args": [
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--disable-gpu",
                "--disable-software-rasterizer",
                "--allow-insecure-localhost",
                "--ignore-certificate-errors",
            ],
        },
    },
    "logging": {
        "level": "INFO",
        "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    },
    "observability": {
        "prometheus": {"enabled": True, "endpoint": "/metrics"},
        "health_check": {"endpoint": "/health", "liveness_endpoint": "/health/live"},
    },
    "webhooks": {
        "enabled": True,
        "default_url": None,
        "data_in_payload": False,
        "retry": {
            "max_attempts": 5,
            "initial_delay_ms": 1000,
            "max_delay_ms": 32000,
            "timeout_ms": 30000,
        },
        "headers": {"User-Agent": "Crawl4AI-Webhook/1.0"},
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base. Override values take precedence."""
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


@dataclass(frozen=True)
class PoolAdmissionSettings:
    replica_max_pages: int = 8
    request_max_pages: int = 4
    admission_wait_seconds: float = 25.0
    worker_admission_wait_seconds: float = 300.0

    @classmethod
    def from_config(cls, config: dict) -> "PoolAdmissionSettings":
        configured = config.get("crawler", {}).get("pool", {})
        pages = {}
        for name in ("replica_max_pages", "request_max_pages"):
            count = configured.get(name, getattr(cls, name))
            if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                raise ValueError(f"crawler.pool.{name} must be a positive integer")
            pages[name] = count
        waits = {}
        for name in ("admission_wait_seconds", "worker_admission_wait_seconds"):
            wait = configured.get(name, getattr(cls, name))
            if (
                isinstance(wait, bool)
                or not isinstance(wait, (int, float))
                or not isfinite(wait)
                or wait < 0
            ):
                raise ValueError(f"crawler.pool.{name} must be a finite nonnegative number")
            waits[name] = float(wait)
        return cls(**pages, **waits)


@dataclass(frozen=True)
class BrowserWatchdogSettings:
    interval_seconds: float = 1.0
    renderer_cpu_sample_seconds: float = 5.0
    renderer_cpu_cores: float = 0.9
    renderer_cpu_seconds: float = 65.0
    renderer_rss_mb: int = 1152
    browser_rss_mb: int = 600
    browser_rss_kill_mb: int = 2048
    browser_probe_timeout_seconds: float = 5.0
    consecutive_failure_limit: int = 3
    renderer_crash_limit: int = 2

    @classmethod
    def from_config(cls, config: dict) -> "BrowserWatchdogSettings":
        configured = config.get("crawler", {}).get("pool", {}).get("watchdog", {})
        values: dict[str, int | float] = {}
        for field in fields(cls):
            value = configured.get(field.name, field.default)
            expected = int if field.type is int else (int, float)
            if (
                isinstance(value, bool)
                or not isinstance(value, expected)
                or not isfinite(value)
                or value <= 0
            ):
                kind = "integer" if expected is int else "number"
                raise ValueError(
                    f"crawler.pool.watchdog.{field.name} must be a positive {kind}"
                )
            values[field.name] = value
        return cls(
            interval_seconds=float(values["interval_seconds"]),
            renderer_cpu_sample_seconds=float(values["renderer_cpu_sample_seconds"]),
            renderer_cpu_cores=float(values["renderer_cpu_cores"]),
            renderer_cpu_seconds=float(values["renderer_cpu_seconds"]),
            renderer_rss_mb=int(values["renderer_rss_mb"]),
            browser_rss_mb=int(values["browser_rss_mb"]),
            browser_rss_kill_mb=int(values["browser_rss_kill_mb"]),
            browser_probe_timeout_seconds=float(values["browser_probe_timeout_seconds"]),
            consecutive_failure_limit=int(values["consecutive_failure_limit"]),
            renderer_crash_limit=int(values["renderer_crash_limit"]),
        )


@dataclass(frozen=True)
class CrawlResourceSettings:
    max_iframes: int = 20
    page_termination_timeout: float = 5.0

    @classmethod
    def from_config(cls, config: dict) -> "CrawlResourceSettings":
        configured = config.get("crawler", {}).get("base_config", {})
        max_iframes = configured.get("max_iframes", cls.max_iframes)
        if (
            isinstance(max_iframes, bool)
            or not isinstance(max_iframes, int)
            or max_iframes <= 0
        ):
            raise ValueError("crawler.base_config.max_iframes must be a positive integer")
        timeout = configured.get("page_termination_timeout", cls.page_termination_timeout)
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError(
                "crawler.base_config.page_termination_timeout must be a positive number"
            )
        return cls(max_iframes=max_iframes, page_termination_timeout=timeout)


def load_config() -> Dict:
    """Load and return application configuration with environment variable overrides."""
    config_path = Path(__file__).parent / "config.yml"
    with open(config_path, "r") as config_file:
        user_config = yaml.safe_load(config_file) or {}

    # Deep-merge user config on top of defaults so missing keys get safe values
    config = _deep_merge(DEFAULT_CONFIG, user_config)

    for section in DEFAULT_CONFIG:
        if section not in user_config:
            logging.warning(
                f"Config section '{section}' missing from config.yml, using defaults"
            )
    
    # Override LLM provider from environment if set
    llm_provider = os.environ.get("LLM_PROVIDER")
    if llm_provider:
        config["llm"]["provider"] = llm_provider
        logging.info(f"LLM provider overridden from environment: {llm_provider}")
    
    # Also support direct API key from environment if the provider-specific key isn't set
    llm_api_key = os.environ.get("LLM_API_KEY")
    if llm_api_key and "api_key" not in config["llm"]:
        config["llm"]["api_key"] = llm_api_key
        logging.info("LLM API key loaded from LLM_API_KEY environment variable")

    # Override Redis task TTL from environment if set
    redis_task_ttl = os.environ.get("REDIS_TASK_TTL")
    if redis_task_ttl:
        try:
            config["redis"]["task_ttl_seconds"] = int(redis_task_ttl)
            logging.info(f"Redis task TTL overridden from REDIS_TASK_TTL: {redis_task_ttl}s")
        except ValueError:
            logging.warning(f"Invalid REDIS_TASK_TTL value: {redis_task_ttl}, using default")

    return config


def get_browser_extra_args(config: Dict) -> list[str]:
    """Resolve operator Chromium flags against the sandbox opt-in."""
    configured_args = config["crawler"]["browser"].get("extra_args", [])
    if os.environ.get("CRAWL4AI_CHROMIUM_SANDBOX", "false").lower() == "true":
        return [arg for arg in configured_args if arg != "--no-sandbox"]
    return list(configured_args)


class CRLFSafeFilter(logging.Filter):
    """Strip CR/LF/control chars from log records (log-injection / forging).

    A crawl URL or error reflected into a log line could otherwise inject
    newlines and forge additional log entries.
    """

    _BAD = {ord(c): None for c in "\r\n"} | {i: None for i in range(0, 32) if i not in (9,)}

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
            cleaned = msg.translate(self._BAD)
            if cleaned != msg:
                record.msg = cleaned
                record.args = ()
        except Exception:
            pass
        return True


def setup_logging(config: Dict) -> None:
    """Configure application logging with CRLF-safe records."""
    logging.basicConfig(
        level=config["logging"]["level"],
        format=config["logging"]["format"]
    )
    # Configuration loading may have already installed the default WARNING handler.
    logging.getLogger().setLevel(config["logging"]["level"])
    crlf = CRLFSafeFilter()
    for handler in logging.getLogger().handlers:
        handler.addFilter(crlf)
    init_error_reporting()

def get_base_url(request: Request) -> str:
    """Get base URL including scheme and host."""
    return f"{request.url.scheme}://{request.url.netloc}"


def is_task_id(value: str) -> bool:
    """Check if the value matches task ID pattern."""
    return value.startswith("llm_") and "_" in value

logger = logging.getLogger(__name__)

_INTERNAL_ERROR_MARKERS = ("Unexpected error in", "Code context", "Traceback", 'File "', ".py")
# The markers above only recognize the library's unexpected_error_message shape. Its
# dispatcher reports a bare str(e) instead (crawl4ai/async_dispatcher.py:357
# and :769), so a path-bearing OSError carries no marker at all. Match any
# absolute container path directly, after removing the crawled URL — a URL
# legitimately has path segments, but whatever is left should not. A fixed
# prefix allowlist would miss operator overrides of standard env vars (e.g.
# PLAYWRIGHT_BROWSERS_PATH=/data/..., TMPDIR=/mnt/...) under unlisted
# top-level dirs, leaking them to the client, so any /word/ segment is matched.
# Directory names may begin with an uppercase letter or a digit too (e.g.
# /DATA/..., /123/...), so all three are accepted; the URL is stripped first
# to keep URL path segments from being mistaken for a container path.
_CONTAINER_PATH = re.compile(r"/(?:[^/\s][^/\s]*)/(?:\S)")
_URL = re.compile(r"\b[a-z][a-z0-9+.-]*://\S+", re.IGNORECASE)
# Chromium's navigation error code. A withheld message keeps it because it is the
# one fact a client needs to tell a target-side fault from a transient one. Only
# Playwright's own goto error line counts: the call log echoes the crawled URL.
_NAVIGATION_ERROR_CODE = re.compile(r"Page\.goto: (net::ERR_[A-Z0-9_]{1,64})(?: at (\S+))?")
_TUNNEL_CONNECTION_FAILED = "net::ERR_TUNNEL_CONNECTION_FAILED"
# Playwright's own goto deadline line. A withheld timeout keeps it for the same
# reason as a Chromium code: without it a client cannot tell a page that never
# answered from an unexplained server fault.
_NAVIGATION_TIMEOUT = re.compile(r"Page\.goto: (Timeout \d{1,9}ms exceeded)")
# The whole-page budget the caller set (page_timeout). The target spent it; the
# withheld private text names the browser step it was spent in.
# "All proxies failed: " is the same failure reported by the max_retries path.
_PAGE_TIMEOUT = re.compile(r"(?:Error|All proxies failed): (Page timeout after \d{1,9}ms)")
# The pool drained the browser under this page: a deliberate rejection of the
# page, not a renderer fault.
_RESOURCE_REJECTION = re.compile(
    r"(?:Error|All proxies failed): (Target closed: browser drained by the resource watchdog)"
)
_RENDERER_RESOURCE_OUTCOME = re.compile(
    r"(?:renderer_memory_limit: rss_bytes=\d+ rss_limit_bytes=\d+"
    r"|renderer_cpu_limit: cpu_cores=\d+(?:\.\d+)? cpu_limit_cores=\d+(?:\.\d+)?)"
)


_TRACEPARENT = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}$")


def trace_id_from_traceparent(traceparent: Optional[str]) -> Optional[str]:
    """The W3C trace id of a valid traceparent header, safe to log."""
    match = _TRACEPARENT.fullmatch(traceparent or "")
    if match and match.group(1) != "0" * 32 and match.group(2) != "0" * 16:
        return match.group(1)
    return None


class DestinationRefused(ValueError):
    """The egress policy refuses the destination itself (not a dead target)."""


class DestinationRefusedError(HTTPException):
    """HTTP 400 whose body carries ``code: "destination_refused"`` so callers stop."""

    code = DESTINATION_REFUSED

    def __init__(self, detail: str = "URL blocked"):
        super().__init__(status_code=400, detail=detail)


def public_error_detail(
    error_message: Optional[str],
    *,
    failing_url: Optional[str] = None,
) -> str:
    """Client-safe form of a failed CrawlResult's error_message.

    The library's catch-all error_message (unexpected_error_message) embeds container
    file paths, source snippets and raw exception text; those must never reach
    a client, so only its bare Chromium `net::ERR_*` code or Playwright goto
    timeout survives. Upstream-failure messages (anti-bot, navigation refusal,
    DNS, timeouts) pass through, capped.
    """
    message = (error_message or "").strip()
    if (
        message
        and not any(marker in message for marker in _INTERNAL_ERROR_MARKERS)
        and not _CONTAINER_PATH.search(_URL.sub("", message))
    ):
        # A clean message — but a tunnel failure is not really clean: it is the
        # pinning proxy masking a dead target with a generic 403. The "All
        # proxies failed: ..." shape produced when CrawlerRunConfig.max_retries
        # >= 1 carries no internal marker or container path, so it takes this
        # early return. Restore the recorded target-side code for it alone;
        # other clean upstream-failure messages (anti-bot, cert, DNS, timeouts)
        # still pass through verbatim per the documented pass-through contract.
        navigation = _NAVIGATION_ERROR_CODE.search(message)
        if navigation is not None and navigation.group(1) == _TUNNEL_CONNECTION_FAILED:
            for candidate_url in (failing_url, navigation.group(2)):
                if candidate_url:
                    swapped = tunnel_failure_code(candidate_url)
                    if swapped:
                        return f"Crawl failed: {swapped}"
        return message[:500]
    navigation = _NAVIGATION_ERROR_CODE.search(message)
    if navigation is None:
        target_outcome = (
            _NAVIGATION_TIMEOUT.search(message)
            or _PAGE_TIMEOUT.search(message)
            or _RESOURCE_REJECTION.search(message)
        )
        return f"Crawl failed: {target_outcome.group(1)}" if target_outcome else "Crawl failed"
    code, navigated_url = navigation.groups()
    if code == _TUNNEL_CONNECTION_FAILED:
        # The pinning proxy dials for the browser, so a dead target surfaces as a
        # tunnel failure; restore the code a direct dial would have produced.
        for candidate_url in (failing_url, navigated_url):
            if candidate_url:
                swapped = tunnel_failure_code(candidate_url)
                if swapped:
                    code = swapped
                    break
    return f"Crawl failed: {code}"


_CONTROL_CHARS = re.compile(r"[\r\n\x00-\x1f\x7f]+")


def sanitize_log_url(url: Optional[str]) -> str:
    """Return scheme://host[:port]/path with userinfo, query, and fragment stripped."""
    text = _CONTROL_CHARS.sub("", (url or "").strip())
    if not text:
        return "unknown"
    if text.startswith(("raw:", "raw://")):
        return "raw:<omitted>"
    parsed = urlparse(text)
    if parsed.scheme and parsed.hostname:
        host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
        try:
            port = f":{parsed.port}" if parsed.port is not None else ""
        except ValueError:
            port = ""
        path = parsed.path or ""
        return f"{parsed.scheme}://{host}{port}{path}"[:512]
    cleaned = text.split("?", 1)[0].split("#", 1)[0]
    if "@" in cleaned:
        cleaned = cleaned.split("@", 1)[-1]
    return (cleaned or "unknown")[:256]


def format_renderer_crash_fields(
    crash_telemetry: Optional[Mapping[str, Any]],
) -> list[str]:
    """Structured key=value tokens for renderer-crash log attribution."""
    clean = sanitize_renderer_crash_telemetry(crash_telemetry)
    if clean is None:
        return []
    fields = ["renderer_crashed=true"]
    if "crash_count" in clean:
        fields.append(f"crash_count={clean['crash_count']}")
    for key in ("crash_reason", "crash_status", "error_code", "target_id", "browser_pid"):
        if key in clean:
            fields.append(f"{key}={clean[key]}")
    if "renderer_pids" in clean:
        fields.append(
            "renderer_pids=" + ",".join(str(pid) for pid in clean["renderer_pids"])
        )
    if "browser_connected" in clean:
        fields.append(
            f"browser_connected={'true' if clean['browser_connected'] else 'false'}"
        )
    if "watchdog_kill_reason" in clean:
        fields.append(f"watchdog_kill_reason={clean['watchdog_kill_reason']}")
    if "watchdog_renderer_pid" in clean:
        fields.append(f"watchdog_renderer_pid={clean['watchdog_renderer_pid']}")
    if "last_renderer_rss_bytes" in clean:
        fields.append(f"last_renderer_rss_bytes={clean['last_renderer_rss_bytes']}")
    return fields


class CorrelatedError(str):
    """Client-safe detail paired with its private log correlation id and telemetry."""

    correlation_id: str | None
    failure_telemetry: Mapping[str, str | int] | None

    def __new__(
        cls,
        detail: str,
        correlation_id: Optional[str] = None,
        failure_telemetry: Optional[Mapping[str, Any]] = None,
    ):
        value = super().__new__(cls, detail)
        value.correlation_id = correlation_id
        value.failure_telemetry = sanitize_failure_telemetry(failure_telemetry)
        return value


def _error_sentry_fingerprint(
    public: str,
    detail: object,
    *,
    clean_crash: Optional[Mapping[str, Any]],
    clean_failure: Optional[Mapping[str, Any]],
    sentry_fingerprint: Optional[tuple[str, ...]],
) -> tuple[str, ...]:
    """Keep unrelated correlated_error events out of one shared Sentry issue."""
    if sentry_fingerprint:
        return ("crawl4ai", *sentry_fingerprint)
    if clean_crash is not None:
        crash_kind = str(clean_crash.get("crash_reason") or clean_crash.get("crash_status") or "unknown")
        error_code = str(clean_crash["error_code"]) if "error_code" in clean_crash else "unknown"
        return ("crawl4ai", "renderer_crash", crash_kind, error_code)
    fallback_reason = "withheld_server_fault" if public == "Crawl failed" else "unclassified"
    if clean_failure:
        reason = str(clean_failure.get("reason") or fallback_reason)
        hop = str(clean_failure.get("hop") or "unknown")
        phase = str(clean_failure.get("phase") or "unknown")
        return ("crawl4ai", "crawl_failure", reason, hop, phase)
    if isinstance(detail, BaseException):
        return ("crawl4ai", "exception", type(detail).__name__)
    return ("crawl4ai", "crawl_failure", fallback_reason)


def correlated_error(
    public: str,
    detail: object,
    context: str = "crawl failure",
    level: int = logging.ERROR,
    *,
    crash_telemetry: Optional[Mapping[str, Any]] = None,
    failure_telemetry: Optional[Mapping[str, Any]] = None,
    target_url: Optional[str] = None,
    sentry_fingerprint: Optional[tuple[str, ...]] = None,
) -> CorrelatedError:
    """Stamp a client-safe message with the correlation id its full text is logged under.

    Nothing is discarded: the caller gets a message that cannot leak internals
    and an id an operator can grep the server log for. The logged text is
    capped because this runs once per failed URL and a batch can be large.
    """
    cid = uuid.uuid4().hex[:12]
    clean_crash = sanitize_renderer_crash_telemetry(crash_telemetry)
    crash_fields = format_renderer_crash_fields(clean_crash)
    failure_fields = format_failure_telemetry_fields(failure_telemetry, include_reason=True)
    context_parts = [context, *failure_fields, *crash_fields]
    log_context = " ".join(part for part in context_parts if part)
    safe_url = sanitize_log_url(target_url) if target_url else None
    log_extra = None
    if clean_crash is not None:
        log_extra = {"correlation_id": cid}
        if safe_url:
            log_extra["target_url"] = safe_url
        for key in (
            "browser_pid",
            "renderer_pids",
            "target_id",
            "crash_status",
            "error_code",
            "crash_count",
            "browser_connected",
        ):
            if key in clean_crash:
                log_extra[key] = clean_crash[key]
    clean_failure = sanitize_failure_telemetry(failure_telemetry)
    fingerprint = _error_sentry_fingerprint(
        public,
        detail,
        clean_crash=clean_crash,
        clean_failure=clean_failure,
        sentry_fingerprint=sentry_fingerprint,
    )
    with renderer_crash_sentry_scope(
        clean_crash, correlation_id=cid, target_url=safe_url, fingerprint=fingerprint,
    ):
        logger.log(
            level,
            "%s [cid=%s]: %s",
            log_context,
            cid,
            str(detail)[:2000],
            exc_info=detail if isinstance(detail, BaseException) else False,
            extra=log_extra,
        )
    return CorrelatedError(f"{public} (correlation_id={cid})", cid, clean_failure)


_KNOWN_NAVIGATION_CODES = frozenset({
    "ERR_ABORTED", "ERR_ADDRESS_UNREACHABLE", "ERR_CERT_AUTHORITY_INVALID",
    "ERR_CERT_COMMON_NAME_INVALID", "ERR_CERT_DATE_INVALID", "ERR_CERT_REVOKED",
    "ERR_CONNECTION_ABORTED", "ERR_CONNECTION_CLOSED", "ERR_CONNECTION_REFUSED",
    "ERR_CONNECTION_RESET", "ERR_CONNECTION_TIMED_OUT", "ERR_EMPTY_RESPONSE",
    "ERR_FAILED", "ERR_HTTP2_PROTOCOL_ERROR", "ERR_INTERNET_DISCONNECTED",
    "ERR_NAME_NOT_RESOLVED", "ERR_NAME_RESOLUTION_FAILED",
    "ERR_PROXY_CONNECTION_FAILED", "ERR_SSL_PROTOCOL_ERROR",
    "ERR_SSL_UNRECOGNIZED_NAME_ALERT", "ERR_SSL_VERSION_OR_CIPHER_MISMATCH",
    "ERR_TIMED_OUT", "ERR_TOO_MANY_REDIRECTS", "ERR_TUNNEL_CONNECTION_FAILED",
    "ERR_UNEXPECTED_PROXY_AUTH",
})
_VALID_FAILURE_HOPS = frozenset({
    "target", "egress_proxy", "upstream_proxy", "dns", "egress_policy",
    "robots", "renderer", "browser_pool", "archive_cache", "llm_filter",
    "redis", "worker", "server",
})
_VALID_FAILURE_PHASES = frozenset({
    "validate_destination", "resolve", "prefetch", "admit_page", "robots_check",
    "proxy_connect", "connect", "tls", "navigation", "body_wait", "wait_for",
    "js_eval", "dom_processing", "html_capture", "export", "markdown_filter",
    "result_store", "claim", "queue", "retry", "shutdown",
})
_VALID_PROXY_ROUTES = frozenset({"egress_proxy", "upstream_proxy", "direct"})
_SAFE_REASON_TOKEN = re.compile(r"^[a-z0-9_]{1,64}$")
# Each shape is anchored at the start: the public detail and the library's own
# lines begin with these prefixes, while upstream text and echoed URLs never do.
RETRY_BUDGET_EXHAUSTED = "retry_budget_exhausted"
_FAILURE_REASON_PATTERNS = (
    (re.compile(r"(?:Crawl failed|Page\.goto|Target navigation refused: Page\.goto): "
                r"net::(ERR_[A-Z0-9_]{1,64})(?![A-Z0-9_])"),
     lambda m: m.group(1).lower() if m.group(1) in _KNOWN_NAVIGATION_CODES else "navigation_error_other"),
    (re.compile(r"(?:Crawl failed|Page\.goto): Timeout \d{1,9}ms exceeded"),
     lambda _m: "navigation_timeout"),
    (re.compile(r"(?:Crawl failed|Error|All proxies failed): Page timeout after \d{1,9}ms"),
     lambda _m: "page_timeout"),
    (re.compile(
        r"(?:Crawl failed|Error|All proxies failed): Target closed: browser drained by the resource watchdog"),
     lambda _m: "browser_drained"),
    (_RENDERER_RESOURCE_OUTCOME, lambda _m: "renderer_resource_limit"),
    (re.compile(rf"Crawl failed: {DESTINATION_REFUSED}"),
     lambda _m: DESTINATION_REFUSED),
    (re.compile(r"Destination host is blocked|URL blocked"),
     lambda _m: DESTINATION_REFUSED),
    (re.compile(r"Archive prefetch exhausted|archive_budget_spent:"), lambda _m: "archive_budget_spent"),
    (re.compile(r"archive redirect exceeded max_redirect_hops"), lambda _m: "archive_redirect_limit"),
    (re.compile(r"Cannot resolve URL host"), lambda _m: "dns_unresolved"),
    (re.compile(r"Temporary DNS resolution failure|TargetResolutionUnavailable"),
     lambda _m: "dns_unavailable"),
    (re.compile(r"LLM markdown filter returned no content"), lambda _m: "llm_filter_empty"),
    (re.compile(r"Empty HTML returned"), lambda _m: "empty_response"),
    (re.compile(r"Too many LLM requests|LlmCapacityBusy"), lambda _m: "llm_capacity_busy"),
    (re.compile(r"No browser capacity|BrowserCapacityError"), lambda _m: "browser_capacity"),
    (re.compile(r"Target page crashed|RendererCrashError"), lambda _m: "renderer_crash"),
    (re.compile(r"Redis memory capacity reached"), lambda _m: "redis_memory_full"),
    (re.compile(r"Redis temporarily unavailable"), lambda _m: "redis_unavailable"),
    (re.compile(r"html_too_large"), lambda _m: "html_too_large"),
    (re.compile(r"(?:Robots policy|robots\.txt).*unavailable", re.IGNORECASE),
     lambda _m: "robots_unavailable"),
    (re.compile(r"Robots policy.*(?:blocked|disallowed|refused)|Publisher policy", re.IGNORECASE),
     lambda _m: "robots_refused"),
    (re.compile(r"Blocked by anti-bot protection"), lambda _m: "anti_bot"),
    (re.compile(r"Every crawled URL failed"), lambda _m: "all_urls_failed"),
    (re.compile(r"Crawl job exhausted its retry budget"), lambda _m: RETRY_BUDGET_EXHAUSTED),
    (re.compile(r"result_too_large"), lambda _m: "result_too_large"),
    (re.compile(r"Durable crawl job payload is missing"), lambda _m: "payload_missing"),
)
_REASON_DEFAULT_HOP_PHASE: dict[str, tuple[str, str]] = {
    "err_unexpected_proxy_auth": ("upstream_proxy", "proxy_connect"),
    "err_proxy_connection_failed": ("upstream_proxy", "proxy_connect"),
    "err_name_not_resolved": ("dns", "resolve"),
    "err_name_resolution_failed": ("dns", "resolve"),
    "dns_unresolved": ("dns", "resolve"),
    "dns_unavailable": ("dns", "resolve"),
    "err_connection_refused": ("target", "connect"),
    "err_address_unreachable": ("target", "connect"),
    "err_connection_timed_out": ("target", "connect"),
    "err_tunnel_connection_failed": ("egress_proxy", "connect"),
    "err_cert_authority_invalid": ("target", "tls"),
    "err_cert_common_name_invalid": ("target", "tls"),
    "err_cert_date_invalid": ("target", "tls"),
    "err_cert_revoked": ("target", "tls"),
    "err_ssl_protocol_error": ("target", "tls"),
    "err_ssl_unrecognized_name_alert": ("target", "tls"),
    "err_ssl_version_or_cipher_mismatch": ("target", "tls"),
    "err_connection_closed": ("target", "navigation"),
    "err_connection_reset": ("target", "navigation"),
    "err_connection_aborted": ("target", "navigation"),
    "err_empty_response": ("target", "navigation"),
    "err_http2_protocol_error": ("target", "navigation"),
    "err_too_many_redirects": ("target", "navigation"),
    "err_aborted": ("target", "navigation"),
    "err_failed": ("target", "navigation"),
    "err_timed_out": ("target", "navigation"),
    "navigation_timeout": ("target", "navigation"),
    "navigation_error_other": ("target", "navigation"),
    "page_timeout": ("target", "navigation"),
    "time_limit": ("target", "navigation"),
    DESTINATION_REFUSED: ("egress_policy", "validate_destination"),
    "robots_refused": ("robots", "robots_check"),
    "robots_unavailable": ("robots", "robots_check"),
    "robots_policy_refused": ("robots", "robots_check"),
    "anti_bot": ("target", "html_capture"),
    "empty_response": ("target", "html_capture"),
    "target_http_error": ("target", "html_capture"),
    "html_too_large": ("target", "html_capture"),
    "renderer_crash": ("renderer", "navigation"),
    "renderer_resource_limit": ("renderer", "navigation"),
    "browser_drained": ("renderer", "navigation"),
    "browser_capacity": ("browser_pool", "admit_page"),
    "archive_budget_spent": ("archive_cache", "prefetch"),
    "archive_redirect_limit": ("archive_cache", "prefetch"),
    "llm_filter_empty": ("llm_filter", "markdown_filter"),
    "llm_capacity_busy": ("llm_filter", "markdown_filter"),
    "result_too_large": ("redis", "result_store"),
    "payload_missing": ("redis", "claim"),
    "redis_unavailable": ("redis", "queue"),
    "redis_memory_full": ("redis", "queue"),
    RETRY_BUDGET_EXHAUSTED: ("worker", "retry"),
    "all_urls_failed": ("worker", "html_capture"),
}
_GENERIC_FAILURE_REASONS = frozenset({"unknown", "unclassified", "withheld_server_fault", "all_urls_failed"})
_UNSPECIFIC_META_REASONS = frozenset({RETRY_BUDGET_EXHAUSTED, "all_urls_failed"})
_SPECIFIC_BROWSER_PHASES = frozenset({
    "admit_page", "robots_check", "body_wait", "wait_for", "js_eval",
    "dom_processing", "html_capture", "export",
})
_DIAL_PHASES = frozenset({"validate_destination", "resolve", "proxy_connect", "connect"})


def sanitize_failure_telemetry(
    raw: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Keep only closed-vocabulary hop/phase/proxy fields; drop URLs, paths, and text."""
    if not isinstance(raw, Mapping):
        return None
    cleaned: Dict[str, Any] = {}
    reason = raw.get("reason")
    if isinstance(reason, str) and _SAFE_REASON_TOKEN.match(reason):
        cleaned["reason"] = reason
    hop = raw.get("hop")
    if isinstance(hop, str) and hop in _VALID_FAILURE_HOPS:
        cleaned["hop"] = hop
    phase = raw.get("phase")
    if isinstance(phase, str) and phase in _VALID_FAILURE_PHASES:
        cleaned["phase"] = phase
    proxy_route = raw.get("proxy_route")
    if isinstance(proxy_route, str) and proxy_route in _VALID_PROXY_ROUTES:
        cleaned["proxy_route"] = proxy_route
    connect_status = raw.get("proxy_connect_status")
    if (
        isinstance(connect_status, int)
        and not isinstance(connect_status, bool)
        and 100 <= connect_status <= 599
    ):
        cleaned["proxy_connect_status"] = connect_status
    redirect_hops = raw.get("redirect_hops")
    if (
        isinstance(redirect_hops, int)
        and not isinstance(redirect_hops, bool)
        and 1 <= redirect_hops <= 100
    ):
        cleaned["redirect_hops"] = redirect_hops
    return cleaned or None


def format_failure_telemetry_fields(
    telemetry: Optional[Mapping[str, Any]],
    *,
    include_reason: bool = False,
) -> list[str]:
    """Structured key=value tokens for md_terminal and job_terminal log attribution."""
    clean = sanitize_failure_telemetry(telemetry)
    if clean is None:
        return []
    fields_out: list[str] = []
    if include_reason and "reason" in clean:
        fields_out.append(f"reason={clean['reason']}")
    for key in ("hop", "phase", "proxy_route", "proxy_connect_status", "redirect_hops"):
        if key in clean:
            fields_out.append(f"{key}={clean[key]}")
    return fields_out


def _reason_from_exception(error: Optional[BaseException]) -> Optional[str]:
    if error is None:
        return None
    if isinstance(error, ResultTooLarge):
        return "result_too_large"
    if isinstance(error, TargetResolutionUnavailable):
        return "dns_unavailable"
    if isinstance(error, TargetUnresolvable):
        return "dns_unresolved"
    if isinstance(error, DestinationRefusedError):
        return DESTINATION_REFUSED
    if isinstance(error, RobotsPolicyRefusal):
        if error.status_code == 503:
            return "robots_unavailable"
        if error.status_code == 403:
            return "robots_refused"
        return "robots_policy_refused"
    if isinstance(error, RedisOutOfMemoryError):
        return "redis_memory_full"
    if isinstance(error, RedisError):
        return "redis_unavailable"
    if isinstance(error, TimeoutError):
        return "page_timeout"
    exc_name = type(error).__name__
    if exc_name == "ArchiveBudgetSpent":
        return "archive_budget_spent"
    if exc_name == "BrowserCapacityError":
        return "browser_capacity"
    if exc_name == "LlmCapacityBusy":
        return "llm_capacity_busy"
    if exc_name == "RendererResourceLimitError":
        return "renderer_resource_limit"
    if exc_name == "RendererCrashError":
        return "renderer_crash"
    return None


def _proxy_telemetry_applicable(
    message: str,
    raw_ft: Optional[Mapping[str, Any]],
    error: Optional[BaseException],
) -> bool:
    if raw_ft and (raw_ft.get("failed_request_url") or raw_ft.get("requestfailed_error")):
        return True
    if _NAVIGATION_ERROR_CODE.search(message) is not None:
        return True
    if "URL blocked" in message or DESTINATION_REFUSED in message:
        return True
    if isinstance(error, (ConnectionError, TargetResolutionUnavailable, TargetUnresolvable, DestinationRefusedError)):
        return True
    return False


def resolve_failure_telemetry(
    *,
    raw_message: Optional[str] = None,
    detail: object = None,
    status_code: int = 502,
    url: Optional[str] = None,
    redirected_url: Optional[str] = None,
    failure_telemetry: Optional[Mapping[str, Any]] = None,
    crash_telemetry: Optional[Mapping[str, Any]] = None,
    error: Optional[BaseException] = None,
    override_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve one canonical, sanitized failure telemetry dict from producer signals."""
    raw_ft = dict(failure_telemetry) if isinstance(failure_telemetry, Mapping) else {}
    raw_msg = (raw_message or (str(detail) if detail is not None else "") or "").strip()
    nav_match = _NAVIGATION_ERROR_CODE.search(raw_msg)
    nav_url = nav_match.group(2) if nav_match else None

    failed_req_url = raw_ft.get("failed_request_url") if isinstance(raw_ft.get("failed_request_url"), str) else None
    failing_url = failed_req_url or nav_url or redirected_url or url

    proxy_tel: Optional[Dict[str, Any]] = None
    if _proxy_telemetry_applicable(raw_msg, raw_ft, error):
        seen_candidates: set[str] = set()
        for candidate in (failed_req_url, nav_url, redirected_url, url):
            if isinstance(candidate, str) and candidate and candidate not in seen_candidates:
                seen_candidates.add(candidate)
                matched = tunnel_failure_telemetry(candidate)
                if matched:
                    proxy_tel = matched
                    break

    clean_crash = sanitize_renderer_crash_telemetry(crash_telemetry)
    clean_input_ft = sanitize_failure_telemetry(raw_ft) or {}

    resolved_reason: Optional[str] = clean_input_ft.get("reason")
    if proxy_tel and proxy_tel.get("reason"):
        if not resolved_reason or resolved_reason in _GENERIC_FAILURE_REASONS or resolved_reason == "err_tunnel_connection_failed":
            resolved_reason = proxy_tel["reason"]
    if not resolved_reason:
        resolved_reason = _reason_from_exception(error)
    if not resolved_reason and clean_crash is not None:
        resolved_reason = (
            "renderer_resource_limit" if "watchdog_kill_reason" in clean_crash else "renderer_crash"
        )
    if not resolved_reason and raw_ft.get("phase") == "html_capture":
        target_status = raw_ft.get("status_code")
        if isinstance(target_status, int) and not isinstance(target_status, bool):
            if target_status in (403, 429):
                resolved_reason = "anti_bot"
            elif target_status >= 400:
                resolved_reason = "target_http_error"
            else:
                resolved_reason = "empty_response"
    if not resolved_reason:
        public = public_error_detail(raw_msg, failing_url=failing_url) if raw_msg else ""
        candidate_text = detail if (detail is not None and not raw_msg) else (public or raw_msg)
        resolved_reason = failure_reason(candidate_text, status_code)
    if resolved_reason in _GENERIC_FAILURE_REASONS and isinstance(raw_ft.get("requestfailed_error"), str):
        req_fail_reason = failure_reason(f"Page.goto: {raw_ft['requestfailed_error']}", status_code)
        if req_fail_reason not in _GENERIC_FAILURE_REASONS:
            resolved_reason = req_fail_reason
    if status_code == 504 and resolved_reason in ("unknown", "unclassified", "time_limit"):
        input_phase = clean_input_ft.get("phase")
        resolved_reason = "page_timeout" if input_phase in _SPECIFIC_BROWSER_PHASES else "time_limit"

    underlying_reason = resolved_reason
    final_reason = override_reason or resolved_reason

    default_hop, default_phase = _REASON_DEFAULT_HOP_PHASE.get(
        underlying_reason,
        _REASON_DEFAULT_HOP_PHASE.get(final_reason, (None, None)),
    )
    resolved_hop = clean_input_ft.get("hop")
    if (
        proxy_tel
        and proxy_tel.get("hop")
        and (
            not resolved_hop
            or (
                resolved_hop == "target"
                and proxy_tel["hop"] in ("upstream_proxy", "egress_proxy", "dns", "egress_policy")
            )
        )
    ):
        resolved_hop = proxy_tel["hop"]
    if not resolved_hop or (
        resolved_hop == "target"
        and default_hop
        and default_hop != "target"
        and underlying_reason not in _UNSPECIFIC_META_REASONS
    ):
        resolved_hop = default_hop

    input_phase = clean_input_ft.get("phase")
    proxy_phase = proxy_tel.get("phase") if proxy_tel else None
    if proxy_phase in _DIAL_PHASES and (not input_phase or input_phase in ("navigation", "admit_page")):
        resolved_phase = proxy_phase
    elif (
        input_phase in _SPECIFIC_BROWSER_PHASES
        and not (
            input_phase == "admit_page"
            and default_phase
            and default_phase != "admit_page"
            and underlying_reason != "page_timeout"
        )
    ) or (input_phase and input_phase not in ("navigation", "admit_page")):
        resolved_phase = input_phase
    elif proxy_phase:
        resolved_phase = proxy_phase
    elif underlying_reason in _UNSPECIFIC_META_REASONS:
        resolved_phase = input_phase or default_phase
    else:
        resolved_phase = default_phase or input_phase

    out: Dict[str, Any] = {}
    if final_reason and final_reason not in ("unknown", "unclassified"):
        out["reason"] = final_reason
    elif override_reason:
        out["reason"] = override_reason
    if resolved_hop:
        out["hop"] = resolved_hop
    if resolved_phase:
        out["phase"] = resolved_phase
    proxy_route = clean_input_ft.get("proxy_route") or (proxy_tel.get("proxy_route") if proxy_tel else None)
    if proxy_route:
        out["proxy_route"] = proxy_route
    connect_status = clean_input_ft.get("proxy_connect_status") or (
        proxy_tel.get("proxy_connect_status") if proxy_tel else None
    )
    if connect_status is not None:
        out["proxy_connect_status"] = connect_status
    if "redirect_hops" in clean_input_ft:
        out["redirect_hops"] = clean_input_ft["redirect_hops"]
    return sanitize_failure_telemetry(out) or {}


def resolve_job_result_telemetry(
    crawl_result: Mapping[str, Any],
    *,
    error: Optional[str] = None,
    override_reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Derive sanitized failure telemetry for a failed crawl-job result without leaking URLs."""
    results = crawl_result.get("results") if isinstance(crawl_result, Mapping) else None
    failed_entry: Any = None
    if isinstance(results, list):
        for entry in results:
            if isinstance(entry, Mapping):
                if entry.get("success") is False:
                    failed_entry = entry
                    break
            elif getattr(entry, "success", None) is False:
                failed_entry = entry
                break
        if failed_entry is None and results:
            failed_entry = results[0]

    def _get(obj: Any, attr: str) -> Any:
        return obj.get(attr) if isinstance(obj, Mapping) else getattr(obj, attr, None)

    container_ft = getattr(crawl_result, "failure_telemetry", None) or (
        crawl_result.get("failure_telemetry") if isinstance(crawl_result, Mapping) else None
    )
    entry_ft = _get(failed_entry, "failure_telemetry") if failed_entry is not None else None
    merged_ft: Dict[str, Any] = {}
    if isinstance(container_ft, Mapping):
        merged_ft.update(container_ft)
    if isinstance(entry_ft, Mapping):
        merged_ft.update(entry_ft)

    entry_msg = _get(failed_entry, "error_message") if failed_entry is not None else None
    entry_status = _get(failed_entry, "status_code") if failed_entry is not None else None
    telemetry = resolve_failure_telemetry(
        raw_message=entry_msg or error,
        detail=error,
        status_code=entry_status if isinstance(entry_status, int) else 502,
        url=_get(failed_entry, "url") if failed_entry is not None else None,
        redirected_url=_get(failed_entry, "redirected_url") if failed_entry is not None else None,
        failure_telemetry=merged_ft,
        crash_telemetry=_get(failed_entry, "renderer_crash_telemetry") if failed_entry is not None else None,
        override_reason=override_reason,
    )
    resolved_reason = telemetry.get("reason")
    if error == "Every crawled URL failed" and (not resolved_reason or resolved_reason in _GENERIC_FAILURE_REASONS):
        telemetry["reason"] = "all_urls_failed"
        telemetry.setdefault("hop", "worker")
        telemetry.setdefault("phase", "html_capture")
    return sanitize_failure_telemetry(telemetry) or {}


def resolve_job_exception_telemetry(
    error: BaseException,
    *,
    is_last_attempt: bool = False,
    retryable: bool = False,
) -> Dict[str, Any]:
    """Derive sanitized failure telemetry for an exception raised in a crawl job worker."""
    detail = getattr(error, "detail", None)
    status_code = getattr(error, "status_code", None)
    err_ft = getattr(error, "failure_telemetry", None)
    err_crash = getattr(error, "telemetry", None)
    if err_crash is not None and hasattr(err_crash, "to_dict"):
        err_crash = err_crash.to_dict()
    override = RETRY_BUDGET_EXHAUSTED if (is_last_attempt and retryable) else None
    return resolve_failure_telemetry(
        raw_message=str(detail) if detail is not None else str(error),
        detail=detail if detail is not None else str(error),
        status_code=status_code if isinstance(status_code, int) else 500,
        failure_telemetry=err_ft if isinstance(err_ft, Mapping) else None,
        crash_telemetry=err_crash if isinstance(err_crash, Mapping) else None,
        error=error,
        override_reason=override,
    )


def resolve_complete_telemetry(
    *,
    result: Any = None,
    error: Optional[str] = None,
    reason: Optional[str] = None,
    crash_telemetry: Optional[Mapping[str, Any]] = None,
    failure_telemetry: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve sanitized job_terminal telemetry from CrawlJobQueue.complete() inputs."""
    if isinstance(failure_telemetry, Mapping):
        return resolve_failure_telemetry(
            raw_message=error,
            detail=error,
            failure_telemetry=failure_telemetry,
            crash_telemetry=crash_telemetry,
            override_reason=reason,
        )
    if isinstance(result, Mapping):
        return resolve_job_result_telemetry(result, error=error, override_reason=reason)
    err_ft = getattr(error, "failure_telemetry", None)
    return resolve_failure_telemetry(
        raw_message=error,
        detail=error,
        status_code=500,
        failure_telemetry=err_ft if isinstance(err_ft, Mapping) else None,
        crash_telemetry=crash_telemetry,
        override_reason=reason,
    )


def worker_exception_outcome(
    error: BaseException,
    task_id: str,
    attempt_number: int,
    max_attempts: int,
) -> tuple[CorrelatedError, bool, bool]:
    """Classify and format a CrawlJobWorker attempt exception cleanly."""
    terminal_input = isinstance(error, HTTPException) and error.status_code in {400, 422}
    is_terminal = terminal_input or attempt_number >= max_attempts
    exc_telemetry = (
        resolve_job_exception_telemetry(
            error,
            is_last_attempt=is_terminal and not terminal_input,
            retryable=not terminal_input,
        )
        if is_terminal
        else None
    )
    if isinstance(error, HTTPException) and error.status_code < 500:
        return (
            CorrelatedError(str(error.detail), failure_telemetry=exc_telemetry),
            terminal_input,
            is_terminal,
        )
    upstream = isinstance(error, TargetResolutionUnavailable) or (
        isinstance(error, HTTPException) and error.status_code in {502, 503, 504}
    )
    message = correlated_error(
        "Crawl job failed",
        error,
        f"crawl job={task_id}",
        logging.WARNING if upstream else logging.ERROR,
        failure_telemetry=exc_telemetry,
        sentry_fingerprint=("crawl_job_failed", type(error).__name__),
    )
    return message, terminal_input, is_terminal


def failure_reason(detail: object, status_code: int) -> str:
    """Closed-vocabulary reason for a Markdown or crawl-job failure, safe for terminal events.

    The client-safe detail can carry upstream text (URLs included), so only a
    recognized, start-anchored shape survives, as a fixed token; an unrecognized
    message is `unclassified` and an absent one `unknown`.
    """
    message = str(detail or "").strip()
    if not message:
        return "unknown"
    for pattern, token in _FAILURE_REASON_PATTERNS:
        match = pattern.match(message)
        if match:
            return token(match)
    if status_code == 504:
        return "time_limit"
    return "withheld_server_fault" if message.startswith("Crawl failed") else "unclassified"


def public_crawl_error(
    raw: Optional[str],
    url: Optional[str] = None,
    *,
    crash_telemetry: Optional[Mapping[str, Any]] = None,
    failure_telemetry: Optional[Mapping[str, Any]] = None,
) -> CorrelatedError:
    """Client-safe form of a failed result's error_message.

    Every crawl surface serializes CrawlResult verbatim, so this runs at each
    serialization owner. A correlation id is minted only when something was
    actually withheld: an upstream reason that passes through, one that is
    merely capped, and an empty message all leave the log alone.
    """
    message = (raw or "").strip()
    failing_url = (
        failure_telemetry.get("failed_request_url")
        if isinstance(failure_telemetry, Mapping)
        else None
    )
    public = public_error_detail(
        raw,
        failing_url=failing_url if isinstance(failing_url, str) and failing_url else url,
    )
    safe_url = sanitize_log_url(url)
    clean_crash = sanitize_renderer_crash_telemetry(crash_telemetry)
    clean_failure = resolve_failure_telemetry(
        raw_message=raw,
        url=url,
        failure_telemetry=failure_telemetry,
        crash_telemetry=clean_crash,
    )
    if _RENDERER_RESOURCE_OUTCOME.fullmatch(message):
        return correlated_error(
            public, raw, f"crawl failure url={safe_url}", logging.WARNING,
            crash_telemetry=clean_crash,
            failure_telemetry=clean_failure,
            target_url=safe_url if url else None,
        )
    if not message or (public == message[:500] and clean_crash is None):
        return CorrelatedError(public, failure_telemetry=clean_failure)
    # A recovered Chromium code or goto timeout means the target site failed, so
    # it stays below the ERROR level that Sentry reports. A bare "Crawl failed"
    # withheld a traceback or container path: a server-side fault.
    unattributed_crash = clean_crash is not None and "watchdog_kill_reason" not in clean_crash
    level = logging.ERROR if (public == "Crawl failed" or unattributed_crash) else logging.WARNING
    return correlated_error(
        public, raw, f"crawl failure url={safe_url}", level,
        crash_telemetry=clean_crash,
        failure_telemetry=clean_failure,
        target_url=safe_url if url else None,
    )


def datetime_handler(timestamp: object) -> str:
    """Handle datetime serialization for JSON."""
    isoformat = getattr(timestamp, "isoformat", None)
    if callable(isoformat):
        encoded = isoformat()
        if isinstance(encoded, str):
            return encoded
    raise TypeError(f"Object of type {type(timestamp)} is not JSON serializable")

def should_cleanup_task(created_at: str, ttl_seconds: int = 3600) -> bool:
    """Return whether ``created_at`` is older than ``ttl_seconds``.

    A ``ttl_seconds`` of 0 (or any negative value) returns False, mirroring the
    "0 == disabled" sentinel of ``redis.task_ttl_seconds``. The status handler
    does not use this age check: polling leaves producer-set expiry unchanged.
    """
    if ttl_seconds <= 0:
        return False
    created = datetime.fromisoformat(created_at)
    return (datetime.now() - created).total_seconds() > ttl_seconds

def decode_redis_hash(hash_data: dict) -> dict[str, str | bytes]:
    """Decode metadata, preserving result bytes for the encoding-aware reader."""
    return {
        k.decode("utf-8") if isinstance(k, bytes) else k:
        v if k in (b"result", "result", b"result_encoding", "result_encoding")
        or not isinstance(v, bytes) else v.decode("utf-8")
        for k, v in hash_data.items()
    }


def get_redis_task_ttl(config: Dict) -> int:
    """Get Redis task TTL in seconds from config.

    Args:
        config: The application configuration dictionary

    Returns:
        TTL in seconds (default 3600). Returns 0 if TTL is disabled.
    """
    return config.get("redis", {}).get("task_ttl_seconds", 3600)


def get_llm_api_key(config: Dict, provider: Optional[str] = None) -> Optional[str]:
    """Get the appropriate API key based on the LLM provider.
    
    Args:
        config: The application configuration dictionary
        provider: Optional provider override (e.g., "openai/gpt-4")
    
    Returns:
        The API key if directly configured, otherwise None to let litellm handle it
    """
    # Check if direct API key is configured (for backward compatibility)
    if "api_key" in config["llm"]:
        return config["llm"]["api_key"]
    
    # Return None - litellm will automatically find the right environment variable
    return None


def validate_llm_provider(config: Dict, provider: Optional[str] = None) -> tuple[bool, str]:
    """Validate that the LLM provider has an associated API key.
    
    Args:
        config: The application configuration dictionary
        provider: Optional provider override (e.g., "openai/gpt-4")
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    # If a direct API key is configured, validation passes
    if "api_key" in config["llm"]:
        return True, ""
    
    # Otherwise, trust that litellm will find the appropriate environment variable
    # We can't easily validate this without reimplementing litellm's logic
    return True, ""


def get_llm_temperature(config: Dict, provider: Optional[str] = None) -> Optional[float]:
    """Get temperature setting based on the LLM provider.
    
    Priority order:
    1. Provider-specific environment variable (e.g., OPENAI_TEMPERATURE)
    2. Global LLM_TEMPERATURE environment variable
    3. None (to use litellm/provider defaults)
    
    Args:
        config: The application configuration dictionary
        provider: Optional provider override (e.g., "openai/gpt-4")
    
    Returns:
        The temperature setting if configured, otherwise None
    """
    # Check provider-specific temperature first
    if provider:
        provider_name = provider.split('/')[0].upper()
        provider_temp = os.environ.get(f"{provider_name}_TEMPERATURE")
        if provider_temp:
            try:
                return float(provider_temp)
            except ValueError:
                logging.warning(f"Invalid temperature value for {provider_name}: {provider_temp}")
    
    # Check global LLM_TEMPERATURE
    global_temp = os.environ.get("LLM_TEMPERATURE")
    if global_temp:
        try:
            return float(global_temp)
        except ValueError:
            logging.warning(f"Invalid global temperature value: {global_temp}")
    
    # Return None to use litellm/provider defaults
    return None


def get_llm_base_url(config: Dict, provider: Optional[str] = None) -> Optional[str]:
    """Get base URL setting based on the LLM provider.
    
    Priority order:
    1. Provider-specific environment variable (e.g., OPENAI_BASE_URL)
    2. Global LLM_BASE_URL environment variable
    3. None (to use default endpoints)
    
    Args:
        config: The application configuration dictionary
        provider: Optional provider override (e.g., "openai/gpt-4")
    
    Returns:
        The base URL if configured, otherwise None
    """
    # Check provider-specific base URL first
    if provider:
        provider_name = provider.split('/')[0].upper()
        provider_url = os.environ.get(f"{provider_name}_BASE_URL")
        if provider_url:
            return provider_url
    
    # Check global LLM_BASE_URL
    return os.environ.get("LLM_BASE_URL")


# ── Security utilities ──────────────────────────────────────
# validate_output_path / ALLOWED_OUTPUT_DIR were removed: caller-supplied
# output paths are no longer accepted (string-only validation was bypassable via
# symlink/TOCTOU and sibling-prefix names -> arbitrary write -> RCE). The server
# owns all artifact paths now (see artifacts.py).


import ipaddress
from urllib.parse import urlparse

_BLOCKED_NETWORKS = [
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.0.0.0/24"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("198.18.0.0/15"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
]

_BLOCKED_HOSTNAMES = {
    "localhost", "metadata.google.internal", "metadata",
    "kubernetes.default", "kubernetes.default.svc",
}


ALLOW_INTERNAL_URLS = os.environ.get("CRAWL4AI_ALLOW_INTERNAL_URLS", "false").lower() == "true"


def verified_failure_host(
    public_seeds: Mapping[str, str], result: Mapping[str, object], telemetry: Mapping[str, object] | None,
    failure: Mapping[str, object], message: str | None,
) -> str | None:
    """A seed check does not authorize naming an unverified redirect or subrequest."""
    if failure.get("reason") == DESTINATION_REFUSED or failure.get("hop") == "egress_policy":
        return None
    seed = result.get("url")
    host = public_seeds.get(seed) if isinstance(seed, str) else None
    if not host or len(host) > 253 or not re.fullmatch(
        r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+(?:[a-z]{2,63}|xn--[a-z0-9-]{1,58}[a-z0-9])", host
    ):
        return None
    if telemetry and telemetry.get("document_host", host) != host:
        return None
    # The HTTP proxy's own policy refusal is indistinguishable from a site's 403.
    forbidden = 403 in (result.get("status_code"), result.get("redirected_status_code"),
                        (telemetry or {}).get("status_code"))
    if forbidden and isinstance(seed, str) and seed.startswith("http:"):
        return None
    redirected = result.get("redirected_url")
    failed_url = (telemetry or {}).get("failed_request_url")
    if (telemetry or {}).get("redirect_hops") and not (redirected or failed_url):
        return None
    navigation = _NAVIGATION_ERROR_CODE.search(message) if isinstance(message, str) else None
    for hop in (redirected, failed_url, navigation.group(2) if navigation else None):
        if not hop:
            continue
        if not isinstance(hop, str):
            return None
        try:
            parsed = urlparse(hop)
        except ValueError:
            return None
        if parsed.scheme == "http" and forbidden:
            return None
        if parsed.scheme not in ("http", "https") or (parsed.hostname or "").rstrip(".") != host:
            return None
    return host


def validate_url_destination(url: str) -> str | None:
    """Block internal networks and return the hostname only on strict validation.
    Skipped when CRAWL4AI_ALLOW_INTERNAL_URLS=true.
    Skipped for raw: URLs (inline HTML, no network fetch)."""
    if ALLOW_INTERNAL_URLS:
        return
    if str(url).startswith(("raw:", "raw://")):
        return
    try:
        return validate_webhook_url(url)
    except DestinationRefused as e:
        raise DestinationRefusedError(f"URL blocked (SSRF protection): {e}") from e
    except ValueError as e:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail=f"URL blocked (SSRF protection): {e}")


def _expand_ip_candidates(ip):
    """Return [ip] plus any IPv4 form wrapped inside the IPv6 address.
    SSRF guards must check the unwrapped form because ::ffff:127.0.0.1 and
    ::127.0.0.1 route to 127.0.0.1 but would not match IPv4 blocklists directly."""
    candidates = [ip]
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            candidates.append(ip.ipv4_mapped)
        else:
            as_int = int(ip)
            if 0 < as_int < 2**32:
                candidates.append(ipaddress.IPv4Address(as_int))
    return candidates


def validate_webhook_url(url: str) -> str | None:
    """Reject webhook/crawl URLs targeting non-global networks (SSRF protection).

    Delegates to the single egress rule (egress_broker: reject any resolved IP
    where not ip.is_global, including v4-mapped/NAT64/6to4/v4-compat embedded
    forms). The raised message is intentionally opaque - it never echoes the
    resolved IP or hostname, so this is not a DNS/oracle leak.
    """
    from egress_broker import ALLOW_INTERNAL, EgressBlocked, is_policy_refusal, resolve_and_pin
    parsed = urlparse(str(url))
    if not parsed.hostname:
        raise ValueError("URL must have a valid hostname")
    try:
        target = resolve_and_pin(url)
        return None if ALLOW_INTERNAL else target.host.rstrip(".")
    except TargetResolutionUnavailable:
        raise
    except EgressBlocked as error:
        raise (DestinationRefused if is_policy_refusal(error) else ValueError)("URL blocked")


def verify_email_domain(email: str) -> bool:
    try:
        domain = email.split('@')[1]
        # Try to resolve MX records for the domain.
        records = dns.resolver.resolve(domain, 'MX')
        return True if records else False
    except Exception:
        return False

def get_container_memory_percent() -> float:
    """Get actual container memory usage vs limit (cgroup v1/v2 aware)."""
    import psutil

    try:
        # Try cgroup v2 first
        usage_path = Path("/sys/fs/cgroup/memory.current")
        limit_path = Path("/sys/fs/cgroup/memory.max")
        if not usage_path.exists():
            # Fall back to cgroup v1
            usage_path = Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
            limit_path = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")

        usage = int(usage_path.read_text())
        # Working set, the share the container memory alert measures: the
        # kernel reclaims inactive page cache before the limit, so counting it
        # recycled and refused browsers on replicas holding 1.5 GiB of cache.
        stat_path = usage_path.with_name("memory.stat")
        if stat_path.exists():
            stat = dict(line.split() for line in stat_path.read_text().splitlines())
            cgroup_v2 = usage_path.name == "memory.current"
            inactive = stat.get("inactive_file" if cgroup_v2 else "total_inactive_file", 0)
            usage = max(0, usage - int(inactive))
        limit_raw = limit_path.read_text().strip()
        if limit_raw == "max":
            limit = psutil.virtual_memory().total
        else:
            limit = int(limit_raw)
        # Handle unlimited v1 sentinel (> 1e18)
        if limit > 1e18:
            limit = psutil.virtual_memory().total

        return (usage / limit) * 100
    except (FileNotFoundError, OSError, ValueError, ZeroDivisionError):
        # Non-container or unsupported: fallback to host
        return psutil.virtual_memory().percent


_MIN_DEFAULT_EXECUTOR_WORKERS = 4
_MAX_DEFAULT_EXECUTOR_WORKERS = 8


def get_container_cpu_limit() -> float | None:
    """Return the container's effective CFS CPU quota in cores, or None if unlimited."""
    v2_path = Path("/sys/fs/cgroup/cpu.max")
    try:
        if v2_path.exists():
            parts = v2_path.read_text().strip().split()
            if len(parts) < 2 or parts[0] == "max":
                return None
            quota, period = int(parts[0]), int(parts[1])
            if quota > 0 and period > 0:
                limit = quota / period
                return limit if isfinite(limit) else None
            return None

        quota_path = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        period_path = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if quota_path.exists() and period_path.exists():
            quota = int(quota_path.read_text().strip())
            period = int(period_path.read_text().strip())
            if quota > 0 and period > 0:
                limit = quota / period
                return limit if isfinite(limit) else None
            return None
    except (FileNotFoundError, OSError, ValueError):
        return None
    return None


def default_thread_pool_workers() -> int:
    """Size each process's default asyncio thread pool to its cgroup CPU ceiling.

    CPython's default ThreadPoolExecutor uses min(32, os.cpu_count() + 4) from
    the host rather than the container's CFS quota, spawning ~28-32 idle/burst
    threads per Python process across gunicorn and both crawl job workers.
    """
    cpu_limit = get_container_cpu_limit()
    effective_cpus = cpu_limit if cpu_limit is not None else float(os.cpu_count() or 1)
    return max(
        _MIN_DEFAULT_EXECUTOR_WORKERS,
        min(_MAX_DEFAULT_EXECUTOR_WORKERS, ceil(effective_cpus) * 2),
    )


def configure_default_executor() -> ThreadPoolExecutor:
    """Install a cgroup-bounded default ThreadPoolExecutor on the running event loop."""
    max_workers = default_thread_pool_workers()
    executor = ThreadPoolExecutor(
        max_workers=max_workers,
        thread_name_prefix="crawl4ai-worker",
    )
    asyncio.get_running_loop().set_default_executor(executor)
    logger.info("Configured default ThreadPoolExecutor with max_workers=%d", max_workers)
    return executor
