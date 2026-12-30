"""
egress_proxy.py - localhost pinning forward-proxy for the browser.

context.route() sees URLs, not IPs, so it cannot stop DNS rebinding: Chromium
resolves the target host itself at connect time, and an attacker can answer
"public" to our up-front validation and "169.254.169.254" to the browser.

This proxy is the real control. Chromium is pointed at it (proxy_config), so it
never resolves the target itself - it asks us to CONNECT host:port. We run the
single egress rule (egress_broker.resolve_and_pin: resolve once, reject any
non-global IP, pin one IP), dial the PINNED IP ourselves, and splice raw bytes.
TLS stays end-to-end (we tunnel ciphertext; Chromium verifies the cert/SNI
against the real host - no MITM).

Bound to 127.0.0.1 on an ephemeral port; started at server boot.

If HTTP_PROXY/HTTPS_PROXY (or CRAWL4AI_UPSTREAM_PROXY) is set, the local
pinning proxy still resolves and validates the target itself, then asks the
operator's upstream HTTP proxy to CONNECT to the PINNED IP.  The hostname is
never delegated to that proxy, so corporate proxy compatibility does not
reopen DNS rebinding.  NO_PROXY retains its usual bypass semantics.
"""

from __future__ import annotations

import asyncio
import base64
import errno
import ipaddress
import logging
import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote, urlsplit

from prometheus_client import Counter, Gauge

from egress_broker import (
    DESTINATION_REFUSED,
    EgressBlocked,
    TargetResolutionUnavailable,
    TargetUnresolvable,
    is_policy_refusal,
    resolve_and_pin,
)

logger = logging.getLogger("crawl4ai.egress")

_CONNECT_OK = b"HTTP/1.1 200 Connection established\r\n\r\n"
_BLOCKED = b"HTTP/1.1 403 Forbidden\r\nContent-Length: 11\r\n\r\nURL blocked"
_BAD = b"HTTP/1.1 400 Bad Request\r\nContent-Length: 11\r\n\r\nBad Request"
_CAPACITY_REJECTED = b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 17\r\n\r\nProxy at capacity"
_FD_EXHAUSTED = b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 23\r\n\r\nEgress proxy overloaded"
_DEFAULT_MAX_CONNECTIONS = 256
_DEFAULT_IDLE_TIMEOUT_S = 300.0
_MAX_HEADER_BYTES = 64 * 1024
_HEX_DIGITS = b"0123456789abcdefABCDEF"
# Hop-by-hop fields the proxy replaces with its own Connection: close.
_CONNECTION_FIELDS = (b"connection", b"proxy-connection", b"keep-alive")
# How long stop() keeps ending client connections before it reports failure.
_STOP_DEADLINE_S = 5.0
# How long one stop() pass waits for Server.wait_closed() before sweeping again.
_STOP_SWEEP_S = 0.1

# Chromium turns every CONNECT answer other than 200/407 into
# net::ERR_TUNNEL_CONNECTION_FAILED (net/http/http_proxy_client_socket.cc,
# DoProcessResponseCode), so no reply can tell the browser that the target
# itself is dead.  The proxy instead records the code a direct connection
# would have produced, per host:port, and the crawl error path reads it back
# through tunnel_failure_code().  A policy refusal records DESTINATION_REFUSED
# instead, so callers can tell it from a dead target and stop.
_DIAL_FAILURE_TTL_S = 60.0
_DIAL_FAILURE_CAPACITY = 1024
_dial_failures: OrderedDict[tuple[str, int], tuple[str, float]] = OrderedDict()
_dial_telemetry: OrderedDict[tuple[str, int], tuple[dict[str, Any], float]] = OrderedDict()


class _UpstreamConnectError(ConnectionError):
    """Upstream HTTP proxy rejected CONNECT with an explicit HTTP status."""

    def __init__(
        self, status_code: int | None, message: str = "upstream proxy refused CONNECT"
    ) -> None:
        self.status_code = status_code
        super().__init__(message)


def _trim_lru(mapping: OrderedDict, capacity: int = _DIAL_FAILURE_CAPACITY) -> None:
    while len(mapping) > capacity:
        mapping.popitem(last=False)


def _url_host_port(url: str) -> tuple[str, int] | None:
    try:
        parsed = urlsplit(url)
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return None
    if not parsed.hostname:
        return None
    return (parsed.hostname.lower(), port)


@dataclass
class _ConnectionState:
    writer: asyncio.StreamWriter
    started_at: float
    last_activity: float


_ACTIVE_PROXY: PinningProxy | None = None


def _active_connection_count() -> int:
    return len(_ACTIVE_PROXY._connections) if _ACTIVE_PROXY is not None else 0


def _oldest_connection_age_seconds() -> float:
    if _ACTIVE_PROXY is None or not _ACTIVE_PROXY._connections:
        return 0.0
    now = time.monotonic()
    oldest = min(state.started_at for state in _ACTIVE_PROXY._connections.values())
    return max(0.0, now - oldest)


EGRESS_PROXY_ACTIVE_CONNECTIONS = Gauge(
    "crawl4ai_egress_proxy_connections_active",
    "Number of active connections handled by the egress pinning proxy",
)
EGRESS_PROXY_ACTIVE_CONNECTIONS.set_function(_active_connection_count)

EGRESS_PROXY_OLDEST_CONNECTION_AGE_SECONDS = Gauge(
    "crawl4ai_egress_proxy_oldest_connection_age_seconds",
    "Age in seconds of the oldest active egress pinning proxy connection",
)
EGRESS_PROXY_OLDEST_CONNECTION_AGE_SECONDS.set_function(_oldest_connection_age_seconds)

EGRESS_PROXY_REJECTIONS_TOTAL = Counter(
    "crawl4ai_egress_proxy_rejections_total",
    "Egress pinning proxy connections or dials rejected due to local limits",
    ("reason",),
)

EGRESS_PROXY_IDLE_TIMEOUTS_TOTAL = Counter(
    "crawl4ai_egress_proxy_idle_timeouts_total",
    "Egress pinning proxy tunnels closed after exceeding the idle timeout",
)


def _fd_exhausted_errno(error: BaseException) -> int | None:
    if isinstance(error, OSError) and error.errno in (errno.EMFILE, errno.ENFILE):
        return error.errno
    return None


def _dial_failure_code(error: BaseException) -> str | None:
    """The Chromium code for a direct or upstream dial that failed with ``error``."""
    if _fd_exhausted_errno(error) is not None:
        return None
    if isinstance(error, _UpstreamConnectError):
        if error.status_code == 407:
            return "net::ERR_UNEXPECTED_PROXY_AUTH"
        return "net::ERR_PROXY_CONNECTION_FAILED"
    if isinstance(error, (asyncio.TimeoutError, TimeoutError)):
        return "net::ERR_CONNECTION_TIMED_OUT"
    if isinstance(error, TargetUnresolvable):
        return "net::ERR_NAME_NOT_RESOLVED"
    if is_policy_refusal(error):
        return DESTINATION_REFUSED
    if isinstance(error, ConnectionRefusedError):
        return "net::ERR_CONNECTION_REFUSED"
    if isinstance(error, OSError) and error.errno in (errno.EHOSTUNREACH, errno.ENETUNREACH):
        return "net::ERR_ADDRESS_UNREACHABLE"
    return None


def _default_telemetry_for_dial(
    error: BaseException | str,
    code: str | None,
    *,
    hop: str | None = None,
    phase: str | None = None,
    proxy_route: str | None = None,
    proxy_connect_status: int | None = None,
) -> dict[str, Any]:
    telemetry: dict[str, Any] = {}
    if isinstance(error, BaseException) and (fd_errno := _fd_exhausted_errno(error)) is not None:
        telemetry.update({
            "reason": "fd_exhausted",
            "errno": fd_errno,
            "hop": hop or ("upstream_proxy" if proxy_route == "upstream_proxy" else "egress_proxy"),
            "phase": phase or ("proxy_connect" if proxy_route == "upstream_proxy" else "connect"),
        })
        if proxy_route:
            telemetry["proxy_route"] = proxy_route
        return telemetry
    if isinstance(error, _UpstreamConnectError):
        status = proxy_connect_status if proxy_connect_status is not None else error.status_code
        telemetry.update({
            "reason": "err_unexpected_proxy_auth" if status == 407 else "err_proxy_connection_failed",
            "hop": hop or "upstream_proxy",
            "phase": phase or "proxy_connect",
            "proxy_route": proxy_route or "upstream_proxy",
        })
        if status is not None:
            telemetry["proxy_connect_status"] = status
        return telemetry
    if isinstance(error, TargetResolutionUnavailable):
        telemetry.update({
            "reason": "dns_unavailable",
            "hop": hop or "dns",
            "phase": phase or "resolve",
        })
        if proxy_route:
            telemetry["proxy_route"] = proxy_route
        return telemetry
    if isinstance(error, TargetUnresolvable):
        telemetry.update({
            "reason": "err_name_not_resolved",
            "hop": hop or "dns",
            "phase": phase or "resolve",
        })
        if proxy_route:
            telemetry["proxy_route"] = proxy_route
        return telemetry
    if isinstance(error, BaseException) and is_policy_refusal(error):
        telemetry.update({
            "reason": DESTINATION_REFUSED,
            "hop": hop or "egress_policy",
            "phase": phase or "validate_destination",
        })
        return telemetry
    if code == "net::ERR_UNEXPECTED_PROXY_AUTH":
        telemetry["reason"] = "err_unexpected_proxy_auth"
    elif code and code.startswith("net::ERR_"):
        telemetry["reason"] = code[5:].lower()
    elif code == DESTINATION_REFUSED:
        telemetry["reason"] = DESTINATION_REFUSED
    if hop:
        telemetry["hop"] = hop
    elif proxy_route == "upstream_proxy":
        telemetry["hop"] = "upstream_proxy"
    elif code is not None:
        telemetry["hop"] = "target"
    if phase:
        telemetry["phase"] = phase
    elif proxy_route == "upstream_proxy":
        telemetry["phase"] = "proxy_connect"
    elif code is not None:
        telemetry["phase"] = "connect"
    if proxy_route:
        telemetry["proxy_route"] = proxy_route
    if proxy_connect_status is not None:
        telemetry["proxy_connect_status"] = proxy_connect_status
    return telemetry


def _record_dial_outcome(
    host: str,
    port: int,
    error: BaseException | str | None,
    *,
    hop: str | None = None,
    phase: str | None = None,
    proxy_route: str | None = None,
    proxy_connect_status: int | None = None,
) -> None:
    key = (host.strip("[]").lower(), port)  # urlsplit().hostname drops IPv6 brackets
    if error is None:
        _dial_failures.pop(key, None)
        _dial_telemetry.pop(key, None)
        return
    if isinstance(error, str):
        code = (
            f"net::{error}"
            if error.startswith("ERR_")
            else (error if error == DESTINATION_REFUSED or error.startswith("net::ERR_") else None)
        )
    elif (
        proxy_route == "upstream_proxy"
        and isinstance(error, BaseException)
        and not isinstance(
            error, (_UpstreamConnectError, TargetUnresolvable, TargetResolutionUnavailable)
        )
        and not is_policy_refusal(error)
    ):
        code = "net::ERR_PROXY_CONNECTION_FAILED"
    else:
        code = _dial_failure_code(error)
    now = time.monotonic()
    telemetry = _default_telemetry_for_dial(
        error,
        code,
        hop=hop,
        phase=phase,
        proxy_route=proxy_route,
        proxy_connect_status=proxy_connect_status,
    )
    if code is None:
        _dial_failures.pop(key, None)
    else:
        _dial_failures[key] = (code, now)
        _dial_failures.move_to_end(key)
        _trim_lru(_dial_failures)
    if telemetry:
        _dial_telemetry[key] = (telemetry, now)
        _dial_telemetry.move_to_end(key)
        _trim_lru(_dial_telemetry)
    else:
        _dial_telemetry.pop(key, None)


def tunnel_failure_code(url: str) -> str | None:
    """The target-side code behind a recent tunnel failure to ``url``, if any."""
    key = _url_host_port(url)
    if key is None:
        return None
    recorded = _dial_failures.get(key)
    if recorded is None or time.monotonic() - recorded[1] > _DIAL_FAILURE_TTL_S:
        return None
    return recorded[0]


def tunnel_failure_telemetry(url: str) -> dict[str, Any] | None:
    """Sanitized hop/phase/proxy telemetry behind a recent egress failure to ``url``."""
    key = _url_host_port(url)
    if key is None:
        return None
    now = time.monotonic()
    code = tunnel_failure_code(url)
    recorded_t = _dial_telemetry.get(key)
    if recorded_t is not None and now - recorded_t[1] <= _DIAL_FAILURE_TTL_S:
        telemetry = dict(recorded_t[0])
        if code is not None or telemetry.get("reason") in ("dns_unavailable", "fd_exhausted"):
            return telemetry
    if code is not None:
        return _default_telemetry_for_dial(code, code, proxy_route="egress_proxy")
    return None


def _request_body_length(headers: bytes) -> int | None:
    """The request body's Content-Length, or None for a chunked body.

    Raises ValueError for framing that two HTTP parsers could read differently,
    since the bytes after the body decide where the next request starts.
    """
    lengths: set[bytes] = set()
    codings: list[bytes] = []
    for line in headers.split(b"\r\n"):
        name, _, field = line.partition(b":")
        name = name.strip().lower()
        if name == b"content-length":
            lengths.add(field.strip())
        elif name == b"transfer-encoding":
            codings.append(field.strip().lower())
    if codings:
        if lengths or codings[-1].rsplit(b",", 1)[-1].strip() != b"chunked":
            raise ValueError("ambiguous request body framing")
        return None
    if not lengths:
        return 0
    length = lengths.pop()
    if lengths or not length.isdigit():
        raise ValueError("invalid Content-Length")
    return int(length)


def upstream_proxy(scheme: str = "https"):
    """Return ``(host, port, auth_header | None)`` for an upstream proxy.

    Read the environment per call so runtime configuration and tests see
    changes.  Only plaintext HTTP proxies are supported: HTTPS/SOCKS values
    are ignored instead of being mis-dialed, and malformed higher-priority
    values fall through to the next conventional variable.
    """
    order = (
        ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy")
        if scheme == "http"
        else ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")
    )
    for name in ("CRAWL4AI_UPSTREAM_PROXY", *order):
        raw = (os.environ.get(name) or "").strip()
        if not raw:
            continue
        try:
            parsed = urlsplit(raw if "://" in raw else "http://" + raw)
            hostname = parsed.hostname
            port = parsed.port
        except ValueError:
            logger.warning("ignoring %s: unparseable proxy URL", name)
            continue
        if not hostname:
            logger.warning("ignoring %s: unparseable proxy URL", name)
            continue
        if parsed.scheme != "http":
            logger.warning(
                "ignoring %s: unsupported proxy scheme %r", name, parsed.scheme
            )
            continue
        auth = None
        if parsed.username:
            credentials = (
                f"{unquote(parsed.username)}:{unquote(parsed.password or '')}"
            ).encode()
            auth = (
                b"Proxy-Authorization: Basic "
                + base64.b64encode(credentials)
                + b"\r\n"
            )
        return hostname, port or 80, auth
    return None


def _no_proxy_match(host: str, ip: str, port: int) -> bool:
    raw = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    entries = [entry.strip() for entry in raw.split(",") if entry.strip()]
    for entry in entries:
        if entry == "*":
            return True
        # IP/CIDR branch: try the full entry first, then a port-stripped
        # retry for unambiguous IPv4:port / CIDR:port / [IPv6]:port forms.
        match = _ip_match(ip, entry)
        if match is True:
            return True
        if match is False:
            # Entry parsed as a valid IP/CIDR but the pin IP is not in it;
            # preserve the original try/continue semantics by NOT falling
            # through to the hostname branch for IP-form entries.
            continue
        candidate = _strip_port(entry, port)
        if candidate is not None:
            retry = _ip_match(ip, candidate)
            if retry is True:
                return True
            if retry is False:
                continue
        suffix = entry.lower().lstrip(".")
        head, separator, port_part = suffix.rpartition(":")
        if separator and port_part.isdigit():
            if int(port_part) != port:
                continue
            suffix = head
        lowered = host.lower()
        if lowered == suffix or lowered.endswith("." + suffix):
            return True
    return False


def _ip_match(ip: str, net: str) -> bool | None:
    """True if `ip` is in network `net`; False if `net` is a valid IP/CIDR but
    `ip` is not in it; None if `net` is not a valid IP/CIDR (e.g. a hostname
    suffix or an entry carrying a `:port`)."""
    try:
        return ipaddress.ip_address(ip) in ipaddress.ip_network(net, strict=False)
    except ValueError:
        return None


def _strip_port(entry: str, want_port: int) -> str | None:
    """Strip an unambiguous trailing port from a NO_PROXY entry, returning the
    port-stripped candidate (or None).

    `:` is ambiguous between an IPv6 group separator and a port delimiter, so
    only IPv4/CIDR (exactly one colon) and bracketed IPv6 (`[addr]:port`) forms
    are split. A port mismatch returns None so the caller falls through to the
    hostname-branch port check rather than matching against the wrong IP.
    """
    if entry.startswith("["):
        close = entry.find("]")
        if close == -1:
            return None
        addr = entry[1:close]
        port_part = entry[close + 1:].lstrip(":")
        if not port_part.isdigit():
            return None  # bare [IPv6] (no :port) -> leave to full-entry branch
        if int(port_part) != want_port:
            return None  # port mismatch
        return addr
    if entry.count(":") == 1:
        head, sep, port_part = entry.rpartition(":")
        if sep and port_part.isdigit():
            if int(port_part) != want_port:
                return None
            return head
    return None


def _use_upstream(pin):
    upstream = upstream_proxy(pin.scheme)
    if upstream is None or _no_proxy_match(pin.host, pin.ip, pin.port):
        return None
    return upstream


def _bracket(ip: str) -> str:
    return f"[{ip}]" if ":" in ip else ip


async def _resolve_and_pin(url: str):
    """Resolve without blocking the proxy event loop.

    Use the module-level synchronous name so existing callers/tests can replace
    the single canonical primitive without having to patch a second owner.
    """
    return await asyncio.to_thread(resolve_and_pin, url)


class PinningProxy:
    """Async HTTP forward-proxy that connects only to pinned, global IPs."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        max_connections: int = _DEFAULT_MAX_CONNECTIONS,
        idle_timeout_s: float = _DEFAULT_IDLE_TIMEOUT_S,
    ):
        if max_connections < 1:
            raise ValueError("max_connections must be at least 1")
        if idle_timeout_s <= 0:
            raise ValueError("idle_timeout_s must be positive")
        self._host = host
        self._port = port
        self._max_connections = max_connections
        self._idle_timeout_s = idle_timeout_s
        self._server: asyncio.AbstractServer | None = None
        # asyncio.start_server drops its reference to a connection's handler
        # task once the client socket is lost, so the proxy owns each handler,
        # keyed to its client writer and activity timestamps, until it finishes;
        # stop() ends survivors.
        self._connections: dict[asyncio.Task, _ConnectionState] = {}
        self.bound_host: str | None = None
        self.bound_port: int | None = None

    @property
    def url(self) -> str | None:
        if self.bound_port is None:
            return None
        return f"http://{self.bound_host}:{self.bound_port}"

    async def start(self) -> str:
        global _ACTIVE_PROXY
        self._server = await asyncio.start_server(self._handle, self._host, self._port)
        sock = self._server.sockets[0]
        self.bound_host, self.bound_port = sock.getsockname()[:2]
        url = self.url
        if url is None:  # defensive: bound_port was assigned immediately above
            raise RuntimeError("pinning proxy did not expose a bound port")
        _ACTIVE_PROXY = self
        logger.info("egress pinning proxy listening on %s", url)
        upstream = upstream_proxy()
        if upstream is not None:
            logger.info(
                "egress pinning proxy chaining through upstream proxy %s:%s",
                upstream[0],
                upstream[1],
            )
        return url

    async def stop(self) -> None:
        global _ACTIVE_PROXY
        try:
            if self._server is None:
                return
            self._server.close()
            # Server.wait_closed() waits for every client connection. Cancelling a
            # handler ends its tunnel, but closing a client transport that holds
            # unsent bytes for a peer that stopped reading never runs
            # connection_lost, so each client transport is also aborted. A
            # connection accepted just before close() registers its handler only on
            # a later loop pass, so sweeps repeat until the server reports closed.
            loop = asyncio.get_running_loop()
            deadline = loop.time() + _STOP_DEADLINE_S
            while True:
                handlers = dict(self._connections)
                for handler, state in handlers.items():
                    handler.cancel()
                    state.writer.transport.abort()
                if handlers:
                    await asyncio.wait(handlers, timeout=max(0.0, deadline - loop.time()))
                try:
                    await asyncio.wait_for(
                        self._server.wait_closed(),
                        timeout=max(0.0, min(_STOP_SWEEP_S, deadline - loop.time())),
                    )
                    return
                except TimeoutError:
                    if loop.time() >= deadline:
                        raise TimeoutError(
                            f"pinning proxy server did not close within "
                            f"{_STOP_DEADLINE_S}s of stop() "
                            f"({len(self._connections)} tunnel handler(s) still registered)"
                        ) from None
        finally:
            if _ACTIVE_PROXY is self:
                _ACTIVE_PROXY = None

    # ─────────────────────────── connection handling ───────────────────────────
    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        if len(self._connections) >= self._max_connections:
            EGRESS_PROXY_REJECTIONS_TOTAL.labels(reason="capacity").inc()
            logger.warning(
                "egress proxy rejecting connection: active=%d max=%d",
                len(self._connections),
                self._max_connections,
            )
            try:
                writer.write(_CAPACITY_REJECTED)
                await writer.drain()
                # Drain buffered request bytes so close sends FIN instead of RST.
                await asyncio.wait_for(reader.read(4096), timeout=0.05)
            except (OSError, ConnectionError, asyncio.TimeoutError):
                pass
            await self._safe_close(writer)
            return
        connection = asyncio.current_task()
        now = time.monotonic()
        state = _ConnectionState(writer=writer, started_at=now, last_activity=now)
        self._connections[connection] = state
        try:
            request_line = await asyncio.wait_for(reader.readline(), timeout=30)
            if not request_line:
                return
            state.last_activity = time.monotonic()
            parts = request_line.split()
            if len(parts) < 3:
                await self._reply(writer, _BAD)
                return
            method = parts[0].decode("latin-1", "replace").upper()
            target = parts[1].decode("latin-1", "replace")

            if method == "CONNECT":
                await self._handle_connect(target, reader, writer, state)
            else:
                await self._handle_absolute(method, target, request_line, reader, writer, state)
        except asyncio.TimeoutError:
            await self._reply(writer, _BAD)
        except (OSError, ValueError, UnicodeError) as e:
            logger.debug("proxy connection error: %s", e)
        finally:
            self._connections.pop(connection, None)
            await self._safe_close(writer)

    async def _handle_connect(self, target, client_reader, client_writer, state=None):
        # target is "host:port"
        host, _, port_s = target.rpartition(":")
        if not host or not port_s.isdigit():
            await self._reply(client_writer, _BAD)
            return
        port = int(port_s)
        try:
            pin = await _resolve_and_pin(f"https://{host}:{port}")
        except EgressBlocked as error:
            _record_dial_outcome(host, port, error)
            await self._reply(client_writer, _BLOCKED)
            return

        # Drain the rest of the client's CONNECT headers.
        await self._drain_headers(client_reader)

        upstream = _use_upstream(pin)
        route = "upstream_proxy" if upstream is not None else "egress_proxy"
        try:
            up_reader, up_writer = await self._dial(pin, port)
        except (OSError, ConnectionError, asyncio.TimeoutError) as error:
            if (fd_errno := _fd_exhausted_errno(error)) is not None:
                EGRESS_PROXY_REJECTIONS_TOTAL.labels(reason="fd_exhausted").inc()
                _record_dial_outcome(
                    host,
                    port,
                    error,
                    hop="upstream_proxy" if upstream is not None else "egress_proxy",
                    phase="proxy_connect" if upstream is not None else "connect",
                    proxy_route=route,
                )
                logger.error(
                    "egress dial failed with fd exhaustion method=CONNECT errno=%s (%s) active_connections=%d",
                    fd_errno,
                    errno.errorcode.get(fd_errno, "unknown"),
                    len(self._connections),
                )
                await self._reply(client_writer, _FD_EXHAUSTED)
                return
            if isinstance(error, _UpstreamConnectError) or upstream is not None:
                connect_status = getattr(error, "status_code", None)
                _record_dial_outcome(
                    host,
                    port,
                    error,
                    hop="upstream_proxy",
                    phase="proxy_connect",
                    proxy_route="upstream_proxy",
                    proxy_connect_status=connect_status,
                )
                logger.warning(
                    "egress dial failed method=CONNECT hop=upstream_proxy phase=proxy_connect proxy_route=upstream_proxy%s",
                    f" proxy_connect_status={connect_status}" if connect_status is not None else "",
                )
            else:
                _record_dial_outcome(
                    host,
                    port,
                    error,
                    hop="target",
                    phase="connect",
                    proxy_route=route,
                )
                logger.warning(
                    "egress dial failed method=CONNECT hop=target phase=connect proxy_route=%s",
                    route,
                )
            await self._reply(client_writer, _BLOCKED)
            return
        _record_dial_outcome(host, port, None)

        # A cancel or error before the splice owns the upstream still closes it.
        try:
            client_writer.write(_CONNECT_OK)
            await client_writer.drain()
            if state is not None:
                state.last_activity = time.monotonic()
            await self._splice(
                client_writer,
                up_writer,
                self._pipe(client_reader, up_writer, state),
                self._pipe(up_reader, client_writer, state),
                state=state,
            )
        finally:
            await self._safe_close(up_writer)

    async def _handle_absolute(self, method, target, request_line, client_reader, client_writer, state=None):
        # Plain HTTP proxying: target is an absolute URI "http://host/path".
        sp = urlsplit(target)
        if sp.scheme != "http" or not sp.hostname:
            await self._reply(client_writer, _BAD)
            return
        port = sp.port or 80
        try:
            pin = await _resolve_and_pin(f"http://{_bracket(sp.hostname)}:{port}")
        except EgressBlocked as error:
            _record_dial_outcome(sp.hostname, port, error)
            await self._reply(client_writer, _BLOCKED)
            return

        headers = await self._read_headers(client_reader)
        try:
            body_length = _request_body_length(headers)
        except ValueError:
            await self._reply(client_writer, _BAD)
            return
        path = sp.path or "/"
        if sp.query:
            path += "?" + sp.query
        upstream = _use_upstream(pin)
        # Direct dials use origin form.  An upstream proxy gets absolute form
        # containing only the pinned IP, never a hostname it could re-resolve.
        if upstream is None:
            out = f"{method} {path} HTTP/1.1\r\n".encode("latin-1")
        else:
            out = (
                f"{method} http://{_bracket(pin.ip)}:{port}{path} HTTP/1.1\r\n"
            ).encode("latin-1")
            if upstream[2]:
                out += upstream[2]
        # Only this request was validated and pinned, so the connection carries
        # exactly one exchange in each direction (see _forward_request_body).
        headers = b"".join(
            line + b"\r\n"
            for line in headers.split(b"\r\n")
            if line and not line.lower().startswith(b"connection:")
        ) + b"Connection: close\r\n"
        out += b"Host: " + _bracket(sp.hostname).encode("latin-1")
        if sp.port:
            out += f":{sp.port}".encode("latin-1")
        out += b"\r\n" + headers + b"\r\n"

        destination = (upstream[0], upstream[1]) if upstream else (pin.ip, port)
        route = "upstream_proxy" if upstream is not None else "egress_proxy"
        try:
            up_reader, up_writer = await asyncio.wait_for(
                asyncio.open_connection(*destination), timeout=30
            )
        except (OSError, ConnectionError, asyncio.TimeoutError) as error:
            hop = "upstream_proxy" if upstream is not None else "target"
            phase = "proxy_connect" if upstream is not None else "connect"
            if (fd_errno := _fd_exhausted_errno(error)) is not None:
                EGRESS_PROXY_REJECTIONS_TOTAL.labels(reason="fd_exhausted").inc()
                _record_dial_outcome(
                    sp.hostname,
                    port,
                    error,
                    hop="upstream_proxy" if upstream is not None else "egress_proxy",
                    phase=phase,
                    proxy_route=route,
                )
                logger.error(
                    "egress dial failed with fd exhaustion method=%s errno=%s (%s) active_connections=%d",
                    method,
                    fd_errno,
                    errno.errorcode.get(fd_errno, "unknown"),
                    len(self._connections),
                )
                await self._reply(client_writer, _FD_EXHAUSTED)
                return
            _record_dial_outcome(
                sp.hostname,
                port,
                error,
                hop=hop,
                phase=phase,
                proxy_route=route,
            )
            logger.warning(
                "egress dial failed method=%s hop=%s phase=%s proxy_route=%s",
                method,
                hop,
                phase,
                route,
            )
            await self._reply(client_writer, _BLOCKED)
            return
        _record_dial_outcome(sp.hostname, port, None)
        # A cancel or error before the splice owns the upstream still closes it.
        try:
            up_writer.write(out)
            await up_writer.drain()
            if state is not None:
                state.last_activity = time.monotonic()
            await self._splice(
                client_writer,
                up_writer,
                self._forward_request_body(client_reader, up_writer, body_length, state),
                self._relay_response(up_reader, client_writer, state),
                state=state,
            )
        finally:
            await self._safe_close(up_writer)

    # ─────────────────────────── helpers ───────────────────────────
    async def _dial(self, pin, port: int):
        """Open a direct connection or an upstream CONNECT tunnel to a pin."""
        upstream = _use_upstream(pin)
        if upstream is None:
            return await asyncio.wait_for(
                asyncio.open_connection(pin.ip, port), timeout=30
            )

        proxy_host, proxy_port, auth = upstream
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(proxy_host, proxy_port), timeout=30
        )
        try:
            destination = f"{_bracket(pin.ip)}:{port}"
            request = (
                f"CONNECT {destination} HTTP/1.1\r\nHost: {destination}\r\n"
            ).encode("latin-1")
            if auth:
                request += auth
            request += b"\r\n"
            writer.write(request)
            await writer.drain()
            status = await asyncio.wait_for(reader.readline(), timeout=30)
            parts = status.split()
            if len(parts) < 2 or parts[1] != b"200":
                connect_status = (
                    int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else None
                )
                logger.warning(
                    "upstream proxy refused CONNECT hop=upstream_proxy phase=proxy_connect proxy_route=upstream_proxy proxy_connect_status=%s",
                    connect_status if connect_status is not None else "invalid",
                )
                raise _UpstreamConnectError(connect_status, "upstream proxy refused CONNECT")
            await self._drain_headers(reader)
        except BaseException:
            # A cancel during the upstream handshake must close it too.
            await self._safe_close(writer)
            raise
        return reader, writer

    async def _drain_headers(self, reader):
        read = 0
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout=30)
            read += len(line)
            if line in (b"\r\n", b"\n", b""):
                return
            if read > _MAX_HEADER_BYTES:
                return

    async def _read_headers(self, reader) -> bytes:
        buf = bytearray()
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout=30)
            if line in (b"\r\n", b"\n", b""):
                break
            buf.extend(line)
            if len(buf) > _MAX_HEADER_BYTES:
                break
        # strip any proxy-only / connection headers
        kept = []
        for ln in bytes(buf).split(b"\r\n"):
            name = ln.split(b":", 1)[0].strip().lower()
            if name in (b"proxy-connection", b"proxy-authorization", b"host"):
                continue
            if ln:
                kept.append(ln)
        return (b"\r\n".join(kept) + b"\r\n") if kept else b""

    @staticmethod
    async def _pipe(src, dst, state: _ConnectionState | None = None):
        while True:
            data = await src.read(65536)
            if not data:
                return
            if state is not None:
                state.last_activity = time.monotonic()
            dst.write(data)
            await dst.drain()
            if state is not None:
                state.last_activity = time.monotonic()

    async def _forward_request_body(self, c_reader, u_writer, length: int | None, state: _ConnectionState | None = None):
        """Forward the validated request's body, then end at the client's next byte.

        The upstream socket is dialed to this request's pinned IP, so any later
        request on the client connection never passed resolve_and_pin.
        """
        if length is None:
            while True:
                size_line = await c_reader.readline()
                size = size_line.split(b";", 1)[0].strip()
                if not size or size.translate(None, _HEX_DIGITS):
                    raise ValueError("invalid chunk size")
                if state is not None:
                    state.last_activity = time.monotonic()
                u_writer.write(size_line)
                chunk_length = int(size, 16)
                if not chunk_length:
                    break
                u_writer.write(await c_reader.readexactly(chunk_length + 2))
                await u_writer.drain()
                if state is not None:
                    state.last_activity = time.monotonic()
            while (line := await c_reader.readline()) not in (b"\r\n", b"\n", b""):
                u_writer.write(line)
            u_writer.write(b"\r\n")
        while length:
            data = await c_reader.read(min(length, 65536))
            if not data:
                return
            if state is not None:
                state.last_activity = time.monotonic()
            u_writer.write(data)
            await u_writer.drain()
            if state is not None:
                state.last_activity = time.monotonic()
            length -= len(data)
        await u_writer.drain()
        await c_reader.read(1)

    async def _relay_response(self, u_reader, c_writer, state: _ConnectionState | None = None):
        """Relay one response whose final head says Connection: close.

        A keep-alive response would let the browser send its next plain-HTTP
        request, for any origin, down this socket to the first request's pin.
        """
        while True:
            fields = [await u_reader.readline()]
            if not fields[0].startswith(b"HTTP/"):
                raise ValueError("upstream sent no HTTP status line")
            if state is not None:
                state.last_activity = time.monotonic()
            head_bytes = len(fields[0])
            while (line := await u_reader.readline()) not in (b"\r\n", b"\n", b""):
                fields.append(line)
                head_bytes += len(line)
                if head_bytes > _MAX_HEADER_BYTES:
                    raise ValueError("upstream response head too large")
            code = fields[0].split()[1:2]
            # 1xx heads precede the final response; 101 switches protocols.
            if code and code[0].startswith(b"1") and code[0] != b"101":
                c_writer.write(b"".join(fields) + b"\r\n")
                continue
            c_writer.write(
                b"".join(
                    line for line in fields
                    if line.split(b":", 1)[0].strip().lower() not in _CONNECTION_FIELDS
                )
                + b"Connection: close\r\n\r\n"
            )
            await c_writer.drain()
            if state is not None:
                state.last_activity = time.monotonic()
            break
        await self._pipe(u_reader, c_writer, state)

    async def _splice(self, c_writer, u_writer, *directions, state: _ConnectionState | None = None):
        async def run(direction):
            try:
                await direction
            except (OSError, ValueError, asyncio.IncompleteReadError) as error:
                logger.debug("proxy splice closed: %s", error)

        async def watch_idle(conn_state: _ConnectionState) -> None:
            while True:
                remaining = self._idle_timeout_s - (time.monotonic() - conn_state.last_activity)
                if remaining <= 0:
                    EGRESS_PROXY_IDLE_TIMEOUTS_TOTAL.inc()
                    logger.debug(
                        "egress proxy tunnel timed out after %.1fs idle",
                        self._idle_timeout_s,
                    )
                    return
                await asyncio.sleep(remaining)

        # The exchange ends when either direction ends. Closing a transport that
        # still holds unsent bytes never wakes a read waiting on that same
        # transport, so the surviving direction is cancelled, not left waiting.
        pipes = {asyncio.create_task(run(direction)) for direction in directions}
        if state is not None:
            pipes.add(asyncio.create_task(watch_idle(state)))
        try:
            await asyncio.wait(pipes, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for direction in pipes:
                direction.cancel()
            # The wait lets each transport read what is already in flight, so
            # close sends FIN rather than RST; a second cancel during the wait
            # must still close both writers.
            try:
                await asyncio.wait(pipes)
            finally:
                await self._safe_close(u_writer)
                await self._safe_close(c_writer)
        for direction in pipes:
            if not direction.cancelled():
                direction.result()

    async def _reply(self, writer, payload: bytes):
        try:
            writer.write(payload)
            await writer.drain()
        except (OSError, ConnectionError) as error:
            logger.debug("proxy reply failed: %s", error)
        await self._safe_close(writer)

    @staticmethod
    async def _safe_close(writer):
        try:
            if not writer.is_closing():
                writer.close()
        except (OSError, RuntimeError) as error:
            logger.debug("proxy writer close failed: %s", error)


async def start_pinning_proxy() -> PinningProxy:
    """Start and register one process-local pinning proxy.

    Both the API lifespan and durable worker process use this lifecycle owner;
    callers never instantiate/register a proxy independently.
    """
    from egress_broker import set_egress_proxy

    proxy = PinningProxy()
    set_egress_proxy(await proxy.start())
    return proxy


async def stop_pinning_proxy(proxy: PinningProxy | None) -> None:
    """Unregister and stop a proxy created by :func:`start_pinning_proxy`."""
    if proxy is None:
        return
    from egress_broker import get_egress_proxy, set_egress_proxy

    if get_egress_proxy() == proxy.url:
        set_egress_proxy(None)
    await proxy.stop()
