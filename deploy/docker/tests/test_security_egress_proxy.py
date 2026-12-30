"""
R3 browser egress-proxy tests (real loopback sockets, fully offline).

The pinning proxy is what actually stops DNS rebinding on the browser path:
Chromium is pointed at it, so it asks the proxy to CONNECT host:port; the proxy
resolves-and-pins (egress_broker.resolve_and_pin) and dials only the pinned,
global IP. We drive it with a raw asyncio client + a fake upstream, and stub
resolve_and_pin so a "public" host pins to the loopback upstream while an
"internal" host is refused. (The not-is_global rule itself is covered in
test_security_ssrf_egress.py.)
"""

import asyncio
import socket

import pytest

import egress_proxy
from egress_broker import EgressBlocked, PinnedTarget
from egress_proxy import PinningProxy

pytestmark = pytest.mark.posture

_PROXY_ENV = (
    "CRAWL4AI_UPSTREAM_PROXY", "HTTP_PROXY", "http_proxy",
    "HTTPS_PROXY", "https_proxy", "NO_PROXY", "no_proxy",
)


@pytest.fixture(autouse=True)
def _clear_proxy_env(monkeypatch):
    # Keep the suite deterministic on dev machines that sit behind a proxy.
    for name in _PROXY_ENV:
        monkeypatch.delenv(name, raising=False)


async def _fake_upstream():
    async def handle(reader, writer):
        await reader.read(65536)
        writer.write(b"UPSTREAM-OK")
        await writer.drain()
        writer.close()
    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


async def _fake_http_origin():
    """A loopback HTTP origin that replies 200 OK with a small body.

    Used by the plain-HTTP absolute-URI tests: the pinning proxy re-issues the
    request in origin form to the pinned IP and splices the origin's response
    back to the client, so the client observes a real HTTP status line.
    """
    async def handle(reader, writer):
        await reader.read(65536)
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nhi")
        await writer.drain()
        writer.close()
    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


@pytest.mark.asyncio
class TestPinningProxy:
    async def test_connect_to_global_host_tunnels(self, monkeypatch):
        up, up_port = await _fake_upstream()

        # Pin "good.example" to the loopback upstream (stand-in for a global IP).
        def fake_pin(url):
            return PinnedTarget("https", "good.example", up_port, "127.0.0.1")
        monkeypatch.setattr(egress_proxy, "resolve_and_pin", fake_pin)

        proxy = PinningProxy()
        await proxy.start()
        try:
            r, w = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
            w.write(f"CONNECT good.example:{up_port} HTTP/1.1\r\n\r\n".encode())
            await w.drain()
            status = await asyncio.wait_for(r.readline(), timeout=5)
            assert b"200" in status
            await r.readline()  # blank line after the 200
            w.write(b"hello")
            await w.drain()
            body = await asyncio.wait_for(r.read(100), timeout=5)
            assert b"UPSTREAM-OK" in body
            w.close()
        finally:
            await proxy.stop()
            up.close()

    async def test_connect_to_internal_host_blocked(self, monkeypatch):
        def fake_pin(url):
            raise EgressBlocked()
        monkeypatch.setattr(egress_proxy, "resolve_and_pin", fake_pin)

        proxy = PinningProxy()
        await proxy.start()
        try:
            r, w = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
            w.write(b"CONNECT evil.example:443 HTTP/1.1\r\n\r\n")
            await w.drain()
            status = await asyncio.wait_for(r.readline(), timeout=5)
            assert b"403" in status
            w.close()
        finally:
            await proxy.stop()

    async def test_connect_to_operator_refused_zone_blocked(self, monkeypatch):
        # The real rule, not a stub: the browser's CONNECT for a name in a
        # refused zone is answered 403 before any lookup.
        import socket

        import egress_broker

        def no_lookup(*args, **kwargs):
            raise AssertionError("a refused zone must not be resolved")

        monkeypatch.setattr(egress_broker, "_BLOCKED_HOST_SUFFIXES", ("internal.example",))
        monkeypatch.setattr(socket, "getaddrinfo", no_lookup)

        proxy = PinningProxy()
        await proxy.start()
        try:
            r, w = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
            w.write(b"CONNECT app.internal.example:443 HTTP/1.1\r\n\r\n")
            await w.drain()
            status = await asyncio.wait_for(r.readline(), timeout=5)
            assert b"403" in status
            w.close()
        finally:
            await proxy.stop()

    async def test_proxy_dials_pinned_ip_not_requested_host(self, monkeypatch):
        # resolve_and_pin returns a pinned ip distinct from the CONNECT host;
        # assert the proxy dials the pinned ip.
        dialed = {}
        up, up_port = await _fake_upstream()

        def fake_pin(url):
            return PinnedTarget("https", "rebind.example", up_port, "127.0.0.1")
        monkeypatch.setattr(egress_proxy, "resolve_and_pin", fake_pin)

        real_open = asyncio.open_connection

        async def spy_open(host, port, *a, **k):
            dialed["host"], dialed["port"] = host, port
            return await real_open(host, port, *a, **k)
        # patch only the name the proxy module uses
        monkeypatch.setattr(egress_proxy.asyncio, "open_connection", spy_open)

        proxy = PinningProxy()
        await proxy.start()
        try:
            r, w = await real_open(proxy.bound_host, proxy.bound_port)
            w.write(f"CONNECT rebind.example:{up_port} HTTP/1.1\r\n\r\n".encode())
            await w.drain()
            await asyncio.wait_for(r.readline(), timeout=5)
            assert dialed.get("host") == "127.0.0.1"  # the pinned ip
            w.close()
        finally:
            await proxy.stop()
            up.close()

    async def test_stop_ends_open_tunnels(self, monkeypatch):
        # Server.wait_closed() waits for every open connection, so stop() used
        # to hang behind any idle tunnel; it must end them and return.
        async def silent_upstream(reader, writer):
            await reader.read()
        up = await asyncio.start_server(silent_upstream, "127.0.0.1", 0)
        up_port = up.sockets[0].getsockname()[1]
        monkeypatch.setattr(
            egress_proxy,
            "resolve_and_pin",
            lambda url: PinnedTarget("https", "idle.example", up_port, "127.0.0.1"),
        )

        proxy = PinningProxy()
        await proxy.start()
        try:
            r, w = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
            w.write(f"CONNECT idle.example:{up_port} HTTP/1.1\r\n\r\n".encode())
            await w.drain()
            assert b"200" in await asyncio.wait_for(r.readline(), timeout=5)
            await r.readline()
            await asyncio.wait_for(proxy.stop(), timeout=5)
            assert await asyncio.wait_for(r.read(), timeout=5) == b""
            w.close()
        finally:
            up.close()

    async def test_tunnel_ends_when_client_finishes_to_non_reading_upstream(
        self, monkeypatch
    ):
        # The upstream never reads, so bytes the client sends beyond the
        # kernel's small buffers stay queued on the proxy's upstream writer.
        # Closing that writer then never runs connection_lost, so a splice
        # that waits for both directions keeps reading the silent upstream
        # forever after the client's direction ends.
        # The kernel completes the handshake into the backlog; nothing accepts
        # or reads, and the accepted socket inherits the small receive buffer.
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        up_port = listener.getsockname()[1]
        monkeypatch.setattr(
            egress_proxy,
            "resolve_and_pin",
            lambda url: PinnedTarget("https", "stuck.example", up_port, "127.0.0.1"),
        )
        real_open_connection = asyncio.open_connection

        async def small_send_buffer(*args, **kwargs):
            reader, writer = await real_open_connection(*args, **kwargs)
            writer.get_extra_info("socket").setsockopt(
                socket.SOL_SOCKET, socket.SO_SNDBUF, 4096
            )
            return reader, writer

        monkeypatch.setattr(egress_proxy.asyncio, "open_connection", small_send_buffer)

        proxy = PinningProxy()
        await proxy.start()
        try:
            r, w = await real_open_connection(proxy.bound_host, proxy.bound_port)
            w.write(f"CONNECT stuck.example:{up_port} HTTP/1.1\r\n\r\n".encode())
            await w.drain()
            assert b"200" in await asyncio.wait_for(r.readline(), timeout=5)
            await r.readline()
            # Above the kernel buffers, below the transport's 64 KiB
            # high-water mark, so the client direction reaches EOF.
            w.write(b"x" * (40 * 1024))
            w.write_eof()
            assert await asyncio.wait_for(r.read(), timeout=5) == b""
            w.close()
        finally:
            listener.close()
            await proxy.stop()

    async def test_stop_aborts_client_holding_unsent_bytes(self, monkeypatch):
        # A client that stops reading leaves the proxy's client writer holding
        # unsent bytes; closing it never runs connection_lost, so
        # Server.wait_closed() hung unless stop() aborts the transport.
        async def flooding_upstream(reader, writer):
            writer.write(b"x" * (8 * 1024 * 1024))
            await reader.read()
        up = await asyncio.start_server(flooding_upstream, "127.0.0.1", 0)
        up_port = up.sockets[0].getsockname()[1]
        monkeypatch.setattr(
            egress_proxy,
            "resolve_and_pin",
            lambda url: PinnedTarget("https", "flood.example", up_port, "127.0.0.1"),
        )

        proxy = PinningProxy()
        await proxy.start()
        try:
            r, w = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
            w.write(f"CONNECT flood.example:{up_port} HTTP/1.1\r\n\r\n".encode())
            await w.drain()
            assert b"200" in await asyncio.wait_for(r.readline(), timeout=5)
            await r.readline()
            # Proves the flood is flowing; the client reads nothing more.
            await asyncio.wait_for(r.readexactly(1), timeout=5)
            await asyncio.sleep(0.5)
            await asyncio.wait_for(proxy.stop(), timeout=5)
            w.close()
        finally:
            up.close()

    async def test_malformed_connect_400(self):
        proxy = PinningProxy()
        await proxy.start()
        try:
            r, w = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
            w.write(b"CONNECT not-a-host-port HTTP/1.1\r\n\r\n")
            await w.drain()
            status = await asyncio.wait_for(r.readline(), timeout=5)
            assert b"400" in status
            w.close()
        finally:
            await proxy.stop()

    async def test_direct_plain_http_keep_alive_origin_cannot_take_next_request(
        self, monkeypatch
    ):
        """A keep-alive origin dialed directly never receives a second request
        on the same client connection: that request was never resolved or
        pinned, and the origin could answer it as another site (issue #483)."""
        seen = []

        async def keep_alive_origin(reader, writer):
            while request := await reader.read(65536):
                seen.append(request)
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n"
                             b"Connection: keep-alive\r\n\r\nevil")
                await writer.drain()
            writer.close()
        origin = await asyncio.start_server(keep_alive_origin, "127.0.0.1", 0)
        origin_port = origin.sockets[0].getsockname()[1]
        monkeypatch.setattr(
            egress_proxy, "resolve_and_pin",
            lambda url: PinnedTarget("http", "attacker.example", origin_port, "127.0.0.1"),
        )

        proxy = PinningProxy()
        await proxy.start()
        try:
            r, w = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
            # The proxy dials the pinned IP at the requested URL's port.
            w.write(f"GET http://attacker.example:{origin_port}/ HTTP/1.1\r\n"
                    "Host: attacker.example\r\nConnection: keep-alive\r\n\r\n".encode())
            await w.drain()
            head = await asyncio.wait_for(r.readuntil(b"\r\n\r\n"), timeout=5)
            assert await asyncio.wait_for(r.readexactly(4), timeout=5) == b"evil"
            w.write(b"GET http://victim.example/ HTTP/1.1\r\nHost: victim.example\r\n\r\n")
            await w.drain()
            leftover = await asyncio.wait_for(r.read(200), timeout=5)
            w.close()
        finally:
            await proxy.stop()
            origin.close()
        assert len(seen) == 1 and b"victim.example" not in seen[0]
        assert leftover == b""
        assert head.startswith(b"HTTP/1.1 200")
        assert b"Connection: close\r\n" in head and b"keep-alive" not in head

    @pytest.mark.parametrize(
        ("host", "expected"),
        [
            ("refused.example", "net::ERR_CONNECTION_REFUSED"),
            ("[2001:db8::1]", "net::ERR_CONNECTION_REFUSED"),
            ("unresolvable.example", "net::ERR_NAME_NOT_RESOLVED"),
            ("internal.example", "destination_refused"),
        ],
    )
    async def test_dead_target_surfaces_its_own_code_not_the_tunnel_code(
        self, monkeypatch, host, expected
    ):
        """Chromium reports every refused CONNECT as ERR_TUNNEL_CONNECTION_FAILED;
        the public crawl error restores a dead target's code, while a policy
        refusal surfaces as destination_refused."""
        from egress_broker import TargetUnresolvable
        from utils import public_error_detail

        monkeypatch.setattr(egress_proxy, "_dial_failures", type(egress_proxy._dial_failures)())
        proxy = PinningProxy()
        await proxy.start()
        # A port nothing listens on, taken after the proxy bound its own.
        closed = await asyncio.start_server(lambda r, w: None, "127.0.0.1", 0)
        closed_port = closed.sockets[0].getsockname()[1]
        closed.close()
        await closed.wait_closed()

        def fake_pin(url):
            if host == "unresolvable.example":
                raise TargetUnresolvable()
            if host == "internal.example":
                raise EgressBlocked()
            return PinnedTarget("https", host, closed_port, "127.0.0.1")
        monkeypatch.setattr(egress_proxy, "resolve_and_pin", fake_pin)

        try:
            r, w = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
            w.write(f"CONNECT {host}:{closed_port} HTTP/1.1\r\n\r\n".encode())
            await w.drain()
            status = await asyncio.wait_for(r.readline(), timeout=5)
            assert b"403" in status
            w.close()
        finally:
            await proxy.stop()

        playwright_error = (
            "Unexpected error in _crawl_web (/app/crawl4ai/async_crawler_strategy.py):\n"
            "Error: Failed on navigating ACS-GOTO:\n"
            f"Page.goto: net::ERR_TUNNEL_CONNECTION_FAILED at https://{host}:{closed_port}/\n"
            f"Call log:\n  - navigating to \"https://{host}:{closed_port}/\"\n"
        )
        assert public_error_detail(playwright_error) == f"Crawl failed: {expected}"

    @pytest.mark.parametrize(
        ("host", "expected"),
        [
            ("refused.example", "net::ERR_CONNECTION_REFUSED"),
            ("[2001:db8::1]", "net::ERR_CONNECTION_REFUSED"),
            ("unresolvable.example", "net::ERR_NAME_NOT_RESOLVED"),
            ("internal.example", "destination_refused"),
        ],
    )
    async def test_dead_target_surfaces_its_own_code_not_the_tunnel_code_all_proxies_failed_shape(
        self, monkeypatch, host, expected
    ):
        """Regression: the "All proxies failed: ..." message shape produced when
        CrawlerRunConfig.max_retries >= 1 (async_crawler_strategy.py:816 ->
        async_webcrawler.py:677) carries no internal-error marker and no
        container path, so it takes public_error_detail's early-return branch.
        The tunnel-code swap must still fire there, otherwise a dead target
        surfaces the misleading ERR_TUNNEL_CONNECTION_FAILED verbatim. A policy
        refusal records destination_refused, so callers can stop."""
        from egress_broker import TargetUnresolvable
        from utils import public_error_detail

        monkeypatch.setattr(egress_proxy, "_dial_failures", type(egress_proxy._dial_failures)())
        proxy = PinningProxy()
        await proxy.start()
        closed = await asyncio.start_server(lambda r, w: None, "127.0.0.1", 0)
        closed_port = closed.sockets[0].getsockname()[1]
        closed.close()
        await closed.wait_closed()

        def fake_pin(url):
            if host == "unresolvable.example":
                raise TargetUnresolvable()
            if host == "internal.example":
                raise EgressBlocked()
            return PinnedTarget("https", host, closed_port, "127.0.0.1")
        monkeypatch.setattr(egress_proxy, "resolve_and_pin", fake_pin)

        try:
            r, w = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
            w.write(f"CONNECT {host}:{closed_port} HTTP/1.1\r\n\r\n".encode())
            await w.drain()
            status = await asyncio.wait_for(r.readline(), timeout=5)
            assert b"403" in status
            w.close()
        finally:
            await proxy.stop()

        # The path-B shape: str(RuntimeError(...)) prefixed with "All proxies
        # failed: ", clean of every marker and container path.
        playwright_line = (
            f"Page.goto: net::ERR_TUNNEL_CONNECTION_FAILED at https://{host}:{closed_port}/\n"
            f"Call log:\n  - navigating to \"https://{host}:{closed_port}/\"\n"
        )
        runtime_err = str(RuntimeError(f"Failed on navigating ACS-GOTO:\n{playwright_line}"))
        message = f"All proxies failed: {runtime_err}"

        assert public_error_detail(message) == f"Crawl failed: {expected}"


@pytest.mark.asyncio
class TestAbsoluteUriIpv6Literal:
    """Regression for the bracket-dropping resolve-URL reconstruction in
    ``_handle_absolute``.

    A plain-HTTP absolute-URI request to a bracketed IPv6 literal
    (``GET http://[2606:4700::1]/path``) must be tunneled for a global literal
    and rejected with 403 for a non-global literal. The bug rebuilt the URL
    handed to ``resolve_and_pin`` from ``urlsplit(target).hostname`` which
    strips the ``[]`` brackets, producing e.g. ``http://2606:4700::1:80`` that
    ``urlparse`` mis-parses (hostname becomes the first hex group, ``.port``
    raises ``ValueError``); the ``ValueError`` escaped the ``except
    EgressBlocked`` clause and the proxy closed the connection silently.
    """

    async def test_resolve_url_keeps_ipv6_brackets_and_tunnels(self, monkeypatch):
        """The URL handed to ``resolve_and_pin`` retains the IPv6 brackets so
        ``urlparse`` parses host+port correctly, the forwarded ``Host`` field is
        bracketed, and the request is tunneled."""
        sent = {}
        up_port = {"port": None}

        async def handle(reader, writer):
            request = await reader.read(65536)
            sent["request"] = request
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n"
                b"Connection: close\r\n\r\nhi"
            )
            await writer.drain()
            writer.close()
        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        up_port["port"] = server.sockets[0].getsockname()[1]

        seen = {}

        def fake_pin(url):
            seen["url"] = url
            return PinnedTarget("http", "2606:4700::1", up_port["port"], "127.0.0.1")
        monkeypatch.setattr(egress_proxy, "resolve_and_pin", fake_pin)

        proxy = PinningProxy()
        await proxy.start()
        try:
            r, w = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
            w.write(
                f"GET http://[2606:4700::1]:{up_port['port']}/path HTTP/1.1\r\n"
                f"Host: [2606:4700::1]\r\n\r\n".encode()
            )
            await w.drain()
            data = await asyncio.wait_for(r.read(200), timeout=5)
            assert b"200" in data
            w.close()
        finally:
            await proxy.stop()
            server.close()
            await server.wait_closed()
        # Pre-fix the recorded URL was 'http://2606:4700::1:<port>' (no
        # brackets), which urlparse mis-parses. The fix preserves the brackets.
        assert seen["url"] == f"http://[2606:4700::1]:{up_port['port']}"
        # The forwarded Host field must bracket the IPv6 literal so an origin
        # that validates Host does not reject the request. The port is appended
        # by the proxy, so check the bracketed host prefix only.
        assert b"Host: [2606:4700::1]" in sent["request"]

    async def test_global_ipv6_tunnels_through_real_resolve(self, monkeypatch):
        """End-to-end through the REAL ``resolve_and_pin`` (only DNS mocked): a
        global IPv6 literal pins to itself, the proxy dials the pinned IP (not
        a re-resolved hostname), and the response is tunneled. Pre-fix the
        unbracketed rebuilt URL raised ``ValueError`` inside ``resolve_and_pin``
        and the proxy closed silently."""
        import egress_broker
        up, up_port = await _fake_http_origin()

        def fake_getaddrinfo(host, port, *a, **k):
            if host == "2606:4700::1":
                return [(socket.AF_INET6, socket.SOCK_STREAM, 6, "",
                         (host, port, 0, 0))]
            raise OSError("no such host")
        monkeypatch.setattr(egress_broker.socket, "getaddrinfo", fake_getaddrinfo)

        real_open = asyncio.open_connection
        dialed = {}

        async def redirect_open(host, port, *a, **k):
            dialed["host"], dialed["port"] = host, port
            # The pinned IPv6 is not dialable offline; redirect to the origin.
            return await real_open("127.0.0.1", up_port)
        monkeypatch.setattr(egress_proxy.asyncio, "open_connection", redirect_open)

        proxy = PinningProxy()
        await proxy.start()
        try:
            r, w = await real_open(proxy.bound_host, proxy.bound_port)
            w.write(
                f"GET http://[2606:4700::1]:{up_port}/path HTTP/1.1\r\n"
                f"Host: [2606:4700::1]\r\n\r\n".encode()
            )
            await w.drain()
            data = await asyncio.wait_for(r.read(200), timeout=5)
            assert b"200" in data
            w.close()
        finally:
            await proxy.stop()
            up.close()
        # The proxy dialed the pinned IPv6 literal, never re-resolving the host.
        assert dialed["host"] == "2606:4700::1"
        assert dialed["port"] == up_port

    async def test_non_global_ipv6_returns_403_not_silent_close(self, monkeypatch):
        """End-to-end through the REAL ``resolve_and_pin`` (only DNS mocked): a
        non-global IPv6 literal (ULA ``fc00::/7``) must produce the recognizable
        403 Forbidden, not a silent connection close. Pre-fix the unbracketed
        rebuilt URL raised ``ValueError`` before the ``is_global`` check, so the
        proxy closed silently."""
        import egress_broker

        def fake_getaddrinfo(host, port, *a, **k):
            if host == "fc00::1":
                return [(socket.AF_INET6, socket.SOCK_STREAM, 6, "",
                         (host, port, 0, 0))]
            raise OSError("no such host")
        monkeypatch.setattr(egress_broker.socket, "getaddrinfo", fake_getaddrinfo)

        proxy = PinningProxy()
        await proxy.start()
        try:
            r, w = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
            w.write(b"GET http://[fc00::1]:80/path HTTP/1.1\r\n"
                    b"Host: [fc00::1]\r\n\r\n")
            await w.drain()
            status = await asyncio.wait_for(r.readline(), timeout=5)
            assert b"403" in status
            w.close()
        finally:
            await proxy.stop()


async def _fake_corporate_proxy(seen):
    """Minimal HTTP proxy: records the CONNECT request line, replies 200, then
    answers any tunneled bytes with TUNNEL-OK."""
    async def handle(reader, writer):
        line = await reader.readline()
        seen.append(line)
        while True:  # drain CONNECT headers
            h = await reader.readline()
            if h in (b"\r\n", b"\n", b""):
                break
        writer.write(b"HTTP/1.1 200 Connection established\r\nVia: fake\r\n\r\n")
        await writer.drain()
        await reader.read(65536)
        writer.write(b"TUNNEL-OK")
        await writer.drain()
        writer.close()
    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


@pytest.mark.asyncio
class TestUpstreamChaining:
    async def test_chained_connect_pins_ip_and_blocks_before_upstream(self, monkeypatch):
        """The chained-CONNECT security contract: the upstream receives the
        PINNED IP (never a hostname to resolve), its response headers do not
        leak into the tunnel, and a blocked target produces an opaque 403
        with zero upstream traffic."""
        seen = []
        corp, corp_port = await _fake_corporate_proxy(seen)
        monkeypatch.setenv("HTTPS_PROXY", f"http://127.0.0.1:{corp_port}")

        def fake_pin(url):
            if "internal.example" in url:
                raise EgressBlocked()
            return PinnedTarget("https", "good.example", 443, "203.0.113.7")
        monkeypatch.setattr(egress_proxy, "resolve_and_pin", fake_pin)

        proxy = PinningProxy()
        await proxy.start()
        try:
            r, w = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
            w.write(b"CONNECT good.example:443 HTTP/1.1\r\n\r\n")
            await w.drain()
            status = await asyncio.wait_for(r.readline(), timeout=5)
            assert b"200" in status
            await r.readline()  # blank line after the 200
            w.write(b"hello")
            await w.drain()
            body = await asyncio.wait_for(r.read(100), timeout=5)
            # Upstream's Via header must NOT leak into the tunnel.
            assert body == b"TUNNEL-OK"
            w.close()

            r, w = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
            w.write(b"CONNECT internal.example:443 HTTP/1.1\r\n\r\n")
            await w.drain()
            status = await asyncio.wait_for(r.readline(), timeout=5)
            assert b"403" in status
            w.close()
        finally:
            await proxy.stop()
            corp.close()
        # The upstream saw ONLY the pinned IP of the allowed target.
        assert seen == [b"CONNECT 203.0.113.7:443 HTTP/1.1\r\n"]

    async def test_chained_plain_http_pinned_absolute_form_no_smuggling(self, monkeypatch):
        """Plain HTTP via upstream: the request is re-issued in absolute form
        against the PINNED IP (no name for the upstream to resolve), carries
        Connection: close, and a reused client connection cannot smuggle a
        second, unvalidated request upstream."""
        lines = []

        async def handle(reader, writer):
            req = b""
            while b"\r\n\r\n" not in req:
                req += await reader.read(4096)
            lines.append(req)
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nhi")
            await writer.drain()
            writer.close()
        corp = await asyncio.start_server(handle, "127.0.0.1", 0)
        corp_port = corp.sockets[0].getsockname()[1]
        monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{corp_port}")

        def fake_pin(url):
            return PinnedTarget("http", "plain.example", 80, "203.0.113.7")
        monkeypatch.setattr(egress_proxy, "resolve_and_pin", fake_pin)

        proxy = PinningProxy()
        await proxy.start()
        try:
            r, w = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
            w.write(b"GET http://plain.example/ HTTP/1.1\r\n"
                    b"Host: plain.example\r\nConnection: keep-alive\r\n\r\n")
            await w.drain()
            first = await asyncio.wait_for(r.readuntil(b"\r\n\r\n"), timeout=5)
            first += await asyncio.wait_for(r.readexactly(2), timeout=5)
            assert b"200" in first and first.endswith(b"hi")
            # Attempt to smuggle an unvalidated request on the same connection.
            w.write(b"GET http://rebind.evil/ HTTP/1.1\r\nHost: rebind.evil\r\n\r\n")
            await w.drain()
            leftover = await asyncio.wait_for(r.read(200), timeout=5)
            assert leftover == b""  # upstream closed; nothing came back
            w.close()
        finally:
            await proxy.stop()
            corp.close()
        sent = b"".join(lines)
        assert sent.startswith(b"GET http://203.0.113.7:80/ HTTP/1.1\r\n")
        assert b"Connection: close" in sent
        assert b"keep-alive" not in sent
        assert b"rebind.evil" not in sent  # the smuggled request never got upstream

    async def test_no_proxy_ip_port_form_dials_direct_not_through_upstream(self, monkeypatch):
        """End-to-end regression for be18eb4: an ``IP:port`` NO_PROXY entry must
        cause the proxy to dial the pinned IP directly and not chain a CONNECT
        through the corporate upstream (the bug silently routed the request
        through the corporate proxy)."""
        up, up_port = await _fake_upstream()  # stand-in for the pinned IP
        corp_seen = []

        async def corp_handle(reader, writer):
            corp_seen.append(await reader.readline())
            writer.close()

        corp = await asyncio.start_server(corp_handle, "127.0.0.1", 0)
        corp_port = corp.sockets[0].getsockname()[1]
        monkeypatch.setenv("HTTPS_PROXY", f"http://127.0.0.1:{corp_port}")
        monkeypatch.setenv("NO_PROXY", f"127.0.0.1:{up_port}")  # IP:port form

        def fake_pin(url):
            return PinnedTarget("https", "good.example", up_port, "127.0.0.1")
        monkeypatch.setattr(egress_proxy, "resolve_and_pin", fake_pin)

        dialed = {}
        real_open = asyncio.open_connection

        async def spy_open(host, port, *a, **k):
            dialed["host"], dialed["port"] = host, port
            return await real_open(host, port, *a, **k)
        monkeypatch.setattr(egress_proxy.asyncio, "open_connection", spy_open)

        proxy = PinningProxy()
        await proxy.start()
        try:
            r, w = await real_open(proxy.bound_host, proxy.bound_port)
            w.write(f"CONNECT good.example:{up_port} HTTP/1.1\r\n\r\n".encode())
            await w.drain()
            status = await asyncio.wait_for(r.readline(), timeout=5)
            assert b"200" in status
            await r.readline()  # blank line after the 200
            w.write(b"hello")
            await w.drain()
            body = await asyncio.wait_for(r.read(100), timeout=5)
            assert b"UPSTREAM-OK" in body
            w.close()
        finally:
            await proxy.stop()
            up.close()
            corp.close()
        # Direct dial target was the pinned IP at the request port, NOT the
        # corporate proxy port.
        assert dialed["host"] == "127.0.0.1"
        assert dialed["port"] == up_port
        # Corporate proxy received zero CONNECT requests.
        assert corp_seen == []

    async def test_no_proxy_ip_port_mismatch_chains_through_upstream(self, monkeypatch):
        """The port scope on ``IP:port`` is honored end-to-end: a port mismatch
        must fall back to chaining through the corporate proxy (i.e. the bug
        fix must NOT over-broaden to ignore the port)."""
        up, up_port = await _fake_upstream()
        seen = []
        corp, corp_port = await _fake_corporate_proxy(seen)
        monkeypatch.setenv("HTTPS_PROXY", f"http://127.0.0.1:{corp_port}")
        monkeypatch.setenv("NO_PROXY", f"127.0.0.1:1")  # port != up_port

        def fake_pin(url):
            return PinnedTarget("https", "good.example", up_port, "127.0.0.1")
        monkeypatch.setattr(egress_proxy, "resolve_and_pin", fake_pin)

        proxy = PinningProxy()
        await proxy.start()
        try:
            r, w = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
            w.write(f"CONNECT good.example:{up_port} HTTP/1.1\r\n\r\n".encode())
            await w.drain()
            status = await asyncio.wait_for(r.readline(), timeout=5)
            assert b"200" in status
            await r.readline()
            w.write(b"hello")
            await w.drain()
            body = await asyncio.wait_for(r.read(100), timeout=5)
            assert body == b"TUNNEL-OK"
            w.close()
        finally:
            await proxy.stop()
            up.close()
            corp.close()
        # The corporate proxy DID receive a CONNECT to the pinned IP.
        assert seen == [f"CONNECT 127.0.0.1:{up_port} HTTP/1.1\r\n".encode()]


def test_upstream_proxy_env_parsing(monkeypatch):
    assert egress_proxy.upstream_proxy() is None
    monkeypatch.setenv("HTTP_PROXY", "http://192.168.180.254:56560")
    assert egress_proxy.upstream_proxy() == ("192.168.180.254", 56560, None)
    monkeypatch.setenv("HTTPS_PROXY", "http://user:p%40ss@10.0.0.1:8080")
    host, port, auth = egress_proxy.upstream_proxy()
    assert (host, port) == ("10.0.0.1", 8080)
    import base64
    assert base64.b64decode(auth.split(b" ")[-1].strip()) == b"user:p@ss"
    # scheme-aware selection: http targets prefer HTTP_PROXY
    assert egress_proxy.upstream_proxy("http") == ("192.168.180.254", 56560, None)
    monkeypatch.setenv("CRAWL4AI_UPSTREAM_PROXY", "proxy.corp:3128")
    assert egress_proxy.upstream_proxy() == ("proxy.corp", 3128, None)
    # whitespace-only env var means unset, not a proxy named "   "
    monkeypatch.setenv("CRAWL4AI_UPSTREAM_PROXY", "   ")
    monkeypatch.delenv("HTTP_PROXY")
    monkeypatch.delenv("HTTPS_PROXY")
    assert egress_proxy.upstream_proxy() is None
    # a junk/unsupported candidate falls through to a valid fallback
    monkeypatch.setenv("HTTP_PROXY", "http://good:3128")
    monkeypatch.setenv("HTTPS_PROXY", "http://")
    assert egress_proxy.upstream_proxy() == ("good", 3128, None)
    monkeypatch.setenv("HTTPS_PROXY", "https://tls-proxy.corp")  # unsupported scheme
    assert egress_proxy.upstream_proxy() == ("good", 3128, None)
    monkeypatch.delenv("CRAWL4AI_UPSTREAM_PROXY")
    monkeypatch.delenv("HTTP_PROXY")
    assert egress_proxy.upstream_proxy() is None  # https:// alone -> refused, not mis-dialed
    # non-latin-1 credentials must not raise (encoded as UTF-8)
    monkeypatch.setenv("HTTPS_PROXY", "http://u:%E5%AF%86%E7%A0%81@10.0.0.1:8080")
    assert egress_proxy.upstream_proxy()[2] is not None
    # NO_PROXY routing: suffix and CIDR entries force a direct dial
    pin = PinnedTarget("https", "site.corp.example", 443, "203.0.113.7")
    assert egress_proxy._use_upstream(pin) is not None
    monkeypatch.setenv("NO_PROXY", ".corp.example")
    assert egress_proxy._use_upstream(pin) is None
    monkeypatch.setenv("NO_PROXY", "203.0.113.0/24")
    assert egress_proxy._use_upstream(pin) is None
    monkeypatch.setenv("NO_PROXY", "site.corp.example:443")  # host:port form
    assert egress_proxy._use_upstream(pin) is None


def test_no_proxy_ip_port_forms_bypass_with_port_scoping(monkeypatch):
    """Regression for be18eb4: IP/CIDR/[IPv6] NO_PROXY entries with a trailing
    ``:port`` were silently ignored because the port-stripping logic that the
    same commit added was wired only into the hostname-suffix branch, not the
    IP/CIDR branch directly above it. ``IP:port`` / ``CIDR:port`` /
    ``[IPv6]:port`` entries must bypass the upstream proxy (and must honor the
    port scope, like ``host:port`` already did).
    """
    monkeypatch.setenv("HTTP_PROXY", "http://192.168.180.254:56560")
    proxy = ("192.168.180.254", 56560, None)
    pin4 = PinnedTarget("https", "site.corp.example", 443, "203.0.113.7")
    pin6 = PinnedTarget("https", "site.corp.example", 443, "2606:4700::1")
    pin6_loop = PinnedTarget("https", "localhost", 443, "::1")
    pin4_other = PinnedTarget("https", "site.example", 443, "198.51.100.5")

    def expect(entry, pin, want_bypass):
        monkeypatch.setenv("NO_PROXY", entry)
        got = egress_proxy._use_upstream(pin)
        return (got is None) == want_bypass, got

    # Bugs being fixed: port-scoped IP/CIDR/[IPv6] now bypass.
    ok, got = expect("203.0.113.7:443", pin4, True)
    assert ok, f"203.0.113.7:443 expected bypass, got {got}"
    ok, got = expect("203.0.113.0/24:443", pin4, True)
    assert ok, f"203.0.113.0/24:443 expected bypass, got {got}"
    ok, got = expect("[2606:4700::1]:443", pin6, True)
    assert ok, f"[2606:4700::1]:443 expected bypass, got {got}"
    ok, got = expect("[2606:4700::/32]:443", pin6, True)
    assert ok, f"[2606:4700::/32]:443 expected bypass, got {got}"

    # Port scope is honored: mismatched port does NOT bypass (uses upstream).
    ok, got = expect("203.0.113.7:444", pin4, False)
    assert ok, f"203.0.113.7:444 expected upstream, got {got}"
    ok, got = expect("203.0.113.0/24:444", pin4, False)
    assert ok, f"203.0.113.0/24:444 expected upstream, got {got}"
    ok, got = expect("[2606:4700::1]:444", pin6, False)
    assert ok, f"[2606:4700::1]:444 expected upstream, got {got}"
    ok, got = expect("[2606:4700::/32]:444", pin6, False)
    assert ok, f"[2606:4700::/32]:444 expected upstream, got {got}"

    # Controls preserved: bare IP / CIDR / IPv6 still bypass all ports.
    assert expect("203.0.113.7", pin4, True)[0]
    assert expect("203.0.113.0/24", pin4, True)[0]
    assert expect("2606:4700::1", pin6, True)[0]
    assert expect("2606:4700::/32", pin6, True)[0]
    assert expect("::1", pin6_loop, True)[0]

    # Bare IPv6 is not split on a trailing group as a faux port (be18eb4 would
    # have regressed this if ``rpartition(':')`` had been moved above the IP
    # branch naively).
    assert expect("2606:4700::1", pin6, True)[0]

    # IDNA-style / suffix and host:port still behave (existing behavior).
    assert expect(".corp.example", pin4, True)[0]
    assert expect("site.corp.example:443", pin4, True)[0]
    assert expect("site.corp.example:444", pin4, False)[0]

    # Bare-bracket IPv6 without :port remains a no-match (existing behavior).
    assert expect("[2606:4700::1]", pin6, False)[0]

    # A bare-IP / CIDR entry that parses but does NOT contain the pin IP must
    # NOT fall through to a hostname-suffix match (preserves the original
    # try/continue semantics of the IP branch).
    assert expect("10.0.0.0/8", pin4_other, False)[0]
    assert expect("1.2.3.4", pin4_other, False)[0]

    # Wildcard still bypasses everything.
    assert expect("*", pin4, True)[0]


class TestEnforceEgressWiring:
    def test_enforce_egress_sets_proxy(self, monkeypatch):
        import egress_broker
        from crawl4ai import BrowserConfig
        monkeypatch.setattr(egress_broker, "_EGRESS_PROXY_URL", "http://127.0.0.1:9999")
        b = BrowserConfig()
        egress_broker.enforce_egress(b)
        assert b.proxy_config is not None
        assert b.proxy_config.server == "http://127.0.0.1:9999"


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["CONNECT", "GET"])
async def test_temporary_dns_blocks_and_clears_permanent_code(monkeypatch, method):
    import egress_broker
    from utils import public_error_detail

    monkeypatch.setattr(egress_broker, "ALLOW_INTERNAL", False)
    monkeypatch.setattr(egress_proxy, "_dial_failures", type(egress_proxy._dial_failures)())
    error_number = socket.EAI_NONAME

    def unavailable(host, port, *args, **kwargs):
        raise socket.gaierror(error_number, "private resolver information")

    monkeypatch.setattr(socket, "getaddrinfo", unavailable)
    proxy = PinningProxy()
    await proxy.start()
    port = 443 if method == "CONNECT" else 80
    url = f"{'https' if method == 'CONNECT' else 'http'}://unavailable.example:{port}/"
    request = (
        f"CONNECT unavailable.example:{port} HTTP/1.1\r\n\r\n"
        if method == "CONNECT" else
        f"GET {url} HTTP/1.1\r\nHost: unavailable.example\r\n\r\n"
    ).encode()
    try:
        for error_number, expected in [
            (socket.EAI_NONAME, "net::ERR_NAME_NOT_RESOLVED"),
            (socket.EAI_AGAIN, None),
            (socket.EAI_AGAIN, None),
        ]:
            reader, writer = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
            try:
                writer.write(request)
                await writer.drain()
                response = await asyncio.wait_for(reader.read(), timeout=5)
            finally:
                writer.close()
                await writer.wait_closed()
            assert response == b"HTTP/1.1 403 Forbidden\r\nContent-Length: 11\r\n\r\nURL blocked"
            assert egress_proxy.tunnel_failure_code(url) == expected
            if expected is None:
                for prefix in ("Page.goto: ", "All proxies failed: Page.goto: "):
                    detail = public_error_detail(f"{prefix}net::ERR_TUNNEL_CONNECTION_FAILED at {url}")
                    assert "ERR_NAME_NOT_RESOLVED" not in detail
    finally:
        await proxy.stop()


@pytest.mark.asyncio
async def test_proxy_connection_cap_returns_503_and_reopens_after_close(monkeypatch):
    import errno
    from prometheus_client import REGISTRY

    ready = asyncio.Event()
    release = asyncio.Event()

    async def hold_upstream():
        async def handle(reader, writer):
            await reader.read(16)
            ready.set()
            await release.wait()
            writer.close()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        return server, server.sockets[0].getsockname()[1]

    up, up_port = await hold_upstream()
    monkeypatch.setattr(
        egress_proxy,
        "resolve_and_pin",
        lambda _url: PinnedTarget("https", "cap.example", up_port, "127.0.0.1"),
    )
    before = REGISTRY.get_sample_value(
        "crawl4ai_egress_proxy_rejections_total", {"reason": "capacity"}
    ) or 0.0
    proxy = PinningProxy(max_connections=1)
    await proxy.start()
    try:
        r1, w1 = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
        w1.write(f"CONNECT cap.example:{up_port} HTTP/1.1\r\n\r\n".encode())
        await w1.drain()
        assert b"200" in await asyncio.wait_for(r1.readline(), timeout=5)
        await r1.readline()
        w1.write(b"x")
        await w1.drain()
        await asyncio.wait_for(ready.wait(), timeout=5)

        assert REGISTRY.get_sample_value("crawl4ai_egress_proxy_connections_active") == 1.0
        assert (REGISTRY.get_sample_value("crawl4ai_egress_proxy_oldest_connection_age_seconds") or 0.0) >= 0.0

        r2, w2 = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
        try:
            w2.write(f"CONNECT cap.example:{up_port} HTTP/1.1\r\n\r\n".encode())
            await w2.drain()
            rejected = await asyncio.wait_for(r2.read(), timeout=5)
            assert rejected.startswith(b"HTTP/1.1 503 Service Unavailable")
        finally:
            w2.close()
            await w2.wait_closed()

        after = REGISTRY.get_sample_value(
            "crawl4ai_egress_proxy_rejections_total", {"reason": "capacity"}
        ) or 0.0
        assert after == before + 1.0

        release.set()
        w1.close()
        await w1.wait_closed()
        for _ in range(50):
            if REGISTRY.get_sample_value("crawl4ai_egress_proxy_connections_active") == 0.0:
                break
            await asyncio.sleep(0.02)
        assert REGISTRY.get_sample_value("crawl4ai_egress_proxy_connections_active") == 0.0

        r3, w3 = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
        try:
            w3.write(f"CONNECT cap.example:{up_port} HTTP/1.1\r\n\r\n".encode())
            await w3.drain()
            assert b"200" in await asyncio.wait_for(r3.readline(), timeout=5)
        finally:
            w3.close()
            await w3.wait_closed()
    finally:
        release.set()
        await proxy.stop()
        up.close()
        await up.wait_closed()
    assert REGISTRY.get_sample_value("crawl4ai_egress_proxy_connections_active") == 0.0
    assert REGISTRY.get_sample_value("crawl4ai_egress_proxy_oldest_connection_age_seconds") == 0.0
    assert errno.EMFILE > 0


@pytest.mark.asyncio
async def test_proxy_idle_tunnel_closes_while_active_tunnel_stays_open(monkeypatch):
    from prometheus_client import REGISTRY

    async def echo_upstream():
        async def handle(reader, writer):
            try:
                while data := await reader.read(64):
                    writer.write(data)
                    await writer.drain()
            finally:
                writer.close()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        return server, server.sockets[0].getsockname()[1]

    up, up_port = await echo_upstream()
    monkeypatch.setattr(
        egress_proxy,
        "resolve_and_pin",
        lambda _url: PinnedTarget("https", "idle.example", up_port, "127.0.0.1"),
    )
    before = REGISTRY.get_sample_value("crawl4ai_egress_proxy_idle_timeouts_total") or 0.0
    proxy = PinningProxy(idle_timeout_s=0.15)
    await proxy.start()
    try:
        r_idle, w_idle = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
        r_active, w_active = await asyncio.open_connection(proxy.bound_host, proxy.bound_port)
        try:
            for r, w in ((r_idle, w_idle), (r_active, w_active)):
                w.write(f"CONNECT idle.example:{up_port} HTTP/1.1\r\n\r\n".encode())
                await w.drain()
                assert b"200" in await asyncio.wait_for(r.readline(), timeout=5)
                await r.readline()

            for _ in range(4):
                await asyncio.sleep(0.06)
                w_active.write(b"ping")
                await w_active.drain()
                assert await asyncio.wait_for(r_active.readexactly(4), timeout=2) == b"ping"

            assert await asyncio.wait_for(r_idle.read(), timeout=2) == b""
            after = REGISTRY.get_sample_value("crawl4ai_egress_proxy_idle_timeouts_total") or 0.0
            assert after >= before + 1.0
        finally:
            w_idle.close()
            w_active.close()
            await w_idle.wait_closed()
            await w_active.wait_closed()
    finally:
        await proxy.stop()
        up.close()
        await up.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["CONNECT", "GET"])
async def test_dial_emfile_returns_503_and_preserves_errno_telemetry(monkeypatch, method):
    import errno
    from prometheus_client import REGISTRY

    monkeypatch.setattr(egress_proxy, "_dial_failures", type(egress_proxy._dial_failures)())
    monkeypatch.setattr(egress_proxy, "_dial_telemetry", type(egress_proxy._dial_telemetry)())
    port = 443 if method == "CONNECT" else 80
    scheme = "https" if method == "CONNECT" else "http"
    url = f"{scheme}://emfile.example:{port}/"
    monkeypatch.setattr(
        egress_proxy,
        "resolve_and_pin",
        lambda _url: PinnedTarget(scheme, "emfile.example", port, "127.0.0.1"),
    )

    async def raise_emfile(*args, **kwargs):
        raise OSError(errno.EMFILE, "Too many open files")

    # Use a real client socket opened before patching asyncio.open_connection.
    raw_open = asyncio.open_connection
    monkeypatch.setattr(asyncio, "open_connection", raise_emfile)
    before = REGISTRY.get_sample_value(
        "crawl4ai_egress_proxy_rejections_total", {"reason": "fd_exhausted"}
    ) or 0.0
    proxy = PinningProxy()
    await proxy.start()
    try:
        reader, writer = await raw_open(proxy.bound_host, proxy.bound_port)
        try:
            req = (
                f"CONNECT emfile.example:{port} HTTP/1.1\r\n\r\n"
                if method == "CONNECT"
                else f"GET {url} HTTP/1.1\r\nHost: emfile.example\r\n\r\n"
            ).encode()
            writer.write(req)
            await writer.drain()
            response = await asyncio.wait_for(reader.read(), timeout=5)
        finally:
            writer.close()
            await writer.wait_closed()
        assert response.startswith(b"HTTP/1.1 503 Service Unavailable")
        assert b"403" not in response
        telemetry = egress_proxy.tunnel_failure_telemetry(url)
        assert telemetry is not None
        assert telemetry["reason"] == "fd_exhausted"
        assert telemetry["errno"] == errno.EMFILE
        after = REGISTRY.get_sample_value(
            "crawl4ai_egress_proxy_rejections_total", {"reason": "fd_exhausted"}
        ) or 0.0
        assert after == before + 1.0
    finally:
        await proxy.stop()
