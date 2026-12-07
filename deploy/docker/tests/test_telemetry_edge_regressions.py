"""Regression tests for hop/phase refinement, upstream TCP failures, and stream telemetry."""

import asyncio
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from crawl4ai.async_configs import BrowserConfig, CrawlerRunConfig
from crawl4ai.async_crawler_strategy import AsyncPlaywrightCrawlerStrategy
from crawl4ai.models import CrawlResult


def _wire_page(page: MagicMock) -> None:
    listeners: dict[str, list] = {}
    page.on = MagicMock(side_effect=lambda e, h: listeners.setdefault(e, []).append(h))
    page.remove_listener = MagicMock(
        side_effect=lambda e, h: listeners.get(e, []).remove(h) if h in listeners.get(e, []) else None
    )
    page.main_frame = MagicMock()
    page.viewport_size = {"width": 800, "height": 600}
    page.context.browser.contexts = []
    page.context.new_cdp_session = AsyncMock(
        return_value=MagicMock(send=AsyncMock(), detach=AsyncMock())
    )


def test_strategy_initial_target_navigation_refines_to_tls_dns_and_browser_pool():
    from crawler_pool import BrowserCapacityError
    from utils import resolve_failure_telemetry

    async def run_tls_and_dns():
        results = []
        for err_msg in (
            "Page.goto: net::ERR_SSL_UNRECOGNIZED_NAME_ALERT at https://tls-bad.example/",
            "Page.goto: net::ERR_NAME_NOT_RESOLVED at https://nxdomain.example/",
        ):
            page = MagicMock()
            _wire_page(page)
            page.goto = AsyncMock(side_effect=RuntimeError(err_msg))
            strategy = AsyncPlaywrightCrawlerStrategy(
                browser_config=BrowserConfig(headless=True, text_mode=True),
                logger=MagicMock(),
            )
            strategy.browser_manager = MagicMock()
            strategy.browser_manager.get_page = AsyncMock(return_value=(page, page.context))
            strategy.browser_manager.release_page_with_context = AsyncMock()
            with pytest.raises(RuntimeError) as exc_info:
                await strategy._crawl_web("https://example.test/", CrawlerRunConfig(page_timeout=5000))
            results.append((err_msg, exc_info.value.failure_telemetry))
        return results

    (tls_msg, tls_ft), (dns_msg, dns_ft) = asyncio.run(run_tls_and_dns())
    tls_resolved = resolve_failure_telemetry(raw_message=tls_msg, failure_telemetry=tls_ft)
    assert tls_resolved["reason"] == "err_ssl_unrecognized_name_alert"
    assert tls_resolved["hop"] == "target"
    assert tls_resolved["phase"] == "tls"

    dns_resolved = resolve_failure_telemetry(raw_message=dns_msg, failure_telemetry=dns_ft)
    assert dns_resolved["reason"] == "err_name_not_resolved"
    assert dns_resolved["hop"] == "dns"
    assert dns_resolved["phase"] == "resolve"

    pool_err = BrowserCapacityError("No browser capacity")
    pool_err.failure_telemetry = {"hop": "target", "phase": "admit_page"}
    pool_resolved = resolve_failure_telemetry(
        raw_message=str(pool_err), error=pool_err, failure_telemetry=pool_err.failure_telemetry
    )
    assert pool_resolved["reason"] == "browser_capacity"
    assert pool_resolved["hop"] == "browser_pool"
    assert pool_resolved["phase"] == "admit_page"


def test_resolve_failure_telemetry_allows_egress_proxy_hop_override():
    import time
    import egress_proxy
    from utils import resolve_failure_telemetry

    egress_proxy._dial_failures.clear()
    egress_proxy._dial_telemetry.clear()
    key = ("cdn.example", 443)
    now = time.monotonic()
    egress_proxy._dial_failures[key] = ("net::ERR_TUNNEL_CONNECTION_FAILED", now)
    egress_proxy._dial_telemetry[key] = (
        {
            "reason": "err_tunnel_connection_failed",
            "hop": "egress_proxy",
            "phase": "connect",
            "proxy_route": "egress_proxy",
        },
        now,
    )
    resolved = resolve_failure_telemetry(
        raw_message="Page.goto: net::ERR_TUNNEL_CONNECTION_FAILED at https://seed.example/",
        failure_telemetry={
            "hop": "target",
            "phase": "navigation",
            "failed_request_url": "https://cdn.example/",
        },
    )
    assert resolved["hop"] == "egress_proxy"
    assert resolved["phase"] == "connect"


@pytest.mark.parametrize("method", ["CONNECT", "GET"])
@pytest.mark.parametrize(
    "transport_err",
    [ConnectionRefusedError("upstream refused"), asyncio.TimeoutError("upstream timed out")],
)
def test_upstream_proxy_tcp_failure_records_proxy_connection_failed_not_target(
    monkeypatch, method, transport_err
):
    import egress_proxy
    from egress_broker import PinnedTarget
    from utils import public_error_detail

    egress_proxy._dial_failures.clear()
    egress_proxy._dial_telemetry.clear()
    monkeypatch.setattr(
        egress_proxy,
        "resolve_and_pin",
        lambda _url: PinnedTarget(
            "https" if method == "CONNECT" else "http",
            "target.example",
            443 if method == "CONNECT" else 80,
            "93.184.216.34",
        ),
    )
    monkeypatch.setenv("HTTP_PROXY", "http://user:secretpass@127.0.0.1:8888")
    monkeypatch.setenv("HTTPS_PROXY", "http://user:secretpass@127.0.0.1:8888")

    async def exercise():
        proxy = egress_proxy.PinningProxy()
        reader = asyncio.StreamReader()
        written = bytearray()

        class CaptureWriter:
            def write(self, data):
                written.extend(data)

            async def drain(self):
                return None

            def close(self):
                return None

            def is_closing(self):
                return False

            async def wait_closed(self):
                return None

            def get_extra_info(self, *_args):
                return ("127.0.0.1", 0)

        if method == "CONNECT":
            reader.feed_data(b"CONNECT target.example:443 HTTP/1.1\r\nHost: target.example:443\r\n\r\n")
        else:
            reader.feed_data(b"GET http://target.example/path HTTP/1.1\r\nHost: target.example\r\n\r\n")
        reader.feed_eof()

        async def fail_dial(*_args, **_kwargs):
            raise transport_err

        if method == "CONNECT":
            monkeypatch.setattr(proxy, "_dial", fail_dial)
        else:
            monkeypatch.setattr(egress_proxy.asyncio, "open_connection", fail_dial)
        await proxy._handle(reader, CaptureWriter())
        return bytes(written)

    response = asyncio.run(exercise())
    assert b"403 Forbidden" in response
    url = "https://target.example/path" if method == "CONNECT" else "http://target.example/path"
    assert egress_proxy.tunnel_failure_code(url) == "net::ERR_PROXY_CONNECTION_FAILED"
    assert egress_proxy.tunnel_failure_telemetry(url) == {
        "reason": "err_proxy_connection_failed",
        "hop": "upstream_proxy",
        "phase": "proxy_connect",
        "proxy_route": "upstream_proxy",
    }
    assert public_error_detail(f"Page.goto: net::ERR_TUNNEL_CONNECTION_FAILED at {url}") == (
        "Crawl failed: net::ERR_PROXY_CONNECTION_FAILED"
    )


def test_stream_results_forwards_failure_telemetry_to_public_crawl_error(monkeypatch, caplog):
    import api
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

    async def results_gen():
        yield CrawlResult(
            url="https://seed.example/start",
            redirected_url="https://cdn.redirected.test/doc",
            html="",
            success=False,
            error_message=(
                "Unexpected error in _crawl_web at line 10 (/app/crawl4ai/async_crawler_strategy.py): "
                "Page.goto: net::ERR_TUNNEL_CONNECTION_FAILED at https://seed.example/start"
            ),
            failure_telemetry={
                "phase": "navigation",
                "failed_request_url": "https://cdn.redirected.test/doc",
                "redirect_hops": 1,
            },
        )

    async def collect():
        chunks = []
        async for chunk in api.stream_results(None, results_gen(), "req_stream_1"):
            chunks.append(json.loads(chunk.decode()))
        return chunks

    caplog.set_level(logging.WARNING, logger="utils")
    caplog.clear()
    chunks = asyncio.run(collect())
    error_msg = chunks[0]["error_message"]
    assert error_msg.startswith("Crawl failed: net::ERR_CONNECTION_REFUSED (correlation_id=")
    assert any(
        "hop=target" in r.message
        and "phase=connect" in r.message
        and "proxy_route=egress_proxy" in r.message
        and "redirect_hops=1" in r.message
        for r in caplog.records
        if r.name == "utils"
    )


def test_handle_markdown_timeout_wrapper_does_not_mutate_exception_telemetry(monkeypatch):
    import api
    import crawler_pool

    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    original_ft = {"hop": "target", "phase": "body_wait"}

    async def admit(_cfg):
        async def arun(*_args, **_kwargs):
            err = asyncio.TimeoutError("Page timeout after 15000ms")
            err.failure_telemetry = original_ft
            raise err

        return SimpleNamespace(arun=arun)

    monkeypatch.setattr(crawler_pool, "_get_admitted_crawler", admit)
    with pytest.raises(Exception) as exc_info:
        asyncio.run(api.handle_markdown_request(None, "https://example.com/", "raw", None, None, {
            "crawler": {"base_config": {}, "browser": {"kwargs": {}}, "timeouts": {}},
            "security": {},
        }))
    assert exc_info.value.failure_telemetry["reason"] == "page_timeout"
    assert "reason" not in original_ft
