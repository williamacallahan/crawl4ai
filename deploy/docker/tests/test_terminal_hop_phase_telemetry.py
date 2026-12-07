"""Regression tests for hop, phase, and reason telemetry on egress proxy and /md terminal logs."""

import asyncio
import logging
from types import SimpleNamespace

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
from starlette.testclient import TestClient

from crawl4ai.models import CrawlResult


def _auth_headers():
    from auth import create_access_token

    return {"Authorization": f"Bearer {create_access_token({'sub': 'telemetry@example.com'})}"}


def _record_of(caplog, logger_name, needle):
    return [
        record.message
        for record in caplog.records
        if record.name == logger_name and needle in record.message
    ]


def _field_map(message: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for token in message.split():
        if "=" in token:
            key, value = token.split("=", 1)
            fields[key] = value
    return fields


def test_pinning_proxy_upstream_connect_407_records_sanitized_hop_telemetry(monkeypatch, caplog):
    import egress_proxy
    from egress_broker import PinnedTarget

    egress_proxy._dial_failures.clear()
    egress_proxy._dial_telemetry.clear()
    monkeypatch.setattr(
        egress_proxy,
        "resolve_and_pin",
        lambda _url: PinnedTarget("https", "secret-host.example", 443, "93.184.216.34"),
    )
    monkeypatch.setenv("HTTPS_PROXY", "http://user:secretpass@127.0.0.1:8888")

    async def exercise():
        proxy = egress_proxy.PinningProxy()
        client_reader = asyncio.StreamReader()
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

        client_reader.feed_data(
            b"CONNECT secret-host.example:443 HTTP/1.1\r\n"
            b"Host: secret-host.example:443\r\n"
            b"Proxy-Authorization: Basic c2VjcmV0OnBhc3M=\r\n\r\n"
        )
        client_reader.feed_eof()

        async def stub_dial(_pin, _port):
            raise egress_proxy._UpstreamConnectError(407, "upstream proxy refused CONNECT")

        monkeypatch.setattr(proxy, "_dial", stub_dial)
        await proxy._handle(client_reader, CaptureWriter())
        return bytes(written)

    caplog.set_level(logging.WARNING, logger="crawl4ai.egress")
    response = asyncio.run(exercise())
    assert b"403 Forbidden" in response

    url = "https://secret-host.example/private?key=abc"
    assert egress_proxy.tunnel_failure_telemetry(url) == {
        "reason": "err_unexpected_proxy_auth",
        "hop": "upstream_proxy",
        "phase": "proxy_connect",
        "proxy_route": "upstream_proxy",
        "proxy_connect_status": 407,
    }
    assert egress_proxy.tunnel_failure_code(url) == "net::ERR_UNEXPECTED_PROXY_AUTH"
    warnings = _record_of(caplog, "crawl4ai.egress", "hop=upstream_proxy")
    assert len(warnings) >= 1
    assert any(
        "phase=proxy_connect" in msg
        and "proxy_route=upstream_proxy" in msg
        and "proxy_connect_status=407" in msg
        for msg in warnings
    )
    assert all(
        secret not in msg
        for msg in warnings
        for secret in ("secret-host.example", "secretpass", "c2VjcmV0", "Proxy-Authorization")
    )


def test_sync_md_502_after_redirect_emits_hop_phase_and_redirect_count_without_leaks(
    server_module, monkeypatch, caplog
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
    monkeypatch.setattr(server_module, "validate_url_destination", lambda _url: None)

    async def fail_redirect(_cfg):
        async def arun(*_args, **_kwargs):
            return CrawlResult(
                url="https://seed.example/start?secret=seedtoken",
                redirected_url="https://cdn.redirected.test/final?token=topsecret",
                html="",
                success=False,
                error_message="Page.goto: net::ERR_TUNNEL_CONNECTION_FAILED at https://seed.example/start?secret=seedtoken",
                failure_telemetry={
                    "phase": "navigation",
                    "failed_request_url": "https://cdn.redirected.test/final?token=topsecret",
                    "redirect_hops": 1,
                },
            )

        return SimpleNamespace(arun=arun)

    monkeypatch.setattr(crawler_pool, "_get_admitted_crawler", fail_redirect)
    caplog.set_level(logging.INFO, logger=server_module.logger.name)
    caplog.clear()

    client = TestClient(server_module.app, raise_server_exceptions=False)
    response = client.post(
        "/md",
        headers=_auth_headers(),
        json={"url": "https://seed.example/start?secret=seedtoken", "f": "raw"},
    )

    assert response.status_code == 502
    body = response.json()
    assert body["detail"] == f"Crawl failed: net::ERR_CONNECTION_REFUSED (correlation_id={body['correlation_id']})"
    assert "correlation_id" in body
    for forbidden in ("https://", "seed.example", "cdn.redirected.test", "topsecret", "seedtoken"):
        assert forbidden not in body["detail"]

    terminal_logs = _record_of(caplog, server_module.logger.name, "event=md_terminal")
    assert len(terminal_logs) == 1
    fields = _field_map(terminal_logs[0])
    assert fields["status"] == "502"
    assert fields["outcome"] == "crawl_failure"
    assert fields["reason"] == "err_connection_refused"
    assert fields["hop"] == "target"
    assert fields["phase"] == "connect"
    assert fields["proxy_route"] == "egress_proxy"
    assert fields["redirect_hops"] == "1"
    assert fields["correlation_id"] == body["correlation_id"]
    for forbidden in ("https://", "seed.example", "cdn.redirected.test", "topsecret", "seedtoken"):
        assert forbidden not in terminal_logs[0]


@pytest.mark.parametrize(
    ("setup_kind", "expected_status", "expected_fields"),
    [
        (
            "upstream_proxy_407",
            502,
            {
                "reason": "err_unexpected_proxy_auth",
                "hop": "upstream_proxy",
                "phase": "proxy_connect",
                "proxy_route": "upstream_proxy",
                "proxy_connect_status": "407",
            },
        ),
        (
            "tls_sni",
            502,
            {
                "reason": "err_ssl_unrecognized_name_alert",
                "hop": "target",
                "phase": "tls",
            },
        ),
        (
            "empty_502",
            502,
            {
                "reason": "target_http_error",
                "hop": "target",
                "phase": "html_capture",
            },
        ),
        (
            "empty_200",
            502,
            {
                "reason": "empty_response",
                "hop": "target",
                "phase": "html_capture",
            },
        ),
        (
            "body_wait_timeout",
            504,
            {
                "reason": "page_timeout",
                "hop": "target",
                "phase": "body_wait",
            },
        ),
        (
            "network_timeout",
            502,
            {
                "reason": "err_timed_out",
                "hop": "target",
                "phase": "navigation",
            },
        ),
    ],
)
def test_sync_md_error_emits_expected_reason_hop_and_phase(
    server_module, monkeypatch, caplog, setup_kind, expected_status, expected_fields
):
    import api
    import crawler_pool
    import egress_proxy

    egress_proxy._dial_failures.clear()
    egress_proxy._dial_telemetry.clear()
    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(server_module, "validate_url_destination", lambda _url: None)

    async def admit(_cfg):
        async def arun(*_args, **_kwargs):
            if setup_kind == "upstream_proxy_407":
                return CrawlResult(
                    url="https://blocked-proxy.example/path",
                    html="",
                    success=False,
                    error_message="Page.goto: net::ERR_UNEXPECTED_PROXY_AUTH",
                    failure_telemetry={
                        "reason": "err_unexpected_proxy_auth",
                        "hop": "upstream_proxy",
                        "phase": "proxy_connect",
                        "proxy_route": "upstream_proxy",
                        "proxy_connect_status": 407,
                    },
                )
            if setup_kind == "tls_sni":
                return CrawlResult(
                    url="https://tls-bad.example/path",
                    html="",
                    success=False,
                    error_message="Page.goto: net::ERR_SSL_UNRECOGNIZED_NAME_ALERT",
                    failure_telemetry={"phase": "tls"},
                )
            if setup_kind == "empty_502":
                return CrawlResult(
                    url="https://origin-502.example/",
                    html="",
                    success=False,
                    status_code=502,
                    error_message="Empty HTML returned from https://origin-502.example/?token=xyz",
                    failure_telemetry={"phase": "html_capture", "status_code": 502},
                )
            if setup_kind == "empty_200":
                return CrawlResult(
                    url="https://empty-200.example/",
                    html="",
                    success=False,
                    status_code=200,
                    error_message="Empty HTML returned from https://empty-200.example/",
                    failure_telemetry={"phase": "html_capture", "status_code": 200},
                )
            if setup_kind == "body_wait_timeout":
                err = asyncio.TimeoutError("Page timeout after 15000ms")
                err.failure_telemetry = {"phase": "body_wait", "hop": "target"}
                raise err
            return CrawlResult(
                url="https://timeout-nav.example/",
                html="",
                success=False,
                error_message="Page.goto: net::ERR_TIMED_OUT",
                failure_telemetry={"phase": "navigation"},
            )

        return SimpleNamespace(arun=arun)

    monkeypatch.setattr(crawler_pool, "_get_admitted_crawler", admit)
    caplog.set_level(logging.INFO, logger=server_module.logger.name)
    caplog.clear()

    client = TestClient(server_module.app, raise_server_exceptions=False)
    response = client.post(
        "/md",
        headers=_auth_headers(),
        json={"url": "https://example.com/", "f": "raw"},
    )
    assert response.status_code == expected_status

    terminal_logs = _record_of(caplog, server_module.logger.name, "event=md_terminal")
    assert len(terminal_logs) == 1
    assert f" reason={expected_fields['reason']} " in terminal_logs[0]
    fields = _field_map(terminal_logs[0])
    assert fields["status"] == str(expected_status)
    for key, value in expected_fields.items():
        assert fields.get(key) == value, f"{setup_kind}: expected {key}={value}, got {terminal_logs[0]}"
    assert "token=xyz" not in terminal_logs[0]


def test_sync_md_llm_filter_empty_and_redis_unavailable_emit_telemetry(
    server_module, monkeypatch, caplog
):
    import contextlib
    import api
    import crawler_pool
    import llm_broker

    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(server_module, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(
        llm_broker,
        "resolve_llm",
        lambda *_a, **_k: {"provider": "test/model", "api_token": "tok", "base_url": None, "temperature": 0.0, "extra_args": {}},
    )

    @contextlib.asynccontextmanager
    async def noop_permit(*_args, **_kwargs):
        yield

    monkeypatch.setattr(api, "llm_permit", noop_permit)

    async def admit(_cfg):
        async def arun(*_args, **_kwargs):
            return CrawlResult(
                url="https://example.com/",
                html="<html><body><p>Hello world</p></body></html>",
                cleaned_html="<p>Hello world</p>",
                success=True,
                status_code=200,
                markdown=SimpleNamespace(raw_markdown="Hello world"),
            )

        return SimpleNamespace(arun=arun)

    async def empty_completion(**_kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=""))])

    monkeypatch.setattr(crawler_pool, "_get_admitted_crawler", admit)
    monkeypatch.setattr(api, "aperform_completion_with_backoff", empty_completion)
    caplog.set_level(logging.INFO, logger=server_module.logger.name)
    caplog.clear()

    client = TestClient(server_module.app, raise_server_exceptions=False)
    response = client.post(
        "/md",
        headers=_auth_headers(),
        json={"url": "https://example.com/", "f": "llm", "q": "summarize"},
    )
    assert response.status_code == 502
    logs = _record_of(caplog, server_module.logger.name, "event=md_terminal")
    assert len(logs) == 1
    fields = _field_map(logs[0])
    assert fields["reason"] == "llm_filter_empty"
    assert fields["hop"] == "llm_filter"
    assert fields["phase"] == "markdown_filter"

    async def redis_down(*_args, **_kwargs):
        raise RedisConnectionError("redis connection refused")

    monkeypatch.setattr(api, "handle_markdown_request", redis_down)
    monkeypatch.setattr(server_module, "handle_markdown_request", redis_down)
    caplog.clear()
    response_503 = client.post(
        "/md",
        headers=_auth_headers(),
        json={"url": "https://example.com/", "f": "raw"},
    )
    assert response_503.status_code == 503
    logs_503 = _record_of(caplog, server_module.logger.name, "event=md_terminal")
    assert len(logs_503) == 1
    fields_503 = _field_map(logs_503[0])
    assert fields_503["reason"] == "redis_unavailable"
    assert fields_503["hop"] == "redis"
    assert fields_503["phase"] == "queue"


def test_md_terminal_client_cancelled_is_not_duplicated_and_has_no_failure_hop_phase(
    server_module, caplog
):
    from md_terminal import MarkdownTerminalMiddleware

    async def exercise():
        async def inner(_scope, receive, _send):
            await receive()
            raise asyncio.CancelledError

        app = MarkdownTerminalMiddleware(
            inner,
            emit=lambda *fields: server_module._log_markdown_terminal(*fields),
            correlation=lambda _scope: (None, None),
        )
        msgs = [{"type": "http.disconnect"}]

        async def receive():
            return msgs.pop(0) if msgs else {"type": "http.disconnect"}

        async def send(_msg):
            return None

        with pytest.raises(asyncio.CancelledError):
            await app({"type": "http", "path": "/md", "headers": []}, receive, send)

    caplog.set_level(logging.INFO, logger=server_module.logger.name)
    caplog.clear()
    asyncio.run(exercise())
    logs = _record_of(caplog, server_module.logger.name, "event=md_terminal")
    assert len(logs) == 1
    assert "status=499 outcome=client_cancelled " in logs[0]
    for absent in ("reason=", "hop=", "phase="):
        assert absent not in logs[0]
