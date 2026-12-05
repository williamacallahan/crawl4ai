"""A destination the egress policy refuses is a distinct outcome, not a tunnel error."""

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import egress_proxy
from api import MarkdownFailure, _raise_for_crawl_failure
from egress_broker import (
    DESTINATION_REFUSED,
    EgressBlocked,
    TargetResolutionUnavailable,
    TargetUnresolvable,
    is_policy_refusal,
)
from utils import DestinationRefusedError, failure_reason, validate_url_destination

TUNNEL_ERROR = (
    "Error: Failed on navigating ACS-GOTO:\n"
    "Page.goto: net::ERR_TUNNEL_CONNECTION_FAILED at https://refused.example:443/\n"
)


@pytest.mark.parametrize(
    ("error", "refused"),
    [
        (EgressBlocked(), True),
        (TargetUnresolvable(), False),
        (TargetResolutionUnavailable(), False),
        (ConnectionRefusedError(), False),
    ],
)
def test_only_a_policy_block_is_a_refusal(error, refused):
    assert is_policy_refusal(error) is refused


@pytest.mark.parametrize(
    ("error", "recorded"),
    [
        (EgressBlocked(), DESTINATION_REFUSED),
        (TargetUnresolvable(), "net::ERR_NAME_NOT_RESOLVED"),
        (TargetResolutionUnavailable(), None),
    ],
)
def test_proxy_records_a_refusal_apart_from_dead_targets(monkeypatch, error, recorded):
    monkeypatch.setattr(egress_proxy, "_dial_failures", type(egress_proxy._dial_failures)())
    egress_proxy._record_dial_outcome("refused.example", 443, error)
    assert egress_proxy.tunnel_failure_code("https://refused.example/") == recorded


def test_refused_navigation_is_a_400_with_a_code_not_a_bad_gateway(monkeypatch):
    monkeypatch.setattr(egress_proxy, "_dial_failures", type(egress_proxy._dial_failures)())
    egress_proxy._record_dial_outcome("refused.example", 443, EgressBlocked())
    result = SimpleNamespace(success=False, error_message=TUNNEL_ERROR)
    with pytest.raises(DestinationRefusedError) as raised:
        _raise_for_crawl_failure(result, url="https://refused.example/", correlate_error=True)
    assert raised.value.status_code == 400
    assert raised.value.code == DESTINATION_REFUSED
    assert MarkdownFailure(raised.value, SimpleNamespace(
        html_truncated=False, html_original_bytes=None, markdown=None
    )).code == DESTINATION_REFUSED


def test_a_dead_target_stays_a_retryable_bad_gateway(monkeypatch):
    monkeypatch.setattr(egress_proxy, "_dial_failures", type(egress_proxy._dial_failures)())
    egress_proxy._record_dial_outcome("refused.example", 443, ConnectionRefusedError())
    result = SimpleNamespace(success=False, error_message=TUNNEL_ERROR)
    with pytest.raises(HTTPException) as raised:
        _raise_for_crawl_failure(result)
    assert raised.value.status_code == 502
    assert not isinstance(raised.value, DestinationRefusedError)


def test_a_bare_tunnel_error_stays_a_bad_gateway(monkeypatch):
    monkeypatch.setattr(egress_proxy, "_dial_failures", type(egress_proxy._dial_failures)())
    result = SimpleNamespace(success=False, error_message=TUNNEL_ERROR)
    with pytest.raises(HTTPException) as raised:
        _raise_for_crawl_failure(result)
    assert raised.value.status_code == 502


def test_terminal_reason_names_the_refusal():
    assert failure_reason(f"Crawl failed: {DESTINATION_REFUSED}", 400) == DESTINATION_REFUSED


@pytest.mark.parametrize(
    ("error", "code"),
    [(EgressBlocked(), DESTINATION_REFUSED), (TargetUnresolvable(), None)],
)
def test_up_front_refusal_carries_the_code_and_a_dead_name_does_not(monkeypatch, error, code):
    import egress_broker
    import utils

    def refuse(url):
        raise error

    monkeypatch.setattr(utils, "ALLOW_INTERNAL_URLS", False)
    monkeypatch.setattr(egress_broker, "resolve_and_pin", refuse)
    with pytest.raises(HTTPException) as raised:
        validate_url_destination("https://refused.example/")
    assert raised.value.status_code == 400
    assert getattr(raised.value, "code", None) == code


def test_http_body_carries_the_code(stock_client, monkeypatch):
    import api
    from auth import create_access_token

    def refuse(url):
        raise DestinationRefusedError("URL blocked (SSRF protection): URL blocked")

    monkeypatch.setattr(api, "validate_url_destination", refuse)
    token = create_access_token({"sub": "test@example.com"})
    response = stock_client.post(
        "/md", json={"url": "https://refused.example/"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 400
    assert response.json()["code"] == DESTINATION_REFUSED
