"""
R3 egress-broker behavioral tests (fully offline via the conftest DNS fixtures).

One rule: reject any resolved IP where not ip.is_global, on every transition
form (v4-mapped / NAT64 / 6to4 / v4-compat). Resolve once and pin, so DNS
rebinding never reaches the second (internal) answer. Errors are opaque.
"""

import socket

import pytest

from egress_broker import (
    EgressBlocked,
    check_redirect,
    is_forbidden_ip,
    resolve_and_pin,
)

pytestmark = pytest.mark.posture


class TestForbiddenIp:
    @pytest.mark.parametrize("ip", [
        "127.0.0.1", "169.254.169.254", "10.0.0.5", "192.168.1.1",
        "172.16.0.1", "100.64.0.1", "0.0.0.0",
        "::1", "::", "fc00::1", "fe80::1",
        "::ffff:127.0.0.1",          # v4-mapped loopback
        "::ffff:169.254.169.254",    # v4-mapped metadata
        "64:ff9b::a9fe:a9fe",        # NAT64 -> 169.254.169.254
        "2002:a9fe:a9fe::1",         # 6to4 embedding 169.254.169.254
    ])
    def test_internal_forms_forbidden(self, ip):
        assert is_forbidden_ip(ip) is True

    @pytest.mark.parametrize("ip", ["8.8.8.8", "1.1.1.1", "2606:4700:4700::1111"])
    def test_global_allowed(self, ip):
        assert is_forbidden_ip(ip) is False


class TestResolveAndPin:
    def test_public_host_pins_ip(self, offline_dns):
        offline_dns.set("good.example", "93.184.216.34")
        t = resolve_and_pin("https://good.example/path")
        assert t.ip == "93.184.216.34" and t.host == "good.example" and t.port == 443

    def test_metadata_blocked(self, offline_dns):
        offline_dns.set("meta.example", "169.254.169.254")
        with pytest.raises(EgressBlocked):
            resolve_and_pin("http://meta.example/latest/meta-data/")

    def test_nat64_metadata_blocked(self, offline_dns):
        offline_dns.set("nat64.example", "64:ff9b::a9fe:a9fe")
        with pytest.raises(EgressBlocked):
            resolve_and_pin("http://nat64.example/")

    def test_localhost_name_blocked(self, offline_dns):
        with pytest.raises(EgressBlocked):
            resolve_and_pin("http://localhost/")

    def test_non_http_scheme_blocked(self):
        with pytest.raises(EgressBlocked):
            resolve_and_pin("file:///etc/passwd")
        with pytest.raises(EgressBlocked):
            resolve_and_pin("gopher://x/")

    def test_error_is_opaque(self, offline_dns):
        offline_dns.set("meta.example", "169.254.169.254")
        try:
            resolve_and_pin("http://meta.example/")
            assert False
        except EgressBlocked as e:
            # must not leak the resolved IP or hostname
            assert "169.254" not in e.reason
            assert "meta.example" not in e.reason
            assert e.reason == "URL blocked"

    def test_multi_record_one_internal_rejects_host(self, monkeypatch):
        def fake(host, port, *a, **k):
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port or 0)),
            ]
        monkeypatch.setattr(socket, "getaddrinfo", fake)
        with pytest.raises(EgressBlocked):
            resolve_and_pin("http://mixed.example/")

    def test_dual_stack_prefers_ipv4_when_ipv6_returned_first(self, monkeypatch):
        import egress_broker

        monkeypatch.setattr(egress_broker, "ALLOW_INTERNAL", False)

        def fake_dual_stack(host, port, *args, **kwargs):
            return [
                (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2606:4700::1", port or 0, 0, 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 0)),
            ]

        monkeypatch.setattr(socket, "getaddrinfo", fake_dual_stack)
        assert resolve_and_pin("https://dualstack.example/page").ip == "93.184.216.34"

    @pytest.mark.parametrize("bad_v6", ["::1", "::ffff:127.0.0.1"])
    def test_dual_stack_blocks_internal_ipv6_and_v4_mapped_after_public_ipv4(self, monkeypatch, bad_v6):
        import egress_broker

        monkeypatch.setattr(egress_broker, "ALLOW_INTERNAL", False)

        def fake_mixed(host, port, *args, **kwargs):
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 0)),
                (socket.AF_INET6, socket.SOCK_STREAM, 6, "", (bad_v6, port or 0, 0, 0)),
            ]

        monkeypatch.setattr(socket, "getaddrinfo", fake_mixed)
        with pytest.raises(EgressBlocked):
            resolve_and_pin("https://mixed-v6.example/page")

    def test_ipv6_only_public_host_falls_back_to_ipv6(self, monkeypatch):
        import egress_broker

        monkeypatch.setattr(egress_broker, "ALLOW_INTERNAL", False)
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda h, p, *a, **k: [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2606:4700::1", p or 0, 0, 0))],
        )
        assert resolve_and_pin("https://v6only.example/page").ip == "2606:4700::1"

    def test_multi_ipv4_picks_first_and_blocks_if_second_is_internal(self, monkeypatch):
        import egress_broker

        monkeypatch.setattr(egress_broker, "ALLOW_INTERNAL", False)
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda h, p, *a, **k: [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", p or 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("1.1.1.1", p or 0)),
            ],
        )
        assert resolve_and_pin("https://multi-v4.example/").ip == "93.184.216.34"
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda h, p, *a, **k: [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", p or 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.1", p or 0)),
            ],
        )
        with pytest.raises(EgressBlocked):
            resolve_and_pin("https://multi-v4.example/")

    def test_allow_internal_prefers_ipv4_and_rejects_empty_answers(self, monkeypatch):
        import egress_broker

        monkeypatch.setattr(egress_broker, "ALLOW_INTERNAL", True)
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda h, p, *a, **k: [
                (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", p or 0, 0, 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", p or 0)),
            ],
        )
        assert resolve_and_pin("http://internal-dual.example/").ip == "127.0.0.1"
        for allow_internal in (False, True):
            monkeypatch.setattr(egress_broker, "ALLOW_INTERNAL", allow_internal)
            monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [])
            with pytest.raises(EgressBlocked):
                resolve_and_pin("http://empty-answers.example/")


class TestOperatorRefusals:
    """Zones and networks the operator names are refused although they resolve
    to global addresses (a control plane that trusts this server's egress)."""

    @pytest.fixture
    def refused_zone(self, monkeypatch):
        import egress_broker
        monkeypatch.setattr(egress_broker, "_BLOCKED_HOST_SUFFIXES", ("internal.example",))

        def no_lookup(*args, **kwargs):
            raise AssertionError("a refused zone must not be resolved")

        monkeypatch.setattr(socket, "getaddrinfo", no_lookup)

    @pytest.mark.parametrize("url", [
        "https://app.internal.example/",
        "https://INTERNAL.example./login",
        "http://internal.example:8080/",
        "https://deep.app.internal.example/x?y=1",
        "https://app.ｉｎｔｅｒｎａｌ.example/",       # fullwidth letters fold to ASCII
        "https://app.internal。example/",          # ideographic dot is a label separator
    ])
    def test_zone_refused_without_resolving(self, refused_zone, url):
        with pytest.raises(EgressBlocked) as refusal:
            resolve_and_pin(url)
        assert refusal.value.reason == "URL blocked"

    def test_zone_refused_for_redirects_and_bare_hosts(self, refused_zone):
        from egress_broker import assert_host_allowed
        with pytest.raises(EgressBlocked):
            check_redirect("https://app.internal.example/after-redirect")
        with pytest.raises(EgressBlocked):
            assert_host_allowed("app.internal.example", 443)

    def test_zone_refusal_logs_the_folded_name_once_per_check(self, refused_zone, caplog):
        import logging
        with caplog.at_level(logging.WARNING, logger="egress_broker"):
            with pytest.raises(EgressBlocked):
                resolve_and_pin("https://App.INTERNAL.example./login")
            with pytest.raises(EgressBlocked):
                resolve_and_pin("https://app.ｉｎｔｅｒｎａｌ.example/")
        assert [record.getMessage() for record in caplog.records] == [
            "event=operator_zone_refused host=app.internal.example",
            "event=operator_zone_refused host=app.internal.example",
        ]

    def test_zone_refusal_log_carries_one_token_for_a_hostile_name(self, refused_zone, caplog):
        import logging
        from egress_broker import assert_host_allowed
        with caplog.at_level(logging.WARNING, logger="egress_broker"):
            with pytest.raises(EgressBlocked):
                assert_host_allowed("a b\nevent=forged.internal.example", 443)
        assert [record.getMessage() for record in caplog.records] == [
            "event=operator_zone_refused host=a?b?event?forged.internal.example",
        ]

    def test_other_refusals_do_not_log_a_zone(self, refused_zone, caplog):
        import logging
        with caplog.at_level(logging.WARNING, logger="egress_broker"):
            with pytest.raises(EgressBlocked):
                resolve_and_pin("ftp://app.example/")
        assert caplog.records == []

    def test_escape_hatch_keeps_zone_refused(self, refused_zone, monkeypatch):
        import egress_broker
        monkeypatch.setattr(egress_broker, "ALLOW_INTERNAL", True)
        with pytest.raises(EgressBlocked):
            resolve_and_pin("https://app.internal.example/")
        with pytest.raises(EgressBlocked):
            egress_broker.assert_host_allowed("app.internal.example", 443)

    def test_lookalike_name_outside_zone_is_pinned(self, offline_dns, monkeypatch):
        import egress_broker
        monkeypatch.setattr(egress_broker, "_BLOCKED_HOST_SUFFIXES", ("internal.example",))
        for host in ("notinternal.example", "internal.example.org"):
            offline_dns.set(host, "93.184.216.34")
            assert resolve_and_pin(f"https://{host}/").ip == "93.184.216.34"

    def test_operator_network_refused(self, offline_dns, monkeypatch):
        import ipaddress

        import egress_broker
        monkeypatch.setattr(
            egress_broker, "_BLOCKED_NETWORKS",
            (ipaddress.ip_network("93.184.216.32/28"), ipaddress.ip_network("2606:2800:220::/48")),
        )
        offline_dns.set("legacy-name.example", "93.184.216.34")
        with pytest.raises(EgressBlocked):
            resolve_and_pin("https://legacy-name.example/")
        offline_dns.set("93.184.216.40", "93.184.216.40")
        with pytest.raises(EgressBlocked):
            resolve_and_pin("https://93.184.216.40/")
        assert is_forbidden_ip("2606:2800:220:1::1") is True
        assert is_forbidden_ip("::ffff:93.184.216.34") is True
        offline_dns.set("neighbor.example", "93.184.216.50")
        assert resolve_and_pin("https://neighbor.example/").ip == "93.184.216.50"

    def test_suffix_setting_is_normalized(self):
        from egress_broker import parse_host_suffixes
        assert parse_host_suffixes(" .Internal.Example., ,ops.test ,.") == ("internal.example", "ops.test")
        # A zone written in Unicode is stored in the ASCII form hostnames are compared in.
        assert parse_host_suffixes("b\u00fccher.example") == ("xn--bcher-kva.example",)

    @pytest.mark.parametrize("entry", ["https://internal.example/", "internal.example:443", "internal example"])
    def test_suffix_setting_rejects_what_is_not_a_zone(self, entry):
        from egress_broker import parse_host_suffixes
        with pytest.raises(ValueError):
            parse_host_suffixes(entry)

    def test_network_setting_rejects_malformed_entry(self):
        from egress_broker import parse_networks
        assert [str(network) for network in parse_networks("93.184.216.32/28, 2606:2800:220::/48")] == [
            "93.184.216.32/28", "2606:2800:220::/48",
        ]
        with pytest.raises(ValueError):
            parse_networks("192.0.2.0/33")


class TestDnsRebinding:
    def test_pins_first_answer_never_reresolves_internal(self, rebinding_dns):
        r = rebinding_dns("rebind.example", "93.184.216.34", "169.254.169.254")
        t = resolve_and_pin("http://rebind.example/")
        # Pinned to the public answer; the caller dials t.ip, not the host, so
        # the internal second answer is never used.
        assert t.ip == "93.184.216.34"
        assert r.calls == 1  # resolved exactly once


class TestEnforceEgress:
    def test_tls_verification_forced_on(self, monkeypatch):
        import egress_broker
        monkeypatch.setattr(egress_broker, "ALLOW_INSECURE_TLS", False)
        from crawl4ai import BrowserConfig
        b = BrowserConfig(ignore_https_errors=True)
        egress_broker.enforce_egress(b)
        assert b.ignore_https_errors is False

    def test_proxy_nulled(self):
        import egress_broker
        from crawl4ai import BrowserConfig
        b = BrowserConfig()
        b.proxy_config = object()
        egress_broker.enforce_egress(b)
        assert b.proxy_config is None

    def test_dangerous_args_stripped(self):
        import egress_broker
        from crawl4ai import BrowserConfig
        b = BrowserConfig(extra_args=["--proxy-server=http://evil", "--ignore-certificate-errors", "--headless"])
        egress_broker.enforce_egress(b)
        assert b.extra_args == ["--headless"]


class TestRedirectRevalidation:
    def test_redirect_to_internal_blocked(self, offline_dns):
        offline_dns.set("evil-redirect.example", "169.254.169.254")
        with pytest.raises(EgressBlocked):
            check_redirect("http://evil-redirect.example/")


class TestWebhookValidatorUsesBroker:
    def test_webhook_internal_blocked_opaque(self, offline_dns):
        from utils import validate_webhook_url
        offline_dns.set("hook.example", "10.0.0.9")
        with pytest.raises(ValueError) as exc:
            validate_webhook_url("http://hook.example/cb")
        assert "10.0.0" not in str(exc.value)  # no IP leak

    def test_webhook_public_ok(self, offline_dns):
        from utils import validate_webhook_url
        offline_dns.set("hook.example", "93.184.216.34")
        validate_webhook_url("http://hook.example/cb")  # no raise


class TestTemporaryResolution:
    @pytest.mark.parametrize("error_number", [socket.EAI_AGAIN, socket.EAI_NONAME, socket.EAI_FAIL, None])
    def test_only_eai_again_is_temporary(self, monkeypatch, error_number):
        import egress_broker
        from egress_broker import TargetResolutionUnavailable, TargetUnresolvable

        monkeypatch.setattr(egress_broker, "ALLOW_INTERNAL", False)
        calls = []

        def unavailable(host, port, *args, **kwargs):
            calls.append((host, port))
            raise socket.gaierror(error_number, "private resolver information for unavailable.example")

        monkeypatch.setattr(socket, "getaddrinfo", unavailable)
        expected = TargetResolutionUnavailable if error_number == socket.EAI_AGAIN else TargetUnresolvable
        with pytest.raises(expected) as caught:
            resolve_and_pin("https://unavailable.example/path")
        assert type(caught.value) is expected
        assert str(caught.value) == caught.value.reason == "URL blocked"
        assert calls == [("unavailable.example", 443)]

    @pytest.mark.parametrize("validator_name", ["validate_webhook_url", "validate_url_destination"])
    def test_validators_preserve_temporary_type(self, monkeypatch, validator_name):
        import egress_broker
        import utils
        from egress_broker import TargetResolutionUnavailable

        monkeypatch.setattr(egress_broker, "ALLOW_INTERNAL", False)
        monkeypatch.setattr(utils, "ALLOW_INTERNAL_URLS", False)

        def unavailable(*args, **kwargs):
            raise socket.gaierror(socket.EAI_AGAIN, "private resolver information")

        monkeypatch.setattr(socket, "getaddrinfo", unavailable)
        with pytest.raises(TargetResolutionUnavailable) as caught:
            getattr(utils, validator_name)("https://unavailable.example/path")
        assert str(caught.value) == "URL blocked"

    @pytest.mark.parametrize("error_number", [socket.EAI_NONAME, socket.EAI_FAIL])
    @pytest.mark.parametrize("validator_name", ["validate_webhook_url", "validate_url_destination"])
    def test_permanent_dns_keeps_validation_rejection(self, monkeypatch, error_number, validator_name):
        import egress_broker
        import utils
        from fastapi import HTTPException

        monkeypatch.setattr(egress_broker, "ALLOW_INTERNAL", False)
        monkeypatch.setattr(utils, "ALLOW_INTERNAL_URLS", False)

        def unavailable(*args, **kwargs):
            raise socket.gaierror(error_number, "private resolver information")

        monkeypatch.setattr(socket, "getaddrinfo", unavailable)
        expected = ValueError if validator_name == "validate_webhook_url" else HTTPException
        with pytest.raises(expected) as caught:
            getattr(utils, validator_name)("https://unavailable.example/path")
        if isinstance(caught.value, HTTPException):
            assert caught.value.status_code == 400
            assert caught.value.detail == "URL blocked (SSRF protection): URL blocked"
        else:
            assert str(caught.value) == "URL blocked"
