"""
egress_broker.py - the single rule and primitive for all outbound traffic.

Every SSRF defense before this was enumerate-badness (a hand-maintained list of
blocked CIDRs) and resolve-then-discard: the validator resolved a hostname,
checked the IP against the list, then threw the IP away and let the real
connection re-resolve (DNS rebinding / TOCTOU). It also missed whole families:
the IPv6 unspecified ::, NAT64 64:ff9b::/96, 6to4 2002::/16, and
host.docker.internal as anything but a literal prefix.

This module replaces the blocklist with one rule:

    reject any resolved IP where `not ip.is_global`

evaluated on every transition-embedded IPv4 form as well (v4-mapped, NAT64,
6to4, v4-compatible), and makes the entity that resolves DNS the same entity
that hands back the pinned IP to dial. `resolve_and_pin()` resolves once and
returns the exact IP to connect to; callers must dial that IP (Host/SNI
preserved) so a second, attacker-controlled resolution is never used.

Errors are opaque (`EgressBlocked.reason == "URL blocked"`) so the API never
leaks a resolved internal IP, hostname, or traceback (the old DNS oracle).
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import re
import socket
import unicodedata
from dataclasses import dataclass
from typing import NoReturn
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# Operator escape hatch for trusted internal deployments (off by default).
ALLOW_INTERNAL = os.environ.get("CRAWL4AI_ALLOW_INTERNAL_URLS", "false").lower() == "true"

_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_V4COMPAT = ipaddress.ip_network("::/96")
_6TO4 = ipaddress.ip_network("2002::/16")

# Hostnames we refuse regardless of resolution (belt-and-suspenders; they also
# resolve to non-global addresses and would be caught anyway).
_BLOCKED_HOSTNAMES = {
    "localhost", "metadata.google.internal", "metadata",
    "kubernetes.default", "kubernetes.default.svc",
}


def _listed(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _ascii_host(host: str) -> str:
    """The name the resolver and the browser will use: IDNA folds fullwidth
    letters and the ideographic dots onto their ASCII forms."""
    folded = unicodedata.normalize("NFKC", host).lower()
    try:
        folded = folded.encode("idna").decode("ascii")
    except UnicodeError:
        folded = folded.replace("\u3002", ".").replace("\uff61", ".")
    return folded.rstrip(".")


def parse_host_suffixes(value: str) -> tuple[str, ...]:
    """Comma-separated zone names, folded the way request hostnames are, so a
    zone written in Unicode matches its ASCII form. A URL, a port or a space
    in an entry is a configuration error, not a zone that never matches."""
    zones = []
    for item in _listed(value):
        zone = _ascii_host(item.strip("."))
        if not zone:
            continue
        if any(character in zone for character in "/:@ \t"):
            raise ValueError(f"CRAWL4AI_BLOCKED_HOST_SUFFIXES entry is not a zone name: {item!r}")
        zones.append(zone)
    return tuple(zones)


def parse_networks(value: str) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    """Comma-separated CIDRs; a malformed entry raises."""
    return tuple(ipaddress.ip_network(item, strict=False) for item in _listed(value))


# Operator refusals, set at deploy. A host whose access control trusts this
# server's egress address resolves to a global address, so the is_global rule
# admits it; the operator names such zones, and any networks it owns, here.
# A malformed entry fails startup instead of silently refusing nothing. These
# govern crawl, redirect, browser and webhook targets, which all pass
# resolve_and_pin; the archive client and the server's own service
# connections (Redis, the model provider, Sentry) do not.
_BLOCKED_HOST_SUFFIXES = parse_host_suffixes(os.environ.get("CRAWL4AI_BLOCKED_HOST_SUFFIXES", ""))
_BLOCKED_NETWORKS = parse_networks(os.environ.get("CRAWL4AI_BLOCKED_NETWORKS", ""))


def in_operator_zone(host: str) -> bool:
    """True for a name inside a zone the operator refuses, whatever it resolves to."""
    low = _ascii_host(host)
    return any(low == suffix or low.endswith("." + suffix) for suffix in _BLOCKED_HOST_SUFFIXES)


def _is_internal_name(host: str) -> bool:
    low = host.lower()
    return low in _BLOCKED_HOSTNAMES or low.startswith("host.docker.internal")


def refuse_operator_zone(host: str) -> NoReturn:
    """Log the refused name, then raise the opaque refusal.

    The refusal reaches the caller without the name, so this line is the only
    record of which operator zone a fetch aimed at; an alert reads it. The name
    is folded to its ASCII form and stripped of anything a log line could not
    carry as one token, so a hostile URL cannot forge a second field.
    """
    token = re.sub(r"[^a-z0-9._-]", "?", _ascii_host(host))
    logger.warning("event=operator_zone_refused host=%s", token[:253])
    raise EgressBlocked()


class EgressBlocked(Exception):
    """Outbound target rejected. Carries an OPAQUE reason - never an IP/host."""

    def __init__(self, reason: str = "URL blocked"):
        self.reason = reason
        super().__init__(reason)


class TargetUnresolvable(EgressBlocked):
    """The target host has no DNS answer: a dead target, not a policy block."""


class TargetResolutionUnavailable(EgressBlocked):
    """The resolver is temporarily unavailable; no permanent target verdict."""


# The public outcome name for a destination the egress policy refuses: callers
# stop on it, unlike a dead target or a temporary resolver failure.
DESTINATION_REFUSED = "destination_refused"


def is_policy_refusal(error: BaseException) -> bool:
    """True when ``error`` is the policy refusing the destination, not a dead target."""
    return isinstance(error, EgressBlocked) and not isinstance(
        error, (TargetUnresolvable, TargetResolutionUnavailable)
    )


@dataclass
class PinnedTarget:
    scheme: str
    host: str          # original hostname (for Host header / SNI)
    port: int
    ip: str            # the exact IP to dial - do NOT re-resolve `host`


def _embedded_v4_forms(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """The address plus any IPv4 embedded in a transition IPv6 form.

    Only the well-defined transition ranges are unwrapped, so a normal global
    IPv6 is never mis-derived into a bogus (and possibly non-global) IPv4.
    """
    forms: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [ip]
    if isinstance(ip, ipaddress.IPv6Address):
        mapped = ip.ipv4_mapped
        if mapped is not None:
            forms.append(mapped)
        elif ip in _NAT64 or ip in _V4COMPAT:
            forms.append(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
        elif ip in _6TO4:
            forms.append(ipaddress.IPv4Address((int(ip) >> 80) & 0xFFFFFFFF))
    return forms


def is_forbidden_ip(ip_str: str) -> bool:
    """True if the IP (or any embedded transition form) is not globally routable."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return any(
        not form.is_global or any(form in network for network in _BLOCKED_NETWORKS)
        for form in _embedded_v4_forms(ip)
    )


def _resolve(host: str, port: int):
    try:
        return socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as error:
        if error.errno == socket.EAI_AGAIN:
            raise TargetResolutionUnavailable() from None
        raise TargetUnresolvable()


def assert_host_allowed(host: str, port: int = 0) -> None:
    """Resolve `host` and reject if ANY answer is non-global. Opaque on failure."""
    # The internal-address escape hatch never opens an operator-refused zone.
    if host and in_operator_zone(host):
        refuse_operator_zone(host)
    if ALLOW_INTERNAL:
        return
    if not host or _is_internal_name(host):
        raise EgressBlocked()
    for *_, sockaddr in _resolve(host, port):
        if is_forbidden_ip(sockaddr[0]):
            raise EgressBlocked()


def _pick_pinned_ip(answers, *, check_forbidden: bool) -> str:
    """Validate all resolved answers (when enforcing SSRF) and prefer IPv4 over IPv6.

    Swarm overlay containers lack IPv6 default routes, so dual-stack hosts whose
    DNS returns AAAA before A would otherwise fail CONNECT even when IPv4 works.
    """
    ipv4_ip: str | None = None
    fallback_ip: str | None = None
    for family, *_, sockaddr in answers:
        ip = sockaddr[0]
        if check_forbidden and is_forbidden_ip(ip):
            # Reject the host outright if ANY of its records is internal.
            raise EgressBlocked()
        if ipv4_ip is None and family == socket.AF_INET:
            ipv4_ip = ip
        if fallback_ip is None:
            fallback_ip = ip
    pinned = ipv4_ip if ipv4_ip is not None else fallback_ip
    if pinned is None:
        raise EgressBlocked()
    return pinned


def resolve_and_pin(url: str) -> PinnedTarget:
    """Resolve `url` once, reject if any answer is non-global, and pin one IP.

    The returned PinnedTarget.ip is the address the caller must dial; resolving
    `host` again at connect time would reopen the rebinding hole.
    """
    parsed = urlparse(str(url))
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise EgressBlocked()
    host = parsed.hostname
    if not host:
        raise EgressBlocked()
    port = parsed.port or (443 if scheme == "https" else 80)

    # The internal-address escape hatch never opens an operator-refused zone.
    if in_operator_zone(host):
        refuse_operator_zone(host)

    if ALLOW_INTERNAL:
        # Still resolve so we can pin, but skip the global check.
        answers = _resolve(host, port)
        return PinnedTarget(scheme, host, port, _pick_pinned_ip(answers, check_forbidden=False))

    if _is_internal_name(host):
        raise EgressBlocked()

    answers = _resolve(host, port)
    return PinnedTarget(scheme, host, port, _pick_pinned_ip(answers, check_forbidden=True))


async def resolve_and_pin_async(url: str) -> PinnedTarget:
    """Non-blocking event-loop wrapper around the canonical pinning rule.

    ``socket.getaddrinfo`` is a blocking libc call.  Keep the synchronous
    primitive for schema validation and non-async callers, but move DNS off the
    API/proxy event loop for every outbound connection path.
    """
    return await asyncio.to_thread(resolve_and_pin, url)


def check_redirect(location: str) -> PinnedTarget:
    """Re-validate (and pin) a redirect Location. Same rule as the initial hop."""
    return resolve_and_pin(location)


ALLOW_INSECURE_TLS = os.environ.get("CRAWL4AI_ALLOW_INSECURE_TLS", "false").lower() == "true"

# URL of the localhost pinning forward-proxy (egress_proxy.py), set at boot.
# When present, enforce_egress routes the browser through it so Chromium never
# resolves the target itself (closes DNS rebinding on the browser path).
_EGRESS_PROXY_URL: str | None = None


def set_egress_proxy(url: str | None) -> None:
    global _EGRESS_PROXY_URL
    _EGRESS_PROXY_URL = url


def get_egress_proxy() -> str | None:
    return _EGRESS_PROXY_URL

# Chromium flags that would re-route or weaken egress; scrubbed server-side.
_DANGEROUS_BROWSER_ARGS = (
    "--proxy-server", "--proxy-pac-url", "--proxy-bypass-list",
    "--host-resolver-rules", "--ignore-certificate-errors",
    "--allow-insecure-localhost",
)


def enforce_egress(browser_config) -> None:
    """Server-side egress hardening applied to the effective browser config.

    R2 already forbids untrusted bodies from setting proxy/extra_args, so this
    is defense in depth that also covers server/SDK-built configs:
      - TLS verification ON (ignore_https_errors=False) unless the operator
        opts into CRAWL4AI_ALLOW_INSECURE_TLS;
      - no caller proxy (the key/SSRF redirect vector);
      - strip any proxy/TLS-weakening Chromium launch flags.
    """
    if browser_config is None:
        return
    if not ALLOW_INSECURE_TLS and hasattr(browser_config, "ignore_https_errors"):
        browser_config.ignore_https_errors = False
    # Drop any caller proxy, then route the browser through the pinning proxy so
    # Chromium never resolves the target host itself (DNS-rebinding control).
    for attr in ("proxy", "proxy_config"):
        if getattr(browser_config, attr, None) is not None:
            setattr(browser_config, attr, None)
    if _EGRESS_PROXY_URL and hasattr(browser_config, "proxy_config"):
        from crawl4ai import ProxyConfig

        browser_config.proxy_config = ProxyConfig(server=_EGRESS_PROXY_URL)
    args = getattr(browser_config, "extra_args", None)
    if args:
        browser_config.extra_args = [
            a for a in args
            if not any(str(a).startswith(bad) for bad in _DANGEROUS_BROWSER_ARGS)
        ]
