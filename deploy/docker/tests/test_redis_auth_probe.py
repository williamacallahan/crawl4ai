"""Unit and real-Redis ACL boundary tests for deploy/docker/redis_auth_probe.py."""

from __future__ import annotations

import os
import socket
import sys
import uuid

import pytest
import redis
from prometheus_client import REGISTRY

DOCKER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if DOCKER_DIR not in sys.path:
    sys.path.insert(0, DOCKER_DIR)

from auth import create_access_token  # noqa: E402
from redis_auth_probe import (  # noqa: E402
    RedisAuthProbeMember,
    parse_redis_auth_probe_members,
    probe_all_members_once,
    redis_auth_probe_members_from_config,
)


def test_parse_redis_auth_probe_members_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    parsed = parse_redis_auth_probe_members(
        "member-a=192.0.2.10:6379, member_b = [2001:db8::1]:6380 , member.c=redis-c.example:16379"
    )
    assert parsed == (
        RedisAuthProbeMember("member-a", "192.0.2.10", 6379),
        RedisAuthProbeMember("member_b", "2001:db8::1", 6380),
        RedisAuthProbeMember("member.c", "redis-c.example", 16379),
    )

    for bad in (
        "192.0.2.10:6379",
        "=192.0.2.10:6379",
        "bad/name=192.0.2.10:6379",
        "member-a=192.0.2.10:6379,member-a=192.0.2.11:6379",
        "member-a=192.0.2.10",
        "member-a=192.0.2.10:70000",
    ):
        with pytest.raises(ValueError):
            parse_redis_auth_probe_members(bad)

    monkeypatch.delenv("REDIS_AUTH_PROBE_MEMBERS", raising=False)
    assert redis_auth_probe_members_from_config({}) == ()
    assert redis_auth_probe_members_from_config(
        {"redis": {"auth_probe_members": ["m1=127.0.0.1:6379"]}}
    ) == (RedisAuthProbeMember("m1", "127.0.0.1", 6379),)

    monkeypatch.setenv("REDIS_AUTH_PROBE_MEMBERS", "m2=127.0.0.1:6380")
    assert redis_auth_probe_members_from_config(
        {"redis": {"auth_probe_members": "m1=127.0.0.1:6379"}}
    ) == (RedisAuthProbeMember("m2", "127.0.0.1", 6380),)


def _redis_endpoint_from_env() -> tuple[str, str, int]:
    url = os.environ["REDIS_URL"]
    parsed = redis.connection.parse_url(url)
    return url, str(parsed.get("host") or "127.0.0.1"), int(parsed.get("port") or 6379)


@pytest.mark.asyncio
async def test_probe_all_members_once_with_real_redis_acl_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid login passes (1); missing user, disabled user, wrong password, and dead TCP each fail (0)."""
    url, host, port = _redis_endpoint_from_env()
    admin = redis.from_url(url)
    suffix = uuid.uuid4().hex[:8]
    active_user = f"probe_active_{suffix}"
    disabled_user = f"probe_disabled_{suffix}"
    missing_user = f"probe_missing_{suffix}"
    good_password = f"probe-secret-{suffix}"
    wrong_password = f"wrong-secret-{suffix}"

    with socket.socket() as unused_sock:
        unused_sock.bind(("127.0.0.1", 0))
        closed_port = unused_sock.getsockname()[1]

    members = (
        RedisAuthProbeMember(f"ok-{suffix}", host, port),
        RedisAuthProbeMember(f"dead-{suffix}", "127.0.0.1", closed_port),
    )

    try:
        admin.acl_setuser(active_user, enabled=True, passwords=[f"+{good_password}"], keys=["~*"], commands=["+ping", "+select"])
        admin.acl_setuser(disabled_user, enabled=False, passwords=[f"+{good_password}"], keys=["~*"], commands=["+ping", "+select"])

        cfg = {"redis": {"db": 0, "ssl": False}}

        # 1. Valid ACL login -> 1.0 on live member, 0.0 on unreachable member without stalling.
        monkeypatch.setenv("REDIS_USERNAME", active_user)
        monkeypatch.setenv("REDIS_PASSWORD", good_password)
        outcomes = await probe_all_members_once(cfg, members, deadline_seconds=1.0)
        assert outcomes == {f"ok-{suffix}": True, f"dead-{suffix}": False}
        assert REGISTRY.get_sample_value("crawl4ai_redis_member_auth_ok", {"member": f"ok-{suffix}"}) == 1.0
        assert REGISTRY.get_sample_value("crawl4ai_redis_member_auth_ok", {"member": f"dead-{suffix}"}) == 0.0
        ts_ok = REGISTRY.get_sample_value(
            "crawl4ai_redis_member_auth_last_probe_timestamp_seconds",
            {"member": f"ok-{suffix}"},
        )
        assert ts_ok is not None and ts_ok > 0

        # 2. Wrong password -> 0.0.
        monkeypatch.setenv("REDIS_PASSWORD", wrong_password)
        outcomes = await probe_all_members_once(cfg, members[:1], deadline_seconds=1.0)
        assert outcomes == {f"ok-{suffix}": False}
        assert REGISTRY.get_sample_value("crawl4ai_redis_member_auth_ok", {"member": f"ok-{suffix}"}) == 0.0

        # 3. Disabled ACL user with right password -> 0.0.
        monkeypatch.setenv("REDIS_USERNAME", disabled_user)
        monkeypatch.setenv("REDIS_PASSWORD", good_password)
        outcomes = await probe_all_members_once(cfg, members[:1], deadline_seconds=1.0)
        assert outcomes == {f"ok-{suffix}": False}
        assert REGISTRY.get_sample_value("crawl4ai_redis_member_auth_ok", {"member": f"ok-{suffix}"}) == 0.0

        # 4. Missing ACL user -> 0.0.
        monkeypatch.setenv("REDIS_USERNAME", missing_user)
        outcomes = await probe_all_members_once(cfg, members[:1], deadline_seconds=1.0)
        assert outcomes == {f"ok-{suffix}": False}
        assert REGISTRY.get_sample_value("crawl4ai_redis_member_auth_ok", {"member": f"ok-{suffix}"}) == 0.0
    finally:
        for user in (active_user, disabled_user):
            try:
                admin.acl_deluser(user)
            except redis.RedisError:
                pass
        admin.close()


@pytest.mark.asyncio
async def test_metrics_exposes_member_gauge_without_leaking_secret_and_health_stays_isolated(
    stock_client,
    page_budget,
    server_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failing member checks expose member gauges on /metrics while /health stays 200 and secret-free."""
    url, host, port = _redis_endpoint_from_env()
    admin = redis.from_url(url)
    suffix = uuid.uuid4().hex[:8]
    user = f"probe_iso_{suffix}"
    secret = f"isolation-secret-{suffix}"

    try:
        admin.acl_setuser(user, enabled=True, passwords=[f"+{secret}"], keys=["~*"], commands=["+ping", "+select"])
        with socket.socket() as unused_sock:
            unused_sock.bind(("127.0.0.1", 0))
            dead_port = unused_sock.getsockname()[1]

        monkeypatch.setenv("REDIS_USERNAME", user)
        monkeypatch.setenv("REDIS_PASSWORD", secret)
        members = (
            RedisAuthProbeMember(f"iso-ok-{suffix}", host, port),
            RedisAuthProbeMember(f"iso-bad-{suffix}", "127.0.0.1", dead_port),
        )
        outcomes = await probe_all_members_once({"redis": {"db": 0, "ssl": False}}, members, deadline_seconds=1.0)
        assert outcomes == {f"iso-ok-{suffix}": True, f"iso-bad-{suffix}": False}

        async def ok_ping() -> bool:
            return True

        monkeypatch.setattr(server_module.redis, "ping", ok_ping)
        monkeypatch.setattr(server_module.app.state, "readiness_checks_active", True, raising=False)
        monkeypatch.setattr(server_module.app.state, "ready_once", True, raising=False)

        assert stock_client.get("/health").status_code == 200
        assert stock_client.get("/health/live").status_code == 200

        tok = create_access_token({"sub": "ops@metrics.example"})
        metrics_resp = stock_client.get("/metrics", headers={"Authorization": f"Bearer {tok}"})
        assert metrics_resp.status_code == 200
        assert f'crawl4ai_redis_member_auth_ok{{member="iso-ok-{suffix}"}} 1.0' in metrics_resp.text
        assert f'crawl4ai_redis_member_auth_ok{{member="iso-bad-{suffix}"}} 0.0' in metrics_resp.text
        assert f'crawl4ai_redis_member_auth_last_probe_timestamp_seconds{{member="iso-ok-{suffix}"}}' in metrics_resp.text
        assert secret not in metrics_resp.text
    finally:
        try:
            admin.acl_deluser(user)
        except redis.RedisError:
            pass
        admin.close()
