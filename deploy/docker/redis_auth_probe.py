"""Periodic direct login-and-PING checks for configured Redis failover members.

Sentinel health checks only dial the active primary. When a standby member loses
its application ACL entry, holds a stale credential, or disables the account,
application requests succeed until failover promotes that standby. This module
probes every configured member directly with the application's own credentials
and exports per-member Prometheus gauges without affecting /health or liveness.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass
import logging
import os
import random
import re
import time
from typing import Any

from prometheus_client import Gauge
from redis import asyncio as aioredis
from redis.backoff import NoBackoff
from redis.retry import Retry

from redis_config import (
    parse_host_port,
    redis_auth_from_config,
    redis_db_from_config,
)

logger = logging.getLogger(__name__)

PROBE_INTERVAL_SECONDS = 30.0
PROBE_JITTER_FRACTION = 0.2
PROBE_CONNECT_TIMEOUT_SECONDS = 2.0
PROBE_SOCKET_TIMEOUT_SECONDS = 2.0
PROBE_DEADLINE_SECONDS = 3.0
_CLOSE_TIMEOUT_SECONDS = 1.0

_MEMBER_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

# Keep metrics registered once across module reloads in test suites.
if "REDIS_MEMBER_AUTH_OK" not in globals():
    REDIS_MEMBER_AUTH_OK = Gauge(
        "crawl4ai_redis_member_auth_ok",
        "Whether Crawl4AI can authenticate and ping a configured Redis failover member (1=ok, 0=failed)",
        ["member"],
    )
    REDIS_MEMBER_AUTH_LAST_PROBE_TIMESTAMP = Gauge(
        "crawl4ai_redis_member_auth_last_probe_timestamp_seconds",
        "Unix timestamp of the last completed Crawl4AI Redis member auth probe",
        ["member"],
    )


@dataclass(frozen=True)
class RedisAuthProbeMember:
    """Named direct TCP target for a Redis failover member check."""

    name: str
    host: str
    port: int


def parse_redis_auth_probe_members(raw: str) -> tuple[RedisAuthProbeMember, ...]:
    """Parse comma-separated `member=host:port` entries."""
    members: list[RedisAuthProbeMember] = []
    seen_names: set[str] = set()
    for entry in raw.split(","):
        item = entry.strip()
        if not item:
            continue
        name, sep, endpoint = item.partition("=")
        name = name.strip()
        if not sep or not _MEMBER_NAME_RE.fullmatch(name):
            raise ValueError(
                f"Invalid REDIS_AUTH_PROBE_MEMBERS entry {item!r}: expected member=host:port"
            )
        if name in seen_names:
            raise ValueError(f"Duplicate REDIS_AUTH_PROBE_MEMBERS member {name!r}")
        host, port = parse_host_port(endpoint, context="REDIS_AUTH_PROBE_MEMBERS endpoint")
        seen_names.add(name)
        members.append(RedisAuthProbeMember(name=name, host=host, port=port))
    return tuple(members)


def redis_auth_probe_members_from_config(
    config: dict[str, Any],
) -> tuple[RedisAuthProbeMember, ...]:
    """Load configured failover member probe targets from env or config."""
    raw = os.environ.get("REDIS_AUTH_PROBE_MEMBERS")
    if raw is None:
        raw = config.get("redis", {}).get("auth_probe_members", "")
    if isinstance(raw, (list, tuple)):
        raw = ",".join(str(item) for item in raw)
    text = str(raw or "").strip()
    if not text:
        return ()
    return parse_redis_auth_probe_members(text)


async def probe_redis_member(
    member: RedisAuthProbeMember,
    *,
    username: str,
    password: str,
    db: int,
    ssl_enabled: bool,
    deadline_seconds: float = PROBE_DEADLINE_SECONDS,
) -> tuple[bool, str | None]:
    """Open an unpooled direct connection, authenticate as the app user, SELECT db, and PING."""
    kwargs: dict[str, Any] = {
        "host": member.host,
        "port": member.port,
        "db": db,
        "ssl": ssl_enabled,
        "socket_connect_timeout": PROBE_CONNECT_TIMEOUT_SECONDS,
        "socket_timeout": PROBE_SOCKET_TIMEOUT_SECONDS,
        "retry": Retry(NoBackoff(), 0),
        "single_connection_client": True,
        "health_check_interval": 0,
    }
    if password:
        kwargs["username"] = username
        kwargs["password"] = password
    elif username and username != "default":
        kwargs["username"] = username

    client = aioredis.Redis(**kwargs)
    try:
        pong = await asyncio.wait_for(client.ping(), timeout=deadline_seconds)
        return bool(pong), None if pong else "PingReturnedFalse"
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        # Return only exception class name; never expose passwords, hosts, or ACL details.
        return False, type(exc).__name__
    finally:
        with suppress(Exception):
            await asyncio.wait_for(client.aclose(), timeout=_CLOSE_TIMEOUT_SECONDS)


async def probe_all_members_once(
    config: dict[str, Any],
    members: tuple[RedisAuthProbeMember, ...],
    *,
    deadline_seconds: float = PROBE_DEADLINE_SECONDS,
) -> dict[str, bool]:
    """Probe all configured failover members concurrently and update Prometheus gauges."""
    if not members:
        return {}
    username, password = redis_auth_from_config(config)
    db = redis_db_from_config(config)
    ssl_enabled = bool(config.get("redis", {}).get("ssl", False))

    results = await asyncio.gather(
        *(
            probe_redis_member(
                member,
                username=username,
                password=password,
                db=db,
                ssl_enabled=ssl_enabled,
                deadline_seconds=deadline_seconds,
            )
            for member in members
        )
    )

    now = time.time()
    outcomes: dict[str, bool] = {}
    for member, (ok, error_type) in zip(members, results, strict=True):
        REDIS_MEMBER_AUTH_OK.labels(member=member.name).set(1.0 if ok else 0.0)
        REDIS_MEMBER_AUTH_LAST_PROBE_TIMESTAMP.labels(member=member.name).set(now)
        outcomes[member.name] = ok
        if not ok:
            logger.warning(
                "Redis member auth probe failed member=%s error_type=%s",
                member.name,
                error_type,
            )
    return outcomes


async def run_redis_auth_probe_loop(
    config: dict[str, Any],
    members: tuple[RedisAuthProbeMember, ...],
    *,
    interval_seconds: float = PROBE_INTERVAL_SECONDS,
) -> None:
    """Continuously probe configured failover members with bounded jitter."""
    if not members:
        return
    jitter_min = interval_seconds * (1.0 - PROBE_JITTER_FRACTION)
    jitter_max = interval_seconds * (1.0 + PROBE_JITTER_FRACTION)
    while True:
        try:
            await probe_all_members_once(config, members)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Redis member auth probe cycle error error_type=%s", type(exc).__name__)
        await asyncio.sleep(random.uniform(jitter_min, jitter_max))
