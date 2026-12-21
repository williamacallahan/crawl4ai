"""Rollout policy and quorum verification tests for Sentinel-managed Redis/Valkey."""

from __future__ import annotations

import socket

import pytest

import rollout_policy
import rollout_tasks
from conftest import BASELINE, application, service_spec


SENTINEL_ENV_LINES = (
    "REDIS_SENTINELS=192.0.2.10:26379,192.0.2.11:26379,192.0.2.12:26379",
    "REDIS_SENTINEL_MASTER=crawl4ai-primary",
    "REDIS_USERNAME=crawler_app",
    "REDIS_PASSWORD=${{vault.example-prod.REDIS_APP_PASSWORD}}",
    "REDIS_DB=1",
)


def _sentinel_app(**overrides: str) -> dict:
    app = application()
    lines = list(SENTINEL_ENV_LINES)
    for key, value in overrides.items():
        lines = [line for line in lines if not line.startswith(f"{key}=")]
        if value is not None:
            lines.append(f"{key}={value}")
    app["env"] = app["env"] + "\n" + "\n".join(lines)
    return app


def test_policy_and_running_spec_accept_sentinel_environment() -> None:
    app = _sentinel_app()
    rollout_policy._policy(app)
    assert rollout_policy.uses_redis_sentinel(app["env"]) is True

    spec = service_spec()
    spec["TaskTemplate"]["ContainerSpec"]["Env"].extend(
        line.replace("${{vault.example-prod.REDIS_APP_PASSWORD}}", "resolved-secret")
        for line in SENTINEL_ENV_LINES
    )
    rollout_policy._running_spec(spec, BASELINE, rollout_policy._labels("baseline"))

    # Loopback REDIS_HOST default from the container image is tolerated beside REDIS_SENTINELS.
    with_localhost = _sentinel_app(REDIS_HOST="localhost")
    rollout_policy._policy(with_localhost)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"REDIS_SENTINELS": "192.0.2.10:26379,192.0.2.11:26379"}, "at least three distinct"),
        ({"REDIS_SENTINELS": "192.0.2.10:26379,192.0.2.10:26379,192.0.2.11:26379"}, "at least three distinct"),
        ({"REDIS_SENTINEL_MASTER": ""}, "must be set together"),
        ({"REDIS_HOST": "legacy-redis-service"}, "REDIS_HOST must not be set alongside REDIS_SENTINELS"),
        ({"REDIS_PASSWORD": ""}, "REDIS_PASSWORD is missing or masked"),
        ({"REDIS_PASSWORD": "[redacted]"}, "REDIS_PASSWORD is missing or masked"),
        ({"REDIS_PASSWORD": "********"}, "REDIS_PASSWORD is missing or masked"),
        ({"REDIS_DB": "-1"}, "REDIS_DB"),
        ({"REDIS_DB": "1 "}, "REDIS_DB"),
    ],
)
def test_policy_rejects_invalid_sentinel_environment(overrides: dict[str, str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        rollout_policy._policy(_sentinel_app(**overrides))


def test_verify_redis_uses_sentinel_quorum_without_requiring_legacy_service_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CRAWL4AI_REDIS_SERVICE", raising=False)
    app = _sentinel_app()
    servers = [socket.create_server(("127.0.0.1", 0)) for _ in range(3)]
    try:
        ports = [srv.getsockname()[1] for srv in servers]
        env = app["env"].replace(
            "192.0.2.10:26379,192.0.2.11:26379,192.0.2.12:26379",
            ",".join(f"127.0.0.1:{p}" for p in ports),
        )
        # All three reachable -> passes without CRAWL4AI_REDIS_SERVICE.
        rollout_tasks._verify_redis(env)

        # One down (2/3 quorum still up) -> still passes.
        servers[0].close()
        rollout_tasks._verify_redis(env)

        # Two down (1/3 < quorum 2) -> fails loudly.
        servers[1].close()
        with pytest.raises(RuntimeError, match="Sentinel quorum is unreachable"):
            rollout_tasks._verify_redis(env)
    finally:
        for srv in servers:
            srv.close()


def test_verify_redis_still_requires_legacy_service_when_sentinel_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CRAWL4AI_REDIS_SERVICE", raising=False)
    with pytest.raises(ValueError, match="CRAWL4AI_REDIS_SERVICE is required"):
        rollout_tasks._verify_redis(application()["env"])
