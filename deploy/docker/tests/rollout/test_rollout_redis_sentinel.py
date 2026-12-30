"""Rollout policy and quorum verification tests for Sentinel-managed Redis/Valkey."""

from __future__ import annotations

import pytest

import rollout_policy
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
    app["env"] = app["env"].removesuffix("\nREDIS_HOST=shared-redis.example") + "\n" + "\n".join(lines)
    return app


def test_policy_and_running_spec_accept_sentinel_environment() -> None:
    app = _sentinel_app()
    rollout_policy._policy(app)

    spec = service_spec()
    spec["TaskTemplate"]["ContainerSpec"]["Env"] = [
        line.replace("${{vault.example-prod.REDIS_APP_PASSWORD}}", "resolved-secret")
        for line in app["env"].splitlines()
    ]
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
