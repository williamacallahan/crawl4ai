"""Rollout admission at the CLI and native service-spec boundaries."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import rollout_policy
from conftest import BASELINE, service_spec


def test_whitespace_delay_matches_shell_empty_fallback():
    for delay in ("   ", "\t", "  \t"):
        shell = subprocess.run(["bash", "-c", 'sleep "${CRAWL4AI_DRAIN_DELAY_SECONDS:-2}"'],
                               env={**os.environ, "CRAWL4AI_DRAIN_DELAY_SECONDS": delay},
                               capture_output=True, text=True, timeout=2)
        assert shell.returncode == 1
        with pytest.raises(ValueError, match="CRAWL4AI_DRAIN_DELAY_SECONDS"):
            rollout_policy._drain_budget_ns([f"CRAWL4AI_DRAIN_DELAY_SECONDS={delay}"])
    assert rollout_policy._drain_budget_ns([]) == 362_000_000_000
    assert rollout_policy._drain_budget_ns(["CRAWL4AI_DRAIN_DELAY_SECONDS="]) == 362_000_000_000
    # No whole-second truncation, and strtod's exponent/hex forms work.
    assert rollout_policy._drain_budget_ns(["CRAWL4AI_DRAIN_DELAY_SECONDS=2.5"]) == 362_500_000_000
    for delay in ("0e2", "0x0p0", " -0"):
        shell = subprocess.run(["sleep", delay], capture_output=True, timeout=2)
        assert shell.returncode == 0
        assert rollout_policy._drain_budget_ns([f"CRAWL4AI_DRAIN_DELAY_SECONDS={delay}"]) == 360_000_000_000


def test_no_rollout_subcommand_is_usage_error():
    command = Path(rollout_policy.__file__).with_name("verify_rollout.py")
    env = {key: value for key, value in os.environ.items() if not key.startswith("DOKPLOY_")}
    result = subprocess.run([sys.executable, str(command)], env=env,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 2
    assert "usage:" in result.stderr and "command" in result.stderr
    assert "rollout failure" not in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    ("subcommand", "setting", "configured_value"),
    [
        ("deploy", "CRAWL4AI_LLM_BASE_URL", None),
        ("deploy", "CRAWL4AI_REDIS_NODE", " "),
        ("deploy", "CRAWL4AI_REDIS_SERVICE", None),
        ("deploy", "CRAWL4AI_HEALTH_URLS", None),
        ("deploy", "CRAWL4AI_HEALTH_URLS", "https://crawler.example/health"),
        ("deploy", "CRAWL4AI_HEALTH_URLS", "https://crawler.example/health,https://crawler.example/health"),
        ("monitor", "CRAWL4AI_HEALTH_URLS", "https://crawler.example/health,"),
        ("evidence", "CRAWL4AI_HEALTH_URLS", ""),
    ],
)
def test_rollout_rejects_missing_configuration(subcommand, setting, configured_value):
    command = Path(rollout_policy.__file__).with_name("verify_rollout.py")
    env = {key: value for key, value in os.environ.items() if not key.startswith("DOKPLOY_")}
    if configured_value is None:
        env.pop(setting)
    else:
        env[setting] = configured_value

    result = subprocess.run(
        [sys.executable, str(command), subcommand], env=env,
        capture_output=True, text=True, timeout=10,
    )

    assert result.returncode == 1
    public_error, *_ = result.stderr.splitlines()
    assert public_error.startswith(f"rollout failure: command={subcommand} ")
    assert f'reason="{setting} ' in public_error
    assert "https://crawler.example" not in public_error
