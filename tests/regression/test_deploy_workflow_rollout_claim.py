"""The two production jobs share a queued rollout lane, not a Docker host."""

import os
import subprocess
import time
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(params=[("ci-deploy", "deploy"), ("crawl4ai-recycle", "recycle")])
def job(request):
    workflow, name = request.param
    spec = yaml.safe_load((ROOT / f".github/workflows/{workflow}.yml").read_text())
    return name, spec["jobs"][name]


def test_both_rollout_jobs_preserve_queued_work_on_the_full_runner_pool(job):
    _, spec = job
    assert spec["runs-on"] == ["self-hosted", "Linux", "X64", "williamacallahan"]
    assert spec["concurrency"] == {"group": "crawl4ai-production-rollout", "queue": "max"}


def test_budget_includes_job_setup(job, tmp_path):
    from deploy.docker import verify_rollout

    _, spec = job
    assert spec["timeout-minutes"] == verify_rollout.JOB_TIMEOUT_MINUTES
    env_path = tmp_path / "github-env"
    before = int(time.time())
    subprocess.run(["bash", "-ec", spec["steps"][0]["run"]],
                   env={**os.environ, "GITHUB_ENV": str(env_path)}, check=True, timeout=5)
    key, started = env_path.read_text().strip().split("=", 1)
    assert key == "ROLLOUT_JOB_STARTED_AT"
    assert before <= int(started) <= int(time.time())


def test_workflow_uses_the_shared_rollout_command_and_keeps_debug_output_private(job, tmp_path):
    name, spec = job
    step = next(step for step in spec["steps"] if "DOKPLOY_API_KEY" in step.get("env", {}))
    executable = tmp_path / ".venv/bin/python"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/bash\n"
                          'test "$1" = deploy/docker/verify_rollout.py || exit 2\n'
                          'test "$2" = "$EXPECTED_COMMAND" || exit 2\n'
                          'test -n "$ROLLOUT_MONITOR_PATH" || exit 2\n'
                          "echo 'rollout failure: safe message'\n"
                          "echo 'private details' >&2\n"
                          "exit 1\n")
    executable.chmod(0o700)
    env = {**os.environ, "HOME": str(tmp_path), "GITHUB_RUN_ID": "1", "GITHUB_RUN_ATTEMPT": "2",
           "EXPECTED_COMMAND": name}
    result = subprocess.run(["bash", "-c", step["run"]], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 1
    assert result.stdout == "rollout failure: safe message\n"
    assert result.stderr == ""
    assert (tmp_path / f".local/state/crawl4ai-rollouts/1-2/{name}.log").read_text() == "private details\n"
