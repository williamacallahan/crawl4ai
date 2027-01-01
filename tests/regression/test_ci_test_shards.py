"""Regression guards for 4-way CI test sharding and composite workflow actions."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_shards_module():
    path = REPO_ROOT / "scripts" / "ci_test_shards.py"
    spec = importlib.util.spec_from_file_location("ci_test_shards", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _collect_files(args: list[str]) -> set[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{REPO_ROOT / 'deploy' / 'docker'}"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "--no-header", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    # Exit 5 means 0 tests matched `-m`; any other non-zero exit is a collection error.
    assert result.returncode in (0, 5), (
        f"pytest --collect-only failed (exit {result.returncode}):\n"
        f"{result.stdout}\n{result.stderr}"
    )
    return {line.split("::", 1)[0] for line in result.stdout.splitlines() if "::" in line}


def test_ci_deploy_workflow_wires_four_concurrent_test_shards() -> None:
    shards = _load_shards_module()
    ci_deploy = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci-deploy.yml").read_text())
    recycle = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "crawl4ai-recycle.yml").read_text())

    paths_ignore = ci_deploy[True]["push"]["paths-ignore"] if True in ci_deploy else ci_deploy["on"]["push"]["paths-ignore"]
    assert ".github/workflows/ci-deploy.yml" not in paths_ignore

    test_job = ci_deploy["jobs"]["test"]
    assert test_job["runs-on"] == "ubuntu-24.04"
    assert test_job["strategy"] == {
        "fail-fast": False,
        "matrix": {"shard": list(shards.SHARD_NAMES)},
    }

    steps = test_job["steps"]
    setup_uv = next(step for step in steps if str(step.get("uses", "")).startswith("astral-sh/setup-uv"))
    assert setup_uv["with"]["enable-cache"] is True
    assert setup_uv["with"]["cache-dependency-glob"] == "uv.lock"

    loc_step = next(step for step in steps if step.get("name") == "Line-count cap")
    assert loc_step["if"] == "matrix.shard == 'unit-1'"

    container_steps = [
        step for step in steps
        if "ci-redis" in step.get("run", "") or "ci-valkey" in step.get("run", "")
    ]
    assert len(container_steps) == 2
    assert all("matrix.shard == 'redis-valkey'" in step.get("if", "") for step in container_steps)

    gate_step = next(step for step in steps if str(step.get("name", "")).startswith("Unit gate"))
    assert 'scripts/ci_test_shards.py run "${{ matrix.shard }}"' in gate_step["run"]

    for action_name in ("registry-auth", "rollout-env"):
        action = yaml.safe_load((REPO_ROOT / ".github" / "actions" / action_name / "action.yml").read_text())
        assert action["runs"]["using"] == "composite"

    for job_name in ("build", "merge"):
        assert any(
            step.get("uses") == "./.github/actions/registry-auth"
            for step in ci_deploy["jobs"][job_name]["steps"]
        )
    assert any(
        step.get("uses") == "./.github/actions/rollout-env"
        for step in ci_deploy["jobs"]["deploy"]["steps"]
    )
    assert any(
        step.get("uses") == "./.github/actions/rollout-env"
        for step in recycle["jobs"]["recycle"]["steps"]
    )


def test_shards_partition_all_discovered_tests_without_overlap() -> None:
    shards = _load_shards_module()
    discovered = shards.discover_test_files()
    per_shard = {name: shards.shard_files(name) for name in shards.SHARD_NAMES}

    for name, files in per_shard.items():
        assert files, f"shard {name} must not be empty"
        assert len(files) == len(set(files)), f"duplicate files inside {name}"

    combined = [path for files in per_shard.values() for path in files]
    assert len(combined) == len(set(combined)), "a test file appeared in more than one shard"
    assert sorted(combined) == discovered


def test_redis_and_valkey_tests_are_isolated_to_redis_valkey_shard() -> None:
    shards = _load_shards_module()
    redis_shard = set(shards.shard_files(shards.REDIS_VALKEY_SHARD))
    expected_redis_tests = {
        "deploy/docker/tests/test_archive_budget.py",
        "deploy/docker/tests/test_client_disconnect_cancels_crawl.py",
        "deploy/docker/tests/test_crawl_job_durability.py",
        "deploy/docker/tests/test_crawl_job_queue_redis.py",
        "deploy/docker/tests/test_liveness_readiness.py",
        "deploy/docker/tests/test_redis_auth_probe.py",
        "deploy/docker/tests/test_redis_failover_reconnect.py",
    }
    assert expected_redis_tests <= redis_shard

    for unit_name in shards.UNIT_SHARDS:
        for rel in shards.shard_files(unit_name):
            assert not shards.requires_redis_or_valkey(REPO_ROOT / rel), (
                f"{rel} requires live Redis/Valkey and must stay out of {unit_name}"
            )


def test_dynamic_discovery_routes_new_unit_and_redis_tests_issue_72(tmp_path: Path) -> None:
    shards = _load_shards_module()
    for target in shards.TEST_TARGETS:
        dest = tmp_path / target
        if target.endswith("/"):
            dest.mkdir(parents=True, exist_ok=True)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text("def test_seed():\n    assert True\n", encoding="utf-8")

    ignored = tmp_path / "deploy/docker/tests/test_1_basic.py"
    ignored.write_text("def test_ignored():\n    assert False\n", encoding="utf-8")

    new_redis = tmp_path / "deploy/docker/tests/test_new_redis_feature.py"
    redis_key = f"{'redis'.upper()}_URL"
    new_redis.write_text(
        f'import os\ndef test_redis():\n    return os.environ["{redis_key}"]\n',
        encoding="utf-8",
    )
    new_valkey = tmp_path / "tests/regression/test_new_valkey_feature.py"
    valkey_key = f"{'valkey_sentinel'.upper()}_TEST_ENDPOINTS"
    new_valkey.write_text(
        f'import os\ndef test_valkey():\n    return os.environ["{valkey_key}"]\n',
        encoding="utf-8",
    )

    new_units = [
        tmp_path / "deploy/docker/tests/test_new_unit_alpha.py",
        tmp_path / "tests/regression/test_new_unit_beta.py",
        tmp_path / "tests/deep_crwaling/test_new_unit_gamma.py",
    ]
    for path in new_units:
        path.write_text("def test_ok():\n    assert True\n", encoding="utf-8")

    by_shard = {name: set(shards.shard_files(name, root=tmp_path)) for name in shards.SHARD_NAMES}
    all_assigned = {path for files in by_shard.values() for path in files}
    assert "deploy/docker/tests/test_1_basic.py" not in all_assigned
    assert {
        "deploy/docker/tests/test_new_redis_feature.py",
        "tests/regression/test_new_valkey_feature.py",
    } == by_shard[shards.REDIS_VALKEY_SHARD]

    unit_assigned = {
        path for name in shards.UNIT_SHARDS for path in by_shard[name]
    }
    for path in new_units:
        rel = path.relative_to(tmp_path).as_posix()
        assert rel in unit_assigned
        assert sum(rel in by_shard[name] for name in shards.UNIT_SHARDS) == 1


def test_shards_cover_100_percent_of_baseline_non_browser_non_network_collection() -> None:
    shards = _load_shards_module()
    baseline_args = [
        "-m",
        shards.PYTEST_MARKER_EXPR,
        *shards.TEST_TARGETS,
        *(f"--ignore={path}" for path in sorted(shards.TEST_IGNORES)),
    ]
    baseline_files = _collect_files(baseline_args)
    assert baseline_files

    assigned_lists = [shards.shard_files(name) for name in shards.SHARD_NAMES]
    assigned_union = {path for files in assigned_lists for path in files}
    assert sum(len(files) for files in assigned_lists) == len(assigned_union)

    missing = baseline_files - assigned_union
    assert not missing, f"baseline collected files missing from CI shards: {sorted(missing)}"

    extra = sorted(assigned_union - baseline_files)
    if extra:
        extra_collected = _collect_files(["-m", shards.PYTEST_MARKER_EXPR, *extra])
        assert not extra_collected, f"shards collected extra files outside baseline: {sorted(extra_collected)}"
