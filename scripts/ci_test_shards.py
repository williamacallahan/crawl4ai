"""Deterministic shard partitioning for CI unit and Redis/Valkey test gates.

Single owner of CI pytest targets, ignored live-server/browser opt-outs,
Redis/Valkey classification, and round-robin unit sharding.
"""

from __future__ import annotations

import argparse
import ast
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTEST_MARKER_EXPR = "not network and not browser"
REDIS_VALKEY_SHARD = "redis-valkey"
UNIT_SHARDS = ("unit-1", "unit-2", "unit-3")
SHARD_NAMES = (REDIS_VALKEY_SHARD, *UNIT_SHARDS)

# Directory discovery, not a file list: a test added by a PR runs
# automatically (issue #72). TEST_IGNORES is the explicit opt-out
# for files needing a live server/docker SDK (test_1..7, monitor
# demo) or an installed Playwright browser (the test_reg_* crawls).
TEST_TARGETS = (
    "deploy/docker/tests/",
    "tests/regression/",
    "tests/deep_crwaling/",
    "tests/deep_crawling/test_deep_crawl_resume.py",
    "tests/deep_crawling/test_bfs_start_url_dedup.py",
    "tests/unit/test_domain_mapper_concurrency.py",
    "tests/proxy/test_antibot_detector.py",
    "tests/test_pruning_per_call_min_word_threshold.py",
    "tests/async/test_content_filter_prune.py",
    "tests/deep_crawling/test_bfs_score_metadata_repro.py",
    "tests/deep_crawling/test_dfs_metadata_score.py",
    "tests/unit/test_domain_mapper_unit.py",
    "tests/unit/test_pdf_download_limits.py",
    "tests/unit/test_pdf_html_escaping.py",
    "tests/test_config_defaults.py",
    "tests/test_body_visibility_warning.py",
    "tests/test_placeholder_html_antibot.py",
    "tests/test_pdf_process_batch_concurrency.py",
    "tests/test_issue_1833_selector_sanitization.py",
    "tests/test_issue_2127_docker_pdf.py",
    "tests/test_docker_pdf_crawler_pairing.py",
)

TEST_IGNORES = frozenset({
    "deploy/docker/tests/test_1_basic.py",
    "deploy/docker/tests/test_2_memory.py",
    "deploy/docker/tests/test_3_pool.py",
    "deploy/docker/tests/test_4_concurrent.py",
    "deploy/docker/tests/test_5_pool_stress.py",
    "deploy/docker/tests/test_6_multi_endpoint.py",
    "deploy/docker/tests/test_7_cleanup.py",
    "deploy/docker/tests/test_monitor_demo.py",
    "tests/regression/test_cdp_session_leak.py",
    "tests/regression/test_reg_browser.py",
    "tests/regression/test_reg_content.py",
    "tests/regression/test_reg_core_crawl.py",
    "tests/regression/test_reg_deep_crawl.py",
    "tests/regression/test_reg_edge_cases.py",
    "tests/regression/test_reg_extraction.py",
})

_REDIS_ENV_NAMES = frozenset({
    "REDIS_URL",
    "VALKEY_SENTINEL_TEST_ENDPOINTS",
    "VALKEY_SENTINEL_TEST_MASTER",
})
_REDIS_FIXTURE_MODULES = frozenset({
    "test_archive_budget",
    "test_crawl_job_durability",
    "test_crawl_job_queue_redis",
    "test_crawl_job_redis_memory",
})


def _is_test_file(path: Path) -> bool:
    return path.suffix == ".py" and (path.name.startswith("test_") or path.name.endswith("_test.py"))


def requires_redis_or_valkey(path: Path) -> bool:
    """Return True when a test file depends on live Redis or Valkey Sentinel."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "redis_url":
            return True
        if isinstance(node, ast.arg) and node.arg == "redis_url":
            return True
        if isinstance(node, ast.alias) and (node.name == "redis_url" or node.asname == "redis_url"):
            return True
        if isinstance(node, ast.ImportFrom) and node.module in _REDIS_FIXTURE_MODULES:
            return True
        if isinstance(node, ast.Attribute) and node.attr == "redis_url":
            return True
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in _REDIS_ENV_NAMES:
            return True
    return False


def discover_test_files(root: Path = REPO_ROOT) -> list[str]:
    """Collect sorted test file paths relative to `root`, matching pytest discovery."""
    discovered: set[str] = set()
    for target in TEST_TARGETS:
        candidate = root / target
        if candidate.is_file():
            rel = candidate.relative_to(root).as_posix()
            if rel not in TEST_IGNORES:
                discovered.add(rel)
            continue
        if candidate.is_dir():
            for path in candidate.rglob("*.py"):
                if "__pycache__" in path.parts or not _is_test_file(path):
                    continue
                rel = path.relative_to(root).as_posix()
                if rel not in TEST_IGNORES:
                    discovered.add(rel)
    return sorted(discovered)


def shard_files(shard: str, root: Path = REPO_ROOT) -> list[str]:
    """Return the deterministic file list for one CI test shard."""
    if shard not in SHARD_NAMES:
        raise ValueError(f"unknown CI test shard {shard!r}; expected one of {SHARD_NAMES}")
    redis_files: list[str] = []
    unit_files: list[str] = []
    for rel in discover_test_files(root):
        if requires_redis_or_valkey(root / rel):
            redis_files.append(rel)
        else:
            unit_files.append(rel)
    if shard == REDIS_VALKEY_SHARD:
        return redis_files
    unit_index = UNIT_SHARDS.index(shard)
    return unit_files[unit_index :: len(UNIT_SHARDS)]


def pytest_command(shard: str, root: Path = REPO_ROOT, extra_args: list[str] | None = None) -> list[str]:
    """Build the exact pytest command for `shard`."""
    files = shard_files(shard, root)
    if not files:
        raise RuntimeError(f"CI test shard {shard!r} matched 0 test files")
    cmd = [sys.executable, "-m", "pytest", "-q", "--no-header", "-m", PYTEST_MARKER_EXPR]
    if extra_args:
        cmd.extend(extra_args)
    cmd.extend(files)
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("list", "run"):
        sub = subparsers.add_parser(name)
        sub.add_argument("shard", choices=SHARD_NAMES)
        if name == "run":
            sub.add_argument("pytest_args", nargs=argparse.REMAINDER)

    args = parser.parse_args(argv)
    if args.command == "list":
        for path in shard_files(args.shard):
            print(path)
        return 0

    env = dict(os.environ)
    pythonpath_entries = [str(REPO_ROOT), str(REPO_ROOT / "deploy" / "docker")]
    if existing := env.get("PYTHONPATH"):
        pythonpath_entries.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_entries)
    extra = [arg for arg in args.pytest_args if arg != "--"]
    return subprocess.run(
        pytest_command(args.shard, extra_args=extra),
        cwd=REPO_ROOT,
        env=env,
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
