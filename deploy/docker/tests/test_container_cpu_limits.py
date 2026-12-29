"""Boundary and preservation tests for container CPU limits and thread bounds."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

DOCKER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if DOCKER_DIR not in sys.path:
    sys.path.insert(0, DOCKER_DIR)

import api  # noqa: E402
import crawl_job_worker  # noqa: E402
import utils  # noqa: E402
from crawl4ai import BrowserConfig  # noqa: E402
from crawl4ai.browser_manager import BrowserManager  # noqa: E402

_V2_CPU_MAX = "/sys/fs/cgroup/cpu.max"
_V1_QUOTA = "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"
_V1_PERIOD = "/sys/fs/cgroup/cpu/cpu.cfs_period_us"
_INTERCEPT = {_V2_CPU_MAX, _V1_QUOTA, _V1_PERIOD}


def _patch_cpu_cgroup(monkeypatch, files: dict[str, str]):
    real_exists = Path.exists
    real_read_text = Path.read_text
    exist_set = set(files)

    def exists(self, *args, **kwargs):
        if str(self) in _INTERCEPT:
            return str(self) in exist_set
        return real_exists(self, *args, **kwargs)

    def read_text(self, *args, **kwargs):
        if str(self) in _INTERCEPT:
            try:
                return files[str(self)]
            except KeyError as error:
                raise FileNotFoundError(str(self)) from error
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", exists)
    monkeypatch.setattr(Path, "read_text", read_text)


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ({_V2_CPU_MAX: "400000 100000\n"}, 4.0),
        ({_V2_CPU_MAX: "200000 100000\n"}, 2.0),
        ({_V2_CPU_MAX: "50000 100000\n"}, 0.5),
        ({_V2_CPU_MAX: "max 100000\n"}, None),
        ({_V2_CPU_MAX: "0 100000\n"}, None),
        ({_V2_CPU_MAX: "100000 0\n"}, None),
        ({_V2_CPU_MAX: "malformed\n"}, None),
        # When v2 cpu.max says unlimited, do not fall through to v1.
        ({_V2_CPU_MAX: "max 100000\n", _V1_QUOTA: "200000\n", _V1_PERIOD: "100000\n"}, None),
        ({_V1_QUOTA: "400000\n", _V1_PERIOD: "100000\n"}, 4.0),
        ({_V1_QUOTA: "-1\n", _V1_PERIOD: "100000\n"}, None),
        ({_V1_QUOTA: "200000\n", _V1_PERIOD: "0\n"}, None),
        ({}, None),
    ],
)
def test_get_container_cpu_limit_reads_v2_v1_and_unlimited(monkeypatch, files, expected):
    _patch_cpu_cgroup(monkeypatch, files)
    actual = utils.get_container_cpu_limit()
    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    ("files", "host_cpus", "expected_workers"),
    [
        # Reproduction: 32-core host must not inflate container pools to 32 threads.
        ({_V2_CPU_MAX: "200000 100000\n"}, 32, 4),
        ({_V2_CPU_MAX: "300000 100000\n"}, 32, 6),
        ({_V2_CPU_MAX: "400000 100000\n"}, 32, 8),
        ({_V2_CPU_MAX: "50000 100000\n"}, 32, 4),
        ({_V2_CPU_MAX: "1600000 100000\n"}, 32, 8),
        ({_V2_CPU_MAX: "max 100000\n"}, 32, 8),
        ({_V2_CPU_MAX: "max 100000\n"}, 1, 4),
        ({}, 24, 8),
        ({}, None, 4),
    ],
)
def test_default_thread_pool_workers_clamps_to_cgroup_budget(
    monkeypatch, files, host_cpus, expected_workers
):
    _patch_cpu_cgroup(monkeypatch, files)
    monkeypatch.setattr(os, "cpu_count", lambda: host_cpus)
    assert utils.default_thread_pool_workers() == expected_workers


def test_configure_default_executor_bounds_to_thread_pool(monkeypatch):
    _patch_cpu_cgroup(monkeypatch, {_V2_CPU_MAX: "200000 100000\n"})
    monkeypatch.setattr(os, "cpu_count", lambda: 32)
    barrier = threading.Barrier(4, timeout=2.0)

    def run_wave_task() -> tuple[int, str]:
        barrier.wait()
        current = threading.current_thread()
        return current.ident or 0, current.name

    async def exercise():
        utils.configure_default_executor()
        return await asyncio.gather(*(asyncio.to_thread(run_wave_task) for _ in range(8)))

    results = asyncio.run(exercise())
    thread_ids = {tid for tid, _ in results}
    thread_names = {name for _, name in results}
    assert len(thread_ids) == 4
    assert all(name.startswith("crawl4ai-worker_") for name in thread_names)


def test_run_worker_installs_bounded_default_executor_before_queue_startup(monkeypatch):
    installed: list[str] = []

    class _StopAfterConfigure(RuntimeError):
        pass

    def fake_configure():
        installed.append("configured")
        raise _StopAfterConfigure("stop")

    monkeypatch.setattr(crawl_job_worker, "load_config", lambda: {"logging": {"level": "INFO", "format": "%(message)s"}})
    monkeypatch.setattr(crawl_job_worker, "setup_logging", lambda _cfg: None)
    monkeypatch.setattr(crawl_job_worker, "configure_default_executor", fake_configure)

    with pytest.raises(_StopAfterConfigure):
        asyncio.run(crawl_job_worker.run_worker())

    assert installed == ["configured"]


def test_server_lifespan_installs_bounded_default_executor_at_startup(
    monkeypatch, server_module
):
    installed: list[str] = []

    class _StopAfterConfigure(RuntimeError):
        pass

    def fake_configure():
        installed.append("configured")
        raise _StopAfterConfigure("stop")

    monkeypatch.setattr(server_module, "_resolve_auth", lambda: None)
    monkeypatch.setattr(server_module, "configure_default_executor", fake_configure)
    monkeypatch.setattr(server_module, "close_all", AsyncMock())

    async def exercise():
        async with server_module.lifespan(server_module.app):
            pass

    with pytest.raises(_StopAfterConfigure):
        asyncio.run(exercise())

    assert installed == ["configured"]


def test_shipped_browser_args_cap_raster_threads_for_default_and_visual_configs(
    monkeypatch, server_module
):
    monkeypatch.delenv("CRAWL4AI_CHROMIUM_SANDBOX", raising=False)
    shipped = utils.load_config()

    policy_cfg = api._apply_server_browser_policy(BrowserConfig(headless=True), shipped)
    default_cfg = server_module.get_default_browser_config()
    visual_cfg = server_module.get_visual_browser_config()

    for cfg in (policy_cfg, default_cfg, visual_cfg):
        launch_args = BrowserManager(cfg)._build_browser_args()["args"]
        assert "--num-raster-threads=2" in launch_args
        assert "--aggressive-cache-discard" in launch_args
        assert "--js-flags=--max-old-space-size=1280" in launch_args

    assert "--disable-software-rasterizer" in default_cfg.extra_args
    assert "--disable-software-rasterizer" not in visual_cfg.extra_args
