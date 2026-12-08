"""Boundary tests for SIGTRAP (5/133), crash counts, and pool recycle."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from crawl4ai.async_configs import BrowserConfig
from crawl4ai.browser_manager import (
    BrowserManager,
    RendererKill,
    TargetCrashEvent,
    collect_renderer_crash_telemetry,
)


@pytest.fixture
def isolated_pool(monkeypatch):
    import crawler_pool

    monkeypatch.setattr(crawler_pool, "PERMANENT", None)
    monkeypatch.setattr(crawler_pool, "HOT_POOL", {})
    monkeypatch.setattr(crawler_pool, "COLD_POOL", {})
    return crawler_pool


def _crawler(manager):
    return SimpleNamespace(crawler_strategy=SimpleNamespace(browser_manager=manager))


def test_watchdog_settings_validate_renderer_crash_limit():
    from utils import BrowserWatchdogSettings, load_config

    defaults = BrowserWatchdogSettings.from_config({})
    assert defaults.renderer_crash_limit == 2
    assert defaults.interval_seconds == 1.0
    assert load_config()["crawler"]["pool"]["watchdog"]["interval_seconds"] == 1.0

    custom = BrowserWatchdogSettings.from_config(
        {"crawler": {"pool": {"watchdog": {"renderer_crash_limit": 4}}}}
    )
    assert custom.renderer_crash_limit == 4

    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="renderer_crash_limit"):
            BrowserWatchdogSettings.from_config(
                {"crawler": {"pool": {"watchdog": {"renderer_crash_limit": bad}}}}
            )


@pytest.mark.parametrize("sigtrap_code", [5, 133])
@pytest.mark.asyncio
async def test_sigtrap_error_codes_recycle_on_release_and_clear_after_restart(
    isolated_pool, monkeypatch, sigtrap_code
):
    monkeypatch.setattr(isolated_pool, "ADMISSION_SEM", asyncio.Semaphore(1))
    await isolated_pool.ADMISSION_SEM.acquire()
    manager = BrowserManager(browser_config=BrowserConfig(headless=True))
    manager.browser = SimpleNamespace(is_connected=lambda: True)
    manager.browser_pid = 4321
    manager._owns_browser_process = lambda: True

    started_called = asyncio.Event()

    async def fake_restart():
        await manager._started_browser()
        started_called.set()
        return True

    manager._restart_browser = fake_restart
    manager._attribute_browser_pid = AsyncMock()
    manager._attach_target_crash_monitor = AsyncMock()

    now = time.monotonic()
    manager.record_target_crash(
        {
            "targetId": f"target-{sigtrap_code}",
            "status": "crashed",
            "errorCode": sigtrap_code,
        },
        observed_at=now,
    )
    telemetry = collect_renderer_crash_telemetry(
        manager, crashed_at=now, target_id=f"target-{sigtrap_code}"
    )
    assert telemetry.error_code == sigtrap_code
    assert manager.fatal_crash_error_code == sigtrap_code
    # Single SIGTRAP keeps consecutive_failures under limit (3).
    manager.consecutive_failures = 1

    crawler = _crawler(manager)
    isolated_pool._set_active_requests(crawler, 1)

    await isolated_pool.release_crawler(crawler)
    # Recovery begins synchronously on release without waiting for 5s watchdog tick.
    assert manager._pool_recycle_pending is True
    assert manager.pool_recycle_reason == "renderer sigtrap crash"
    assert not manager._recycle_done.is_set()

    await asyncio.wait_for(manager._pool_recycle_task, timeout=2.0)
    await asyncio.wait_for(manager._recycle_task, timeout=2.0)
    assert started_called.is_set()
    assert manager._recycle_done.is_set()
    assert manager.fatal_crash_error_code is None
    assert manager.renderer_crash_count == 0
    assert manager.unexpected_renderer_crash_count == 0
    assert manager.consecutive_failures == 0
    assert isolated_pool._is_live(crawler) is True
    assert manager._pool_recycle_pending is False


@pytest.mark.asyncio
async def test_claimed_deliberate_kills_do_not_trip_renderer_crash_limit(
    isolated_pool,
):
    manager = BrowserManager(browser_config=BrowserConfig(headless=True))
    manager.browser = SimpleNamespace(is_connected=lambda: True)
    manager.browser_pid = 10
    manager._owns_browser_process = lambda: True

    # Two deliberate watchdog kills popped via attribute_renderer_kill leave
    # renderer_kills empty while incrementing renderer_crash_count to limit (2).
    for idx, reason in enumerate(("rss", "cpu")):
        kill_ts = 50.0 + idx
        manager.renderer_kills.append(
            RendererKill(
                killed_at=kill_ts,
                reason=reason,
                renderer_pid=90 + idx,
                browser_pid=10,
                rss_bytes=900,
                rss_limit_bytes=700,
            )
        )
        claimed = manager.attribute_renderer_kill(kill_ts, 2.0, browser_pid=10)
        assert claimed is not None
        collect_renderer_crash_telemetry(
            manager, crashed_at=kill_ts, renderer_kill=claimed
        )

    assert len(manager.renderer_kills) == 0
    assert manager.renderer_crash_count == 2
    assert manager.unexpected_renderer_crash_count == 0

    crawler = _crawler(manager)
    assert isolated_pool._is_live(crawler) is True
    assert manager._pool_recycle_pending is False

    # Crash #1 (unexpected), then an unrelated success resets consecutive_failures = 0.
    t1 = time.monotonic()
    manager.record_target_crash(
        {"targetId": "t1", "status": "crashed", "errorCode": 11}, observed_at=t1
    )
    collect_renderer_crash_telemetry(manager, crashed_at=t1, target_id="t1")
    manager.consecutive_failures = 0
    assert isolated_pool._is_live(crawler) is True
    assert manager._pool_recycle_pending is False

    # Crash #2 hits WATCHDOG.renderer_crash_limit (2) with consecutive_failures == 0.
    t2 = time.monotonic()
    manager.record_target_crash(
        {"targetId": "t2", "status": "crashed", "errorCode": 11}, observed_at=t2
    )
    collect_renderer_crash_telemetry(manager, crashed_at=t2, target_id="t2")
    assert isolated_pool._is_live(crawler) is True
    assert manager._pool_recycle_pending is True
    assert manager.pool_recycle_reason == "renderer crash limit"

    manager._restart_browser = AsyncMock(return_value=True)
    await asyncio.wait_for(manager._pool_recycle_task, timeout=2.0)
    await asyncio.wait_for(manager._recycle_task, timeout=2.0)


@pytest.mark.parametrize("sigtrap_code", [5, 133])
@pytest.mark.asyncio
async def test_probe_browser_flags_disconnected_browser_and_unattributed_sigtrap(
    isolated_pool, sigtrap_code
):
    disconnected_manager = SimpleNamespace(
        _closing=False,
        _recycling=False,
        pool_recycle_requested=False,
        _pool_recycle_pending=False,
        consecutive_failures=0,
        browser=SimpleNamespace(is_connected=lambda: False),
        default_context=None,
    )
    assert await isolated_pool._probe_browser(_crawler(disconnected_manager)) is True

    reasons: list[str] = []
    unattributed = SimpleNamespace(
        _closing=False,
        _recycling=False,
        pool_recycle_requested=False,
        _pool_recycle_pending=False,
        consecutive_failures=0,
        target_crashes=[TargetCrashEvent(observed_at=1.0, error_code=sigtrap_code)],
        request_pool_recycle=reasons.append,
        browser=SimpleNamespace(
            is_connected=lambda: True,
            contexts=[],
        ),
        default_context=None,
    )
    unattributed.browser.new_browser_cdp_session = AsyncMock(
        return_value=SimpleNamespace(
            send=AsyncMock(return_value={}), detach=AsyncMock()
        )
    )
    await isolated_pool._probe_browser(_crawler(unattributed))
    assert reasons == ["renderer sigtrap crash"]


def test_read_statm_rss_bytes_and_watch_renderers_records_last_rss(
    isolated_pool, monkeypatch, tmp_path
):
    import os

    proc_dir = tmp_path / "12345"
    proc_dir.mkdir()
    (proc_dir / "statm").write_text("1000 256 100 10 0 200 0\n")
    assert isolated_pool._read_statm_rss_bytes(12345, proc_root=tmp_path) == 256 * isolated_pool._PAGE_SIZE
    assert isolated_pool._read_statm_rss_bytes(os.getpid()) > 0

    with pytest.raises(isolated_pool.psutil.NoSuchProcess):
        isolated_pool._read_statm_rss_bytes(999999, proc_root=tmp_path)

    manager = BrowserManager(browser_config=BrowserConfig(headless=True))
    manager.browser_pid = 1234
    renderers = [
        SimpleNamespace(
            pid=401,
            cmdline=lambda: ["chrome", "--type=renderer"],
            create_time=lambda: 10.0,
            cpu_times=lambda: SimpleNamespace(user=0.0, system=0.0),
            memory_info=lambda: SimpleNamespace(rss=128 * 1024 * 1024),
            kill=lambda: None,
        ),
        SimpleNamespace(
            pid=402,
            cmdline=lambda: ["chrome", "--type=renderer"],
            create_time=lambda: 11.0,
            cpu_times=lambda: SimpleNamespace(user=0.0, system=0.0),
            memory_info=lambda: SimpleNamespace(rss=640 * 1024 * 1024),
            kill=lambda: None,
        ),
    ]
    monkeypatch.setattr(
        isolated_pool.psutil,
        "Process",
        lambda pid: SimpleNamespace(
            children=lambda recursive=True: renderers,
            memory_info=lambda: SimpleNamespace(rss=64 * 1024 * 1024),
        ),
    )
    monkeypatch.setattr(isolated_pool, "_runnable_ns_by_tid", lambda _pid: {})

    isolated_pool._watch_renderers(_crawler(manager), 1.0)
    assert manager.last_renderer_rss_bytes == 640 * 1024 * 1024

    telemetry = collect_renderer_crash_telemetry(manager, crashed_at=2.0)
    assert telemetry.last_renderer_rss_bytes == 640 * 1024 * 1024
    assert telemetry.to_dict()["last_renderer_rss_bytes"] == 640 * 1024 * 1024
