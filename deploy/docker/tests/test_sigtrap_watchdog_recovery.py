"""Boundary tests for SIGTRAP (error_code=5), renderer_crash_count, and pool recycle."""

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
    from utils import BrowserWatchdogSettings

    defaults = BrowserWatchdogSettings.from_config({})
    assert defaults.renderer_crash_limit == 2

    custom = BrowserWatchdogSettings.from_config(
        {"crawler": {"pool": {"watchdog": {"renderer_crash_limit": 4}}}}
    )
    assert custom.renderer_crash_limit == 4

    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="renderer_crash_limit"):
            BrowserWatchdogSettings.from_config(
                {"crawler": {"pool": {"watchdog": {"renderer_crash_limit": bad}}}}
            )


@pytest.mark.asyncio
async def test_sigtrap_error_code_5_recycles_on_release_and_clears_after_restart(
    isolated_pool, monkeypatch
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
        {"targetId": "target-5", "status": "crashed", "errorCode": 5},
        observed_at=now,
    )
    telemetry = collect_renderer_crash_telemetry(
        manager, crashed_at=now, target_id="target-5"
    )
    assert telemetry.error_code == 5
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
async def test_intermittent_crashes_recycle_when_consecutive_failures_reset(
    isolated_pool,
):
    manager = BrowserManager(browser_config=BrowserConfig(headless=True))
    manager.browser = SimpleNamespace(is_connected=lambda: True)
    manager._owns_browser_process = lambda: True

    # Deliberate watchdog kill increments renderer_crash_count, not unexpected crashes.
    kill = RendererKill(
        killed_at=50.0,
        reason="rss",
        renderer_pid=99,
        browser_pid=10,
        rss_bytes=900,
        rss_limit_bytes=700,
    )
    manager.renderer_kills.append(kill)
    collect_renderer_crash_telemetry(manager, crashed_at=50.0, renderer_kill=kill)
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

    # Drain task finishes cleanly with mocked recycle hook.
    manager._restart_browser = AsyncMock(return_value=True)
    await asyncio.wait_for(manager._pool_recycle_task, timeout=2.0)
    await asyncio.wait_for(manager._recycle_task, timeout=2.0)


@pytest.mark.asyncio
async def test_probe_browser_flags_disconnected_browser_and_unattributed_sigtrap(
    isolated_pool,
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
        target_crashes=[TargetCrashEvent(observed_at=1.0, error_code=5)],
        request_pool_recycle=reasons.append,
        browser=SimpleNamespace(
            is_connected=lambda: True,
            contexts=[],
        ),
        default_context=None,
    )
    # _probe_browser detects unattributed SIGTRAP in target_crashes immediately.
    unattributed.browser.new_cdp_session = AsyncMock(
        return_value=SimpleNamespace(
            send=AsyncMock(return_value={}), detach=AsyncMock()
        )
    )
    await isolated_pool._probe_browser(_crawler(unattributed))
    assert reasons == ["renderer sigtrap crash"]
