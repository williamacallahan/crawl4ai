"""Browser-wide process-tree RSS kill and non-crash error attribution tests."""

import asyncio
import sys
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from playwright.async_api import Error as PlaywrightError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import crawler_pool
from crawl4ai import BrowserConfig, CrawlerRunConfig
from crawl4ai.async_crawler_strategy import (
    AsyncPlaywrightCrawlerStrategy,
    RendererResourceLimitError,
)
from crawl4ai.browser_manager import BrowserManager, RendererKill


class _ChildProcess:
    pid = 42

    def __init__(self, arguments, rss):
        self.arguments = arguments
        self.rss = rss
        self.killed = 0

    def create_time(self):
        return 123.0

    def cmdline(self):
        return self.arguments

    def cpu_times(self):
        return SimpleNamespace(user=0.0, system=0.0)

    def memory_info(self):
        return SimpleNamespace(rss=self.rss)

    def kill(self):
        self.killed += 1


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr(crawler_pool, "PERMANENT", None)
    monkeypatch.setattr(crawler_pool, "DEFAULT_CONFIG_SIG", None)
    monkeypatch.setattr(crawler_pool, "HOT_POOL", {})
    monkeypatch.setattr(crawler_pool, "COLD_POOL", {})
    monkeypatch.setattr(crawler_pool, "LAST_USED", {})
    monkeypatch.setattr(crawler_pool, "USAGE_COUNT", {})
    monkeypatch.setattr(crawler_pool, "LOCK", asyncio.Lock())
    monkeypatch.setattr(crawler_pool, "ADMISSION_SEM", asyncio.Semaphore(0))
    monkeypatch.setattr(crawler_pool, "_CLOSE_TASKS", set())
    monkeypatch.setattr(crawler_pool, "_RENDERER_SAMPLES", {})
    monkeypatch.setattr(crawler_pool, "RENDERER_KILLS", {"cpu": 0, "rss": 0})
    return crawler_pool


def test_non_renderer_rss_over_kill_cap_kills_tree_and_reports_limit(pool, monkeypatch):
    manager = SimpleNamespace(
        browser=SimpleNamespace(is_connected=lambda: True),
        browser_pid=1234,
        _recycling=False,
        _closing=False,
        pool_recycle_requested=False,
        _pool_recycle_pending=False,
        consecutive_failures=0,
        renderer_kills=deque(maxlen=12),
    )

    def request_pool_recycle(reason):
        manager._recycle_due = True
        manager.pool_recycle_reason = reason

    manager.request_pool_recycle = Mock(side_effect=request_pool_recycle)
    target = SimpleNamespace(
        crawler_strategy=SimpleNamespace(browser_manager=manager),
        active_requests=1,
    )
    child = _ChildProcess(
        ["chromium", "--type=gpu-process"],
        (pool.WATCHDOG.browser_rss_kill_mb + 100) * 1024 * 1024,
    )
    browser_proc = Mock()
    browser_proc.pid = manager.browser_pid
    browser_proc.children.return_value = [child]
    browser_proc.memory_info.return_value = SimpleNamespace(rss=200 * 1024 * 1024)
    browser_proc.kill = Mock()
    monkeypatch.setattr(pool.psutil, "Process", lambda _pid: browser_proc)
    monkeypatch.setattr(pool, "_runnable_ns_by_tid", lambda _pid: {})

    pool._watch_renderers(target, now := time.monotonic())
    assert browser_proc.kill.call_count == 1
    assert child.killed == 1
    assert manager.pool_recycle_reason == "browser process tree rss limit"
    assert pool.RENDERER_KILLS["rss"] == 1
    assert len(manager.renderer_kills) == 1
    kill = manager.renderer_kills[0]
    assert kill.browser_pid == manager.browser_pid
    assert kill.renderer_pid == manager.browser_pid

    # Repeated ticks do not append a duplicate kill entry.
    pool._watch_renderers(target, now + 1.0)
    assert len(manager.renderer_kills) == 1

    # Browser-wide kill remains visible to multiple in-flight pages.
    real_manager = BrowserManager.__new__(BrowserManager)
    real_manager.renderer_kills = manager.renderer_kills
    real_manager.browser_pid = manager.browser_pid
    assert real_manager.attribute_renderer_kill(now + 0.5, 2.0, browser_pid=manager.browser_pid) == kill
    assert real_manager.attribute_renderer_kill(now + 0.6, 2.0, browser_pid=manager.browser_pid) == kill

    strategy = AsyncPlaywrightCrawlerStrategy.__new__(AsyncPlaywrightCrawlerStrategy)
    strategy._page_crash_errors = {}
    strategy.browser_manager = real_manager
    with pytest.raises(RendererResourceLimitError, match="renderer_memory_limit"):
        strategy._raise_if_page_crashed(Mock())


@pytest.mark.asyncio
async def test_non_crashed_target_closed_during_browser_kill_reports_limit():
    kill = RendererKill(
        killed_at=time.monotonic(),
        reason="rss",
        renderer_pid=4242,
        browser_pid=4242,
        rss_bytes=2200 * 1024 * 1024,
        rss_limit_bytes=2048 * 1024 * 1024,
    )
    manager = BrowserManager.__new__(BrowserManager)
    manager.browser_pid = 4242
    manager.renderer_kills = deque([kill])
    manager._closing = False
    manager._recycling = False
    manager._recycle_due = False
    manager.pool_recycle_requested = True
    manager._pool_recycle_pending = True
    manager.consecutive_failures = 0
    manager.renderer_crash_count = 0
    manager.unexpected_renderer_crash_count = 0
    manager.get_page = AsyncMock(
        side_effect=PlaywrightError("Target page, context or browser has been closed")
    )
    manager.attribute_target_crash = Mock(return_value=None)

    strategy = AsyncPlaywrightCrawlerStrategy.__new__(AsyncPlaywrightCrawlerStrategy)
    strategy.browser_config = BrowserConfig()
    strategy.browser_manager = manager
    strategy._page_crash_errors = {}
    strategy._downloaded_files = []

    with pytest.raises(RendererResourceLimitError, match="renderer_memory_limit") as exc_info:
        await strategy._crawl_web_impl("https://example.com", CrawlerRunConfig())

    assert exc_info.value.outcome == "renderer_memory_limit"
    assert getattr(exc_info.value, "failure_telemetry")["hop"] == "renderer"
    assert manager.consecutive_failures == 0
