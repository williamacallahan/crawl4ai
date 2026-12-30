"""Renderer watchdog resilience when /proc inspection hits descriptor exhaustion."""

import asyncio
import errno
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import crawler_pool


def _crawler(browser_pid=None):
    session = SimpleNamespace(send=AsyncMock(return_value={"product": "Chrome"}))
    browser = SimpleNamespace(
        new_browser_cdp_session=AsyncMock(return_value=session),
        is_connected=lambda: True,
    )
    manager = SimpleNamespace(
        browser=browser,
        browser_pid=browser_pid,
        _recycling=False,
        _closing=False,
        pool_recycle_requested=False,
        consecutive_failures=0,
        renderer_kills=deque(maxlen=12),
        request_pool_recycle=Mock(),
    )
    return SimpleNamespace(
        crawler_strategy=SimpleNamespace(browser_manager=manager),
        active_requests=1,
        close=AsyncMock(),
    )


@pytest.mark.asyncio
async def test_watchdog_pass_tolerates_emfile_without_skipping_browser_probes(monkeypatch):
    monkeypatch.setattr(crawler_pool, "PERMANENT", None)
    monkeypatch.setattr(crawler_pool, "COLD_POOL", {})
    monkeypatch.setattr(crawler_pool, "LOCK", asyncio.Lock())
    monkeypatch.setattr(crawler_pool, "_RENDERER_SAMPLES", {})

    emfile_target = _crawler(browser_pid=424242)
    healthy = _crawler()
    monkeypatch.setattr(crawler_pool, "HOT_POOL", {"emfile": emfile_target, "healthy": healthy})

    def raise_emfile(_pid):
        raise OSError(errno.EMFILE, "Too many open files")

    monkeypatch.setattr(crawler_pool.psutil, "Process", raise_emfile)
    await crawler_pool._watchdog_pass()

    healthy.crawler_strategy.browser_manager.browser.new_browser_cdp_session.assert_awaited_once()
    emfile_target.close.assert_not_awaited()
    healthy.close.assert_not_awaited()
