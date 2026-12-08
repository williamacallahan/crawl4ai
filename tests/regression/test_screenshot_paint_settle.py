"""Boundary tests for screenshot paint-settle synchronization and crash propagation."""

import asyncio
import base64
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

from crawl4ai.async_configs import BrowserConfig
from crawl4ai.async_crawler_strategy import (
    AsyncPlaywrightCrawlerStrategy,
    RendererResourceLimitError,
)
from crawl4ai.browser_budget import page_deadline
from crawl4ai.browser_manager import RendererKill


def _png_bytes(width: int = 100, height: int = 80) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def _strategy() -> AsyncPlaywrightCrawlerStrategy:
    return AsyncPlaywrightCrawlerStrategy(
        browser_config=BrowserConfig(headless=True),
        logger=MagicMock(),
    )


@pytest.mark.asyncio
async def test_take_screenshot_naive_waits_for_load_and_paint_before_capture():
    strategy = _strategy()
    events: list[str] = []

    async def fake_wait_for_load_state(state, timeout=None):
        events.append(f"load:{state}")

    async def fake_evaluate(script):
        if "requestAnimationFrame" in script and "fonts" in script:
            events.append("paint_settle")
            return True
        events.append("other_eval")
        return None

    async def fake_screenshot(**_kwargs):
        events.append("screenshot")
        return b"png-bytes"

    page = SimpleNamespace(
        wait_for_load_state=fake_wait_for_load_state,
        evaluate=fake_evaluate,
        screenshot=fake_screenshot,
    )

    encoded = await strategy.take_screenshot_naive(page)
    assert encoded == base64.b64encode(b"png-bytes").decode("utf-8")
    assert events == ["load:load", "paint_settle", "screenshot"]


@pytest.mark.asyncio
async def test_take_screenshot_scroller_waits_for_paint_even_with_zero_scroll_delay():
    strategy = _strategy()
    strategy.get_page_dimensions = AsyncMock(
        return_value={"width": 1000, "height": 9000}
    )
    events: list[str] = []
    png = _png_bytes(100, 100)

    async def fake_wait_for_load_state(state, timeout=None):
        events.append(f"load:{state}")

    async def fake_evaluate(script):
        if "requestAnimationFrame" in script and "fonts" in script:
            events.append("paint_settle")
            return True
        if "window.scrollTo(" in script:
            events.append("scroll")
            return None
        if script == "window.devicePixelRatio":
            return 1
        return None

    async def fake_screenshot(**_kwargs):
        events.append("screenshot")
        return png

    page = SimpleNamespace(
        viewport_size={"width": 1000, "height": 5000},
        wait_for_load_state=fake_wait_for_load_state,
        evaluate=fake_evaluate,
        set_viewport_size=AsyncMock(),
        screenshot=fake_screenshot,
    )

    encoded = await strategy.take_screenshot_scroller(
        page, screenshot_height_threshold=5000, scroll_delay=0
    )
    assert encoded is not None
    assert events[0] == "load:load"
    assert events[1] == "paint_settle"
    scroll_indices = [idx for idx, name in enumerate(events) if name == "scroll"]
    assert len(scroll_indices) == 2
    for idx in scroll_indices:
        assert events[idx + 1] == "paint_settle"
        assert events[idx + 2] == "screenshot"


@pytest.mark.asyncio
async def test_paint_settle_tolerates_load_timeout_but_raises_page_crashes():
    strategy = _strategy()
    page = SimpleNamespace(
        wait_for_load_state=AsyncMock(
            side_effect=PlaywrightTimeoutError("load timeout")
        ),
        evaluate=AsyncMock(return_value=True),
        screenshot=AsyncMock(return_value=b"ok"),
    )

    encoded = await strategy.take_screenshot_naive(page)
    assert encoded == base64.b64encode(b"ok").decode("utf-8")

    # Recorded renderer crash during paint settle must surface typed crash error.
    class _CrashPage:
        def __init__(self):
            self.wait_for_load_state = AsyncMock(
                side_effect=PlaywrightError("Target crashed")
            )
            self.evaluate = AsyncMock()
            self.screenshot = AsyncMock()

    crashed_page = _CrashPage()
    kill = RendererKill(
        killed_at=1.0,
        reason="rss",
        renderer_pid=101,
        browser_pid=100,
        rss_bytes=900,
        rss_limit_bytes=700,
    )
    strategy._page_crash_errors[crashed_page] = RendererResourceLimitError(kill)
    with pytest.raises(RendererResourceLimitError):
        await strategy.take_screenshot_naive(crashed_page)


@pytest.mark.asyncio
async def test_paint_settle_respects_expired_deadline_and_propagates_cancellation():
    strategy = _strategy()
    loop = asyncio.get_running_loop()

    async def slow_load(*_args, **_kwargs):
        raise asyncio.CancelledError

    cancelled_page = SimpleNamespace(
        wait_for_load_state=slow_load,
        evaluate=AsyncMock(),
    )
    with pytest.raises(asyncio.CancelledError):
        await strategy._wait_for_paint_settle(cancelled_page)

    token = page_deadline.set(loop.time() - 1.0)
    try:
        load_mock = AsyncMock()
        eval_mock = AsyncMock()
        expired_page = SimpleNamespace(
            wait_for_load_state=load_mock, evaluate=eval_mock
        )
        await strategy._wait_for_paint_settle(expired_page)
        load_mock.assert_not_awaited()
        eval_mock.assert_not_awaited()
    finally:
        page_deadline.reset(token)
