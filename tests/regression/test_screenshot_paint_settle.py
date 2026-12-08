"""Boundary tests for screenshot paint settle via public crawl() entrypoint."""

import asyncio
import base64
from io import BytesIO
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

from crawl4ai.async_configs import BrowserConfig, CrawlerRunConfig
from crawl4ai.async_crawler_strategy import (
    AsyncPlaywrightCrawlerStrategy,
    RendererCrashError,
    RendererResourceLimitError,
)
from crawl4ai.async_logger import AsyncLogger
from crawl4ai.browser_manager import BrowserManager, RendererKill


def _png_bytes(width: int = 100, height: int = 80) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=(255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


class _FakeCDPSession:
    def __init__(self):
        self.listeners: dict[str, list] = {}

    def on(self, event, handler):
        self.listeners.setdefault(event, []).append(handler)

    def remove_listener(self, event, handler):
        handlers = self.listeners.get(event, [])
        if handler in handlers:
            handlers.remove(handler)

    def emit(self, event, params):
        for handler in list(self.listeners.get(event, [])):
            handler(params)

    async def send(self, _method, _params=None):
        return {}

    async def detach(self):
        return None


class _FakeScreenshotPage:
    """In-memory Playwright Page tracking load/paint transitions cleanly."""

    def __init__(
        self,
        context,
        *,
        load_error: Exception | None = None,
        require_load: bool = True,
        goto_delay: float = 0.0,
        load_delay: float = 0.0,
        content_target_left: tuple[float, float] | None = None,
        crash_on_load: tuple[str, object] | None = None,
    ):
        self.context = context
        self.listeners: dict[str, list] = {}
        self.url = "https://target.example/page"
        self.main_frame = object()
        self.viewport_size = {"width": 1000, "height": 5000}
        self.frames = []
        self.load_settled = False
        self.evals_since_boundary = 0
        self.load_waits: list[tuple[str, int | None]] = []
        self.capture_states: list[tuple[bool, int]] = []
        self._load_error = load_error
        self._require_load = require_load
        self._goto_delay = goto_delay
        self._load_delay = load_delay
        self._content_target_left = content_target_left
        self._crawl_started: float | None = None
        self._crash_on_load = crash_on_load
        self._png = _png_bytes(100, 100)

    def on(self, event, handler):
        self.listeners.setdefault(event, []).append(handler)

    def remove_listener(self, event, handler):
        handlers = self.listeners.get(event, [])
        if handler in handlers:
            handlers.remove(handler)

    def emit(self, event, payload):
        for handler in list(self.listeners.get(event, [])):
            handler(payload)

    def is_closed(self):
        return False

    async def goto(self, _url, **_kwargs):
        self._crawl_started = asyncio.get_running_loop().time()
        if self._goto_delay:
            await asyncio.sleep(self._goto_delay)
        self.load_settled = False
        self.evals_since_boundary = 0
        return SimpleNamespace(
            status=200,
            headers={},
            url=self.url,
            request=SimpleNamespace(redirected_from=None),
        )

    async def content(self):
        if self._content_target_left is not None and self._crawl_started is not None:
            budget_s, left_s = self._content_target_left
            elapsed = asyncio.get_running_loop().time() - self._crawl_started
            pause = (budget_s - left_s) - elapsed
            if pause > 0:
                await asyncio.sleep(pause)
        self.evals_since_boundary = 0
        return "<html><body><main><h1>Rendered</h1></main></body></html>"

    async def wait_for_load_state(self, state="load", timeout=None):
        self.load_waits.append((state, timeout))
        if state == "load" and self._load_delay:
            await asyncio.sleep(self._load_delay)
        if state == "load" and self._crash_on_load is not None:
            event_name, payload = self._crash_on_load
            if event_name == "cdp":
                self.context.cdp_session.emit("Target.targetCrashed", payload)
            else:
                self.emit(event_name, payload)
        if state == "load" and self._load_error is not None:
            raise self._load_error
        if state == "load":
            self.load_settled = True

    async def wait_for_selector(self, *_args, **_kwargs):
        return None

    async def wait_for_timeout(self, *_args, **_kwargs):
        return None

    async def set_viewport_size(self, size):
        self.viewport_size = dict(size)
        self.evals_since_boundary = 0

    async def evaluate(self, _script, *_args):
        self.evals_since_boundary += 1
        return None

    async def screenshot(self, **_kwargs):
        self.capture_states.append((self.load_settled, self.evals_since_boundary))
        if (
            self._require_load and not self.load_settled
        ) or self.evals_since_boundary < 1:
            return b""
        return self._png

    async def set_extra_http_headers(self, _headers):
        return None


def _strategy_with_page(page_factory, *, text_mode: bool = False):
    cdp_session = _FakeCDPSession()
    context = SimpleNamespace(
        cdp_session=cdp_session,
        new_cdp_session=AsyncMock(return_value=cdp_session),
        pages=[],
    )
    page = page_factory(context)
    strategy = AsyncPlaywrightCrawlerStrategy(
        browser_config=BrowserConfig(headless=True, text_mode=text_mode),
        logger=AsyncLogger(verbose=False),
    )
    manager = BrowserManager(BrowserConfig(headless=True, text_mode=text_mode))
    manager.get_page = AsyncMock(return_value=(page, context))
    manager.release_page_with_context = AsyncMock()
    manager._close_page_quietly = AsyncMock()
    strategy.browser_manager = manager
    return strategy, manager, page


@pytest.mark.asyncio
async def test_public_viewport_crawl_settles_load_and_paint_before_screenshot():
    strategy, _manager, page = _strategy_with_page(_FakeScreenshotPage)
    response = await strategy.crawl(
        "https://target.example/page",
        config=CrawlerRunConfig(
            screenshot=True,
            scan_full_page=False,
            screenshot_wait_for=None,
            wait_for_images=False,
        ),
    )

    assert page.capture_states == [(True, 1)]
    assert response.screenshot == base64.b64encode(page._png).decode("utf-8")


@pytest.mark.asyncio
async def test_public_scroller_crawl_settles_each_segment_with_zero_scroll_delay(
    monkeypatch,
):
    strategy, _manager, page = _strategy_with_page(_FakeScreenshotPage)
    monkeypatch.setattr(strategy, "page_need_scroll", AsyncMock(return_value=True))
    monkeypatch.setattr(
        strategy,
        "get_page_dimensions",
        AsyncMock(return_value={"width": 1000, "height": 9000}),
    )

    response = await strategy.crawl(
        "https://target.example/page",
        config=CrawlerRunConfig(
            screenshot=True,
            scan_full_page=True,
            screenshot_height_threshold=5000,
            scroll_delay=0,
            screenshot_wait_for=None,
            wait_for_images=False,
        ),
    )

    assert len(page.capture_states) == 2
    # Each segment runs scroll + paint settle (>= 2 evals after scroll/resize).
    assert all(loaded and evals >= 2 for loaded, evals in page.capture_states)
    raw_png = base64.b64decode(response.screenshot)
    stitched = Image.open(BytesIO(raw_png))
    assert stitched.size[1] > 100


@pytest.mark.asyncio
async def test_public_screenshot_crawl_tolerates_load_timeout_and_surfaces_crashes():
    strategy, _manager, timeout_page = _strategy_with_page(
        lambda ctx: _FakeScreenshotPage(
            ctx,
            load_error=PlaywrightTimeoutError("load timeout"),
            require_load=False,
        )
    )
    # Slow analytics subresource timing out "load" still runs paint settle and captures.
    response = await strategy.crawl(
        "https://target.example/page",
        config=CrawlerRunConfig(
            screenshot=True,
            scan_full_page=False,
            screenshot_wait_for=None,
            wait_for_images=False,
        ),
    )
    assert response.screenshot == base64.b64encode(timeout_page._png).decode("utf-8")

    # Watchdog resource kill during screenshot wait raises RendererResourceLimitError.
    kill = RendererKill(
        killed_at=time.monotonic(),
        reason="rss",
        renderer_pid=101,
        browser_pid=100,
        rss_bytes=900,
        rss_limit_bytes=700,
    )
    kill_strategy, kill_manager, _kill_page = _strategy_with_page(
        lambda ctx: _FakeScreenshotPage(
            ctx,
            load_error=PlaywrightError("Target crashed"),
            crash_on_load=("crash", None),
        )
    )
    kill_manager.renderer_kills.append(kill)
    kill_manager.browser_pid = 100

    with pytest.raises(RendererResourceLimitError):
        await kill_strategy.crawl(
            "https://target.example/page",
            config=CrawlerRunConfig(
                screenshot=True,
                scan_full_page=False,
                screenshot_wait_for=None,
                wait_for_images=False,
            ),
        )

    # CDP Target.targetCrashed (errorCode=133) surfaces RendererCrashError telemetry.
    cdp_strategy, _cdp_mgr, _cdp_page = _strategy_with_page(
        lambda ctx: _FakeScreenshotPage(
            ctx,
            load_error=PlaywrightError("Target closed"),
            crash_on_load=(
                "cdp",
                {"targetId": "t-133", "status": "crashed", "errorCode": 133},
            ),
        )
    )
    with pytest.raises(RendererCrashError) as exc_info:
        await cdp_strategy.crawl(
            "https://target.example/page",
            config=CrawlerRunConfig(
                screenshot=True,
                scan_full_page=False,
                screenshot_wait_for=None,
                wait_for_images=False,
            ),
        )
    assert exc_info.value.telemetry.error_code == 133


@pytest.mark.asyncio
async def test_public_screenshot_crawl_bounds_and_skips_tight_load_wait():
    # (a) With >50 ms remaining, load wait runs with bounded timeout < 5000 ms
    # and slow wait_for_load_state cancels cleanly on page_timeout without hanging.
    strategy, _manager, tight_page = _strategy_with_page(
        lambda ctx: _FakeScreenshotPage(
            ctx,
            load_delay=0.35,
            content_target_left=(0.40, 0.20),
        )
    )
    with pytest.raises((asyncio.TimeoutError, PlaywrightTimeoutError)):
        await strategy.crawl(
            "https://target.example/page",
            config=CrawlerRunConfig(
                screenshot=True,
                scan_full_page=False,
                screenshot_wait_for=None,
                wait_for_images=False,
                page_timeout=400,
            ),
        )
    tight_load_waits = [t for state, t in tight_page.load_waits if state == "load"]
    assert len(tight_load_waits) == 1
    assert 0 < tight_load_waits[0] < 5000

    # (b) With <=50 ms remaining on entry, load wait is skipped rather than
    # passing a <=0 timeout, while paint settle and screenshot capture complete.
    near_strategy, _near_mgr, near_page = _strategy_with_page(
        lambda ctx: _FakeScreenshotPage(
            ctx,
            require_load=False,
            content_target_left=(0.50, 0.03),
        )
    )
    response = await near_strategy.crawl(
        "https://target.example/page",
        config=CrawlerRunConfig(
            screenshot=True,
            scan_full_page=False,
            screenshot_wait_for=None,
            wait_for_images=False,
            page_timeout=500,
        ),
    )
    assert [t for state, t in near_page.load_waits if state == "load"] == []
    assert near_page.capture_states == [(False, 1)]
    assert response.screenshot == base64.b64encode(near_page._png).decode("utf-8")
