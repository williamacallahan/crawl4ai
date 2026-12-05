"""Regression tests for Chromium renderer-crash telemetry capture and cleanup."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import psutil
import pytest
from playwright.async_api import Error

from crawl4ai.async_configs import BrowserConfig, CrawlerRunConfig
from crawl4ai.async_crawler_strategy import AsyncPlaywrightCrawlerStrategy
from crawl4ai.async_logger import AsyncLogger
from crawl4ai.async_webcrawler import AsyncWebCrawler
from crawl4ai.browser_manager import BrowserManager, RendererKill
from crawl4ai.cache_context import CacheMode


class _FakeCDPSession:
    def __init__(self, *, send_handler=None):
        self.listeners: dict[str, list] = {}
        self.send_calls: list[tuple[str, object]] = []
        self.detached = 0
        self._send_handler = send_handler

    def on(self, event, handler):
        self.listeners.setdefault(event, []).append(handler)

    def remove_listener(self, event, handler):
        handlers = self.listeners.get(event, [])
        if handler in handlers:
            handlers.remove(handler)

    def emit(self, event, params):
        for handler in list(self.listeners.get(event, [])):
            handler(params)

    async def send(self, method, params=None):
        self.send_calls.append((method, params))
        if self._send_handler is not None:
            return await self._send_handler(method, params)
        return {}

    async def detach(self):
        self.detached += 1


class _FakePage:
    def __init__(self, context, *, goto_side_effect=None):
        self.context = context
        self.listeners: dict[str, list] = {}
        self.url = "https://target.example/page"
        self.main_frame = object()
        self.closed = False
        default_response = SimpleNamespace(
            status=200,
            headers={},
            url="https://target.example/page",
            request=SimpleNamespace(redirected_from=None),
        )
        self.goto = AsyncMock(return_value=default_response, side_effect=goto_side_effect)
        self.wait_for_load_state = AsyncMock()
        self.wait_for_timeout = AsyncMock()
        self.wait_for_selector = AsyncMock()
        self.frames = []
        self.content = AsyncMock(
            return_value="<html><body><main><h1>Article</h1><p>" + ("Normal content. " * 40) + "</p></main></body></html>"
        )
        self.evaluate = AsyncMock(return_value=None)
        self.set_extra_http_headers = AsyncMock()
        self.viewport_size = {"width": 1280, "height": 720}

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
        return self.closed


class _FakeBrowser:
    def __init__(self, *, cdp_sessions=None, connected=True, cdp_error=None):
        self._cdp_sessions = list(cdp_sessions or [])
        self._connected = connected
        self._cdp_error = cdp_error
        self.contexts = []
        self.closed = False

    def is_connected(self):
        if isinstance(self._connected, Exception):
            raise self._connected
        return self._connected

    async def new_browser_cdp_session(self):
        if self._cdp_error is not None:
            raise self._cdp_error
        if self._cdp_sessions:
            return self._cdp_sessions.pop(0)
        return _FakeCDPSession()

    async def close(self):
        self.closed = True


def _build_crawler(tmp_path, *, manager, page, context, browser_config=None):
    strategy = AsyncPlaywrightCrawlerStrategy(
        browser_config=browser_config or BrowserConfig(headless=True),
        logger=AsyncLogger(verbose=False),
    )
    strategy.browser_manager = manager
    manager.get_page = AsyncMock(return_value=(page, context))
    manager.release_page_with_context = AsyncMock()
    manager._close_page_quietly = AsyncMock()
    crawler = AsyncWebCrawler(
        crawler_strategy=strategy,
        base_directory=str(tmp_path),
        logger=AsyncLogger(verbose=False),
    )
    crawler.ready = True
    return crawler, strategy


@pytest.mark.asyncio
async def test_page_crash_and_browser_cdp_target_crashed_populates_telemetry(tmp_path, monkeypatch):
    pid_session = _FakeCDPSession(
        send_handler=AsyncMock(return_value={"processInfo": [{"type": "browser", "id": 1234}]})
    )
    browser_cdp = _FakeCDPSession()
    browser = _FakeBrowser(cdp_sessions=[pid_session, browser_cdp], connected=True)
    manager = BrowserManager(BrowserConfig(headless=True, sleep_on_close=False))
    manager.browser = browser
    await manager._started_browser()

    assert manager.browser_pid == 1234
    assert ("Target.setDiscoverTargets", {"discover": True}) in browser_cdp.send_calls
    assert len(browser_cdp.listeners.get("Target.targetCrashed", [])) == 1

    fake_children = [
        SimpleNamespace(pid=402, cmdline=lambda: ["chrome", "--type=renderer"]),
        SimpleNamespace(pid=403, cmdline=lambda: ["chrome", "--type=gpu-process"]),
        SimpleNamespace(pid=401, cmdline=lambda: ["chrome", "--type=renderer"]),
    ]
    monkeypatch.setattr(
        psutil, "Process", lambda pid: SimpleNamespace(children=lambda recursive=True: fake_children)
    )

    page_cdp = _FakeCDPSession()
    context = SimpleNamespace(new_cdp_session=AsyncMock(return_value=page_cdp), browser=browser)
    page = _FakePage(context)

    async def crash_on_goto(*args, **kwargs):
        browser_cdp.emit(
            "Target.targetCrashed",
            {"targetId": "TARGET-A", "status": "oom", "errorCode": 5},
        )
        page.emit("crash", page)
        raise Error("Page crashed")

    page.goto = AsyncMock(side_effect=crash_on_goto)
    crawler, strategy = _build_crawler(tmp_path, manager=manager, page=page, context=context)

    result = await crawler.arun(
        "https://target.example/page?secret=do-not-leak",
        CrawlerRunConfig(cache_mode=CacheMode.BYPASS),
    )

    assert result.success is False
    assert "Target page crashed" in result.error_message
    assert result.renderer_crash_telemetry == {
        "renderer_crashed": True,
        "crash_count": 1,
        "crash_reason": "oom",
        "crash_status": "oom",
        "error_code": 5,
        "target_id": "TARGET-A",
        "browser_pid": 1234,
        "renderer_pids": [401, 402],
        "browser_connected": True,
    }
    # Telemetry stays request-local: never serialized to HTTP clients or Redis.
    dumped = result.model_dump()
    assert "renderer_crash_telemetry" not in dumped
    assert "TARGET-A" not in result.model_dump_json()
    assert not page.listeners.get("crash")
    assert not page_cdp.listeners.get("Target.targetCrashed")
    assert not strategy._page_crash_errors

    await manager.close()
    assert not browser_cdp.listeners.get("Target.targetCrashed")
    assert browser_cdp.detached == 1


@pytest.mark.asyncio
async def test_page_cdp_session_target_crashed_event_is_captured_directly(tmp_path, monkeypatch):
    manager = BrowserManager(BrowserConfig(headless=True, sleep_on_close=False))
    manager.browser = _FakeBrowser(connected=False)
    manager.browser_pid = 5678
    monkeypatch.setattr(
        psutil, "Process", lambda pid: SimpleNamespace(children=lambda recursive=True: [])
    )

    page_cdp = _FakeCDPSession()
    context = SimpleNamespace(new_cdp_session=AsyncMock(return_value=page_cdp), browser=manager.browser)
    page = _FakePage(context)

    async def crash_on_goto(*args, **kwargs):
        page_cdp.emit(
            "Target.targetCrashed",
            {"targetId": "PAGE-T1", "status": "crashed", "errorCode": 11},
        )
        page.emit("crash", page)
        raise Error("Page crashed")

    page.goto = AsyncMock(side_effect=crash_on_goto)
    crawler, _strategy = _build_crawler(tmp_path, manager=manager, page=page, context=context)

    result = await crawler.arun("https://target.example/p", CrawlerRunConfig(cache_mode=CacheMode.BYPASS))

    assert result.success is False
    assert result.renderer_crash_telemetry == {
        "renderer_crashed": True,
        "crash_count": 1,
        "crash_reason": "crashed",
        "crash_status": "crashed",
        "error_code": 11,
        "target_id": "PAGE-T1",
        "browser_pid": 5678,
        "browser_connected": False,
    }
    assert not page_cdp.listeners.get("Target.targetCrashed")


@pytest.mark.asyncio
async def test_watchdog_kill_combines_with_cdp_crash_telemetry(tmp_path, monkeypatch):
    import time

    manager = BrowserManager(BrowserConfig(headless=True, sleep_on_close=False))
    manager.browser = _FakeBrowser(connected=True)
    manager.browser_pid = 2222
    manager.renderer_kills.append(
        RendererKill(time.monotonic(), "rss", 777, 2222, 900_000_000, 805_306_368)
    )
    monkeypatch.setattr(
        psutil, "Process", lambda pid: SimpleNamespace(children=lambda recursive=True: [])
    )

    page_cdp = _FakeCDPSession()
    context = SimpleNamespace(new_cdp_session=AsyncMock(return_value=page_cdp), browser=manager.browser)
    page = _FakePage(context)

    async def crash_on_goto(*args, **kwargs):
        manager.record_target_crash({"targetId": "KILL-1", "status": "killed", "errorCode": 9})
        page.emit("crash", page)
        raise Error("Page crashed")

    page.goto = AsyncMock(side_effect=crash_on_goto)
    crawler, _strategy = _build_crawler(tmp_path, manager=manager, page=page, context=context)

    result = await crawler.arun("https://target.example/heavy", CrawlerRunConfig(cache_mode=CacheMode.BYPASS))

    assert result.success is False
    assert result.error_message == "renderer_memory_limit: rss_bytes=900000000 rss_limit_bytes=805306368"
    assert result.renderer_crash_telemetry == {
        "renderer_crashed": True,
        "crash_count": 1,
        "crash_reason": "renderer_memory_limit",
        "crash_status": "killed",
        "error_code": 9,
        "target_id": "KILL-1",
        "browser_pid": 2222,
        "browser_connected": True,
        "watchdog_kill_reason": "rss",
        "watchdog_renderer_pid": 777,
    }


@pytest.mark.asyncio
async def test_normal_crawls_incur_zero_overhead_and_no_listener_leak_across_reuse(tmp_path, monkeypatch):
    process_probe = MagicMock(side_effect=AssertionError("psutil.Process must not run on non-crash crawls"))
    monkeypatch.setattr(psutil, "Process", process_probe)

    manager = BrowserManager(BrowserConfig(headless=True, sleep_on_close=False))
    manager.browser = _FakeBrowser(connected=True)
    manager.browser_pid = 3333

    sessions = [_FakeCDPSession(), _FakeCDPSession(), _FakeCDPSession()]
    created_sessions = list(sessions)
    context = SimpleNamespace(
        new_cdp_session=AsyncMock(side_effect=lambda _page: sessions.pop(0)),
        browser=manager.browser,
    )
    page = _FakePage(context)
    crawler, _strategy = _build_crawler(tmp_path, manager=manager, page=page, context=context)

    for index in range(3):
        result = await crawler.arun(
            f"https://target.example/ok/{index}",
            CrawlerRunConfig(cache_mode=CacheMode.BYPASS, session_id="reused-page"),
        )
        assert result.success is True
        assert result.renderer_crash_telemetry is None
        assert not page.listeners.get("crash")
        assert not page.listeners.get("response")
        assert not page.listeners.get("framenavigated")

    process_probe.assert_not_called()
    for cdp in created_sessions:
        assert cdp.send_calls == []
        assert not cdp.listeners.get("Target.targetCrashed")
        assert cdp.detached == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["non_chromium", "cdp_raises", "broken_psutil_and_liveness"])
async def test_missing_cdp_or_process_handle_degrades_safely(tmp_path, monkeypatch, mode):
    browser_type = "firefox" if mode == "non_chromium" else "chromium"
    browser_config = BrowserConfig(headless=True, browser_type=browser_type, sleep_on_close=False)
    manager = BrowserManager(browser_config)
    if mode == "cdp_raises":
        manager.browser = _FakeBrowser(cdp_error=RuntimeError("CDP unsupported"))
        await manager._started_browser()
        assert manager._target_crash_session is None
    elif mode == "broken_psutil_and_liveness":
        manager.browser = _FakeBrowser(connected=RuntimeError("liveness unavailable"))
        manager.browser_pid = 999999
        monkeypatch.setattr(psutil, "Process", MagicMock(side_effect=psutil.NoSuchProcess(999999)))
    else:
        manager.browser = _FakeBrowser(connected=True)
        await manager._started_browser()

    page_cdp = _FakeCDPSession()
    context = SimpleNamespace(new_cdp_session=AsyncMock(return_value=page_cdp), browser=manager.browser)
    page = _FakePage(context)

    async def crash_on_goto(*args, **kwargs):
        page.emit("crash", page)
        raise Error("Page crashed")

    page.goto = AsyncMock(side_effect=crash_on_goto)
    crawler, _strategy = _build_crawler(
        tmp_path, manager=manager, page=page, context=context, browser_config=browser_config,
    )

    result = await crawler.arun("https://target.example/crash", CrawlerRunConfig(cache_mode=CacheMode.BYPASS))

    assert result.success is False
    assert "Target page crashed" in result.error_message
    assert result.renderer_crash_telemetry is not None
    assert result.renderer_crash_telemetry["renderer_crashed"] is True
    assert result.renderer_crash_telemetry["crash_count"] == 1
    assert result.renderer_crash_telemetry["crash_reason"] == "target_page_crashed"
    assert "renderer_pids" not in result.renderer_crash_telemetry
    if mode == "broken_psutil_and_liveness":
        assert "browser_connected" not in result.renderer_crash_telemetry


@pytest.mark.asyncio
@pytest.mark.parametrize("target_info_result,expected_target_id", [
    ({"targetInfo": {"targetId": "T-2"}}, "T-2"),
    (RuntimeError("target already gone"), None),
])
async def test_simultaneous_crashes_disambiguate_without_misattribution(
    tmp_path, monkeypatch, target_info_result, expected_target_id
):
    manager = BrowserManager(BrowserConfig(headless=True, sleep_on_close=False))
    manager.browser = _FakeBrowser(connected=True)
    manager.browser_pid = 4444
    monkeypatch.setattr(
        psutil, "Process", lambda pid: SimpleNamespace(children=lambda recursive=True: [])
    )

    async def handle_send(method, _params):
        assert method == "Target.getTargetInfo"
        if isinstance(target_info_result, Exception):
            raise target_info_result
        return target_info_result

    page_cdp = _FakeCDPSession(send_handler=handle_send)
    context = SimpleNamespace(new_cdp_session=AsyncMock(return_value=page_cdp), browser=manager.browser)
    page = _FakePage(context)

    async def crash_on_goto(*args, **kwargs):
        manager.record_target_crash({"targetId": "T-1", "status": "oom", "errorCode": 137})
        manager.record_target_crash({"targetId": "T-2", "status": "crashed", "errorCode": 11})
        page.emit("crash", page)
        raise Error("Page crashed")

    page.goto = AsyncMock(side_effect=crash_on_goto)
    crawler, _strategy = _build_crawler(tmp_path, manager=manager, page=page, context=context)

    result = await crawler.arun("https://target.example/race", CrawlerRunConfig(cache_mode=CacheMode.BYPASS))

    telemetry = result.renderer_crash_telemetry
    assert telemetry["renderer_crashed"] is True
    if expected_target_id is not None:
        assert telemetry["target_id"] == "T-2"
        assert telemetry["crash_status"] == "crashed"
        assert telemetry["error_code"] == 11
        assert [event.target_id for event in manager.target_crashes] == ["T-1"]
    else:
        assert "target_id" not in telemetry
        assert "crash_status" not in telemetry
        assert len(manager.target_crashes) == 2
