from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import inspect
import os
import random
import time
import traceback
import uuid
from abc import ABC, abstractmethod
from functools import partial
from io import BytesIO
from types import MappingProxyType
from typing import (
    Any,
    AsyncGenerator,
    Awaitable,
    Callable,
    Dict,
    Final,
    List,
    Literal,
    Optional,
    Union,
    cast,
)
from urllib.parse import quote, urldefrag, urlparse

import aiofiles
import aiohttp
import chardet
from aiohttp.client import ClientTimeout
from PIL import Image
from patchright.async_api import BrowserContext as PatchrightContext
from patchright.async_api import Download as PatchrightDownload
from patchright.async_api import Frame as PatchrightFrame
from patchright.async_api import Page as PatchrightPage
from patchright.async_api import Request as PatchrightRequest
from patchright.async_api import Response as PatchrightResponse
from playwright.async_api import (
    BrowserContext,
    CDPSession,
    Download,
    Error,
    Frame,
    Page,
    Request,
    Response,
    ViewportSize,
)
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

from .async_configs import (
    _MAX_RENDER_PIXELS,
    BrowserConfig,
    CrawlerRunConfig,
    HTTPCrawlerConfig,
    ProxyConfig,
    VirtualScrollConfig,
)
from .async_logger import AsyncLogger
from .browser_adapter import BrowserAdapter, PlaywrightAdapter, UndetectedAdapter
from .browser_manager import (
    BrowserManager,
    PAGE_CLOSE_SECONDS,
    RendererCrashTelemetry,
    RendererKill,
    collect_renderer_crash_telemetry,
    configured_user_agent,
    merge_headers,
    parse_target_crash_event,
)
from .browser_budget import page_deadline, within_page_budget
from .config import SCREENSHOT_HEIGHT_TRESHOLD
from .js_snippet import load_js_script
from .models import AsyncCrawlResponse
from .picture_slots import page_without_ad_slots
from .picture_stream import active_preview
from .picture_quotes import QuoteCapture
from .robots_navigation import RobotsNavigation
from .ssl_certificate import SSLCertificate
from .user_agent_generator import UAGen, ValidUAGenerator
from .utils import RobotsParser, RobotsPolicyRefusal


BrowserPage = Page | PatchrightPage
BrowserRequest = Request | PatchrightRequest
BrowserResponse = Response | PatchrightResponse
BrowserDownload = Download | PatchrightDownload
BrowserFrame = Frame | PatchrightFrame
BrowserHook = Callable[..., object]


async def _new_page_cdp_session(
    context: BrowserContext | PatchrightContext, page: BrowserPage
) -> CDPSession:
    # The allocator returns a page and context from the same driver. The two
    # generated APIs expose the same CDP send, event, and detach interface, but
    # Python's type checker cannot correlate the separately typed arguments.
    attach = cast(Callable[[BrowserPage], Awaitable[CDPSession]], context.new_cdp_session)
    return await attach(page)


def _navigation_wait_until(
    wait_until: str | None,
) -> Literal['commit', 'domcontentloaded', 'load', 'networkidle'] | None:
    if wait_until is None or wait_until in ('commit', 'domcontentloaded', 'load', 'networkidle'):
        return wait_until
    raise Error("Unsupported navigation wait condition")


# What a page that is still loading leaves of its crawl's time for its picture.
_PICTURE_RESERVE_S = 2.0
# What a picture that can be done without leaves for closing the page, so the crawl still ends in time.
_CLOSE_RESERVE_S = 1.0


def _encode_screenshot_bytes(
    png_bytes: bytes,
    screenshot_format: str = "png",
    screenshot_quality: int = 85,
) -> str:
    """Encode raw Playwright PNG screenshot bytes to base64 PNG or WebP."""
    if screenshot_format == "webp":
        buffered = BytesIO()
        with Image.open(BytesIO(png_bytes)) as img:
            img.save(buffered, format="WEBP", quality=screenshot_quality)
        return base64.b64encode(buffered.getvalue()).decode("utf-8")
    return base64.b64encode(png_bytes).decode("utf-8")


_TARGET_NAVIGATION_REFUSALS: Final = (
    "net::ERR_NAME_NOT_RESOLVED",
    "net::ERR_CONNECTION_REFUSED",
    "net::ERR_CERT_AUTHORITY_INVALID",
    "net::ERR_CERT_COMMON_NAME_INVALID",
    "net::ERR_CERT_DATE_INVALID",
    "net::ERR_SSL_PROTOCOL_ERROR",
    "net::ERR_SSL_VERSION_OR_CIPHER_MISMATCH",
)


# `document.body` is a named-property lookup, so a target page that carries
# `<iframe name="body">` (or an img/form/embed/object of that name) replaces it
# with that element and `getComputedStyle` throws. Read the native getter off
# the document's prototype chain instead: it bypasses the named properties and
# does not depend on the page-writable `Document` global, so the wait depends
# on the page's rendering only. A page that also replaces these intrinsics is
# reported as not visible rather than failing the crawl.
BODY_VISIBLE_JS = """() => {
    try {
        let descriptor = null;
        for (let proto = Object.getPrototypeOf(document); proto && !descriptor; proto = Object.getPrototypeOf(proto)) {
            descriptor = Object.getOwnPropertyDescriptor(proto, 'body');
        }
        const element = descriptor && descriptor.get ? descriptor.get.call(document) : null;
        if (!element) return false;
        const style = window.getComputedStyle(element);
        return style.display !== 'none' &&
            style.visibility !== 'hidden' &&
            style.opacity !== '0';
    } catch (_) {
        return false;
    }
}"""


class TargetNavigationError(RuntimeError):
    """A direct target origin refused browser navigation."""


class RendererResourceLimitError(Error):
    """The resource watchdog deliberately killed a renderer of this browser."""

    def __init__(
        self,
        kill: RendererKill,
        telemetry: Optional[RendererCrashTelemetry] = None,
    ):
        self.kill = kill
        self.telemetry = telemetry
        self.outcome = "renderer_memory_limit" if kill.reason == "rss" else "renderer_cpu_limit"
        if kill.reason == "rss":
            self.rss_bytes = kill.rss_bytes
            self.rss_limit_bytes = kill.rss_limit_bytes
            detail = f"rss_bytes={kill.rss_bytes} rss_limit_bytes={kill.rss_limit_bytes}"
        else:
            self.cpu_cores = kill.cpu_cores
            self.cpu_limit_cores = kill.cpu_limit_cores
            detail = f"cpu_cores={kill.cpu_cores} cpu_limit_cores={kill.cpu_limit_cores}"
        super().__init__(f"{self.outcome}: {detail}")


class RendererCrashError(Error):
    """A Chromium renderer crashed without a recorded watchdog kill."""

    def __init__(
        self,
        message: str = "Target page crashed",
        telemetry: Optional[RendererCrashTelemetry] = None,
    ):
        self.telemetry = telemetry
        super().__init__(message)


# Chromium reports a killed renderer's crash within this window of the kill.
RENDERER_KILL_CRASH_WINDOW_SECONDS = 10.0
# Measured kill-to-crash delivery is 0.04–1.1s. Leave margin without letting
# an orphaned kill explain an unrelated crash for the full recency window.
RENDERER_KILL_ATTRIBUTION_WINDOW_SECONDS = 2.0


def _count_redirect_hops(request_obj: Any, *, max_hops: int = 32) -> int:
    """Count main-frame redirect hops without trusting cyclic or unbounded mock chains."""
    hops = 0
    current = getattr(request_obj, "redirected_from", None)
    seen: set[int] = set()
    while current is not None:
        ident = id(current)
        if ident in seen or hops >= max_hops:
            return 0
        seen.add(ident)
        hops += 1
        current = getattr(current, "redirected_from", None)
    return hops


def _attach_failure_telemetry(
    error: BaseException,
    telemetry: Optional[Dict[str, Any]],
    *,
    status_code: Optional[int] = None,
) -> None:
    """Attach a shallow copy of failure telemetry to ``error`` without masking its type."""
    if not telemetry:
        return
    if getattr(error, "failure_telemetry", None) is not None:
        return
    snapshot = dict(telemetry)
    if status_code is not None and snapshot.get("status_code") is None:
        snapshot["status_code"] = status_code
    try:
        setattr(error, "failure_telemetry", snapshot)
    except (AttributeError, TypeError):
        pass


def _interrupted_step(error: BaseException) -> str:
    """Name the crawl step an expired page budget interrupted.

    The cancelled task's traceback ends at the await it was suspended in; its
    innermost crawler frame is the browser phase that spent the budget.
    """
    package = os.path.dirname(os.path.abspath(__file__))
    budget = os.path.join(package, "browser_budget.py")
    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__ or current.__context__
    # The cancellation is what the expired budget delivered into the step.
    cancellations = [e for e in chain if isinstance(e, asyncio.CancelledError)]
    for exception in cancellations[:1] + list(reversed(chain)):
        frames = [
            frame for frame in traceback.extract_tb(exception.__traceback__)
            if frame.filename.startswith(package) and frame.filename != budget
            and frame.name != "_crawl_web"
        ]
        if frames:
            frame = frames[-1]
            return f"{os.path.basename(frame.filename)}:{frame.lineno} ({frame.line})"
    return "an unknown step"


class AsyncCrawlerStrategy(ABC):
    """
    Abstract base class for crawler strategies.
    Subclasses must implement the crawl method.
    """

    @abstractmethod
    async def crawl(self, url: str, **kwargs) -> AsyncCrawlResponse:
        pass  # 4 + 3

class AsyncPlaywrightCrawlerStrategy(AsyncCrawlerStrategy):
    """
    Crawler strategy using Playwright.

    Attributes:
        browser_config (BrowserConfig): Configuration object containing browser settings.
        logger (AsyncLogger): Logger instance for recording events and errors.
        _downloaded_files (List[str]): List of downloaded file paths.
        hooks (Dict[str, Callable]): Dictionary of hooks for custom behavior.
        browser_manager (BrowserManager): Manager for browser creation and management.

        Methods:
            __init__(self, browser_config=None, logger=None, **kwargs):
                Initialize the AsyncPlaywrightCrawlerStrategy with a browser configuration.
            __aenter__(self):
                Start the browser and initialize the browser manager.
            __aexit__(self, exc_type, exc_val, exc_tb):
                Close the browser and clean up resources.
            start(self):
                Start the browser and initialize the browser manager.
            close(self):
                Close the browser and clean up resources.
            kill_session(self, session_id):
                Kill a browser session and clean up resources.
            crawl(self, url, **kwargs):
                Run the crawler for a single URL.

    """

    def __init__(
        self,
        browser_config: BrowserConfig | None = None,
        logger: AsyncLogger | None = None,
        browser_adapter: BrowserAdapter | None = None,
        **kwargs,
    ):
        """
        Initialize the AsyncPlaywrightCrawlerStrategy with a browser configuration.

        Args:
            browser_config (BrowserConfig): Configuration object containing browser settings.
                                          If None, will be created from kwargs for backwards compatibility.
            logger: Logger instance for recording events and errors.
            browser_adapter (BrowserAdapter): Browser adapter for handling browser-specific operations.
                                           If None, defaults to PlaywrightAdapter.
            **kwargs: Additional arguments for backwards compatibility and extending functionality.
        """
        # Initialize browser config, either from provided object or kwargs
        self.browser_config = browser_config or BrowserConfig.from_kwargs(kwargs)
        self.user_agent = self.browser_config.user_agent
        # Initialize with default logger if none provided to prevent NoneType errors
        self.logger = logger if logger is not None else AsyncLogger(verbose=False)
        
        # Initialize browser adapter
        self.adapter = browser_adapter or PlaywrightAdapter()

        # Initialize session management
        self._downloaded_files = []
        # Helpers that normally recover from optional export/DOM failures must
        # propagate a terminal page crash to the crawl's classification owner.
        self._page_crash_errors = {}

        # Initialize hooks system
        self.hooks: dict[str, BrowserHook | None] = {
            "on_browser_created": None,
            "on_page_context_created": None,
            "on_user_agent_updated": None,
            "on_execution_started": None,
            "on_execution_ended": None,
            "before_goto": None,
            "after_goto": None,
            "before_return_html": None,
            "before_retrieve_html": None,
        }

        # Initialize browser manager with config
        self.browser_manager = BrowserManager(
            browser_config=self.browser_config, 
            logger=self.logger,
            use_undetected=isinstance(self.adapter, UndetectedAdapter)
        )

    def _raise_if_page_crashed(self, page: BrowserPage) -> None:
        crash_errors = getattr(self, "_page_crash_errors", None)
        if isinstance(crash_errors, dict):
            try:
                error = crash_errors.get(page)
            except TypeError:
                error = None
            if error is not None:
                raise error
        manager = getattr(self, "browser_manager", None)
        if isinstance(manager, BrowserManager):
            kill = manager.active_browser_kill(manager.browser_pid)
            if kill is not None:
                raise RendererResourceLimitError(kill)

    _PAINT_SETTLE_JS = """
        () => new Promise(resolve => {
            const done = () => resolve(true);
            const timer = setTimeout(done, 1500);
            const waitFrames = () => {
                if (typeof requestAnimationFrame !== 'function') {
                    clearTimeout(timer);
                    done();
                    return;
                }
                requestAnimationFrame(() => requestAnimationFrame(() => {
                    clearTimeout(timer);
                    done();
                }));
            };
            try {
                const fontsReady = document.fonts && document.fonts.ready;
                if (fontsReady && typeof fontsReady.then === 'function') {
                    Promise.race([
                        fontsReady.catch(() => undefined),
                        new Promise(r => setTimeout(r, 1000)),
                    ]).then(waitFrames);
                    return;
                }
            } catch (_) {}
            waitFrames();
        })
    """

    async def _wait_for_paint_settle(
        self,
        page: BrowserPage,
        *,
        wait_for_load: bool = True,
        load_timeout_ms: int = 5000,
        paint_timeout_s: float = 2.0,
    ) -> None:
        """Wait for load state, web fonts, and double-rAF paint commit before capture.

        A page that never finishes loading leaves time for its picture, instead
        of failing a crawl that already has its HTML.
        """
        deadline = page_deadline.get()

        def _remaining() -> Optional[float]:
            if deadline is None:
                return None
            return deadline - asyncio.get_running_loop().time()

        if wait_for_load:
            remaining = _remaining()
            if remaining is None or remaining > 0.05:
                bounded_ms = (
                    load_timeout_ms
                    if remaining is None
                    else max(50, min(load_timeout_ms, int((remaining - _PICTURE_RESERVE_S) * 1000)))
                )
                wait_fn = getattr(page, "wait_for_load_state", None)
                if callable(wait_fn):
                    try:
                        awaitable = wait_fn("load", timeout=bounded_ms)
                        if inspect.isawaitable(awaitable):
                            await asyncio.wait_for(
                                awaitable, timeout=(bounded_ms / 1000.0) + 0.5
                            )
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        self._raise_if_page_crashed(page)

        remaining = _remaining()
        if remaining is not None and remaining <= 0.0:
            return
        bounded_s = (
            paint_timeout_s if remaining is None else min(paint_timeout_s, remaining)
        )
        evaluate_fn = getattr(page, "evaluate", None)
        if callable(evaluate_fn):
            try:
                awaitable = evaluate_fn(self._PAINT_SETTLE_JS)
                if inspect.isawaitable(awaitable):
                    await asyncio.wait_for(awaitable, timeout=bounded_s)
            except asyncio.CancelledError:
                raise
            except Exception:
                self._raise_if_page_crashed(page)

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def start(self):
        """
        Start the browser and initialize the browser manager.
        """
        await self.browser_manager.start()
        await self.execute_hook(
            "on_browser_created",
            self.browser_manager.browser,
            context=self.browser_manager.default_context,
        )

    async def close(self):
        """
        Close the browser and clean up resources.
        """
        await self.browser_manager.close()

    async def kill_session(self, session_id: str):
        """
        Kill a browser session and clean up resources.

        Args:
            session_id (str): The ID of the session to kill.

        Returns:
            None
        """
        # Log a warning message and no need kill session, in new version auto kill session
        self.logger.warning(
            message="Session auto-kill is enabled in the new version. No need to manually kill sessions.",
            tag="WARNING",
        )
        await self.browser_manager.kill_session(session_id)

    def set_hook(self, hook_type: str, hook: BrowserHook) -> None:
        """
        Set a hook function for a specific hook type. Following are list of hook types:
        - on_browser_created: Called when a new browser instance is created.
        - on_page_context_created: Called when a new page context is created.
        - on_user_agent_updated: Called when the user agent is updated.
        - on_execution_started: Called when the execution starts.
        - before_goto: Called before a goto operation.
        - after_goto: Called after a goto operation.
        - before_return_html: Called before returning HTML content.
        - before_retrieve_html: Called before retrieving HTML content.

        All hooks except on_browser_created accepts a context and a page as arguments and **kwargs. However, on_browser_created accepts a browser and a context as arguments and **kwargs.

        Args:
            hook_type (str): The type of the hook.
            hook (Callable): The hook function to set.

        Returns:
            None
        """
        if hook_type in self.hooks:
            self.hooks[hook_type] = hook
        else:
            raise ValueError(f"Invalid hook type: {hook_type}")

    async def execute_hook(self, hook_type: str, *args, **kwargs):
        """
        Execute a hook function for a specific hook type.

        Args:
            hook_type (str): The type of the hook.
            *args: Variable length positional arguments.
            **kwargs: Keyword arguments.

        Returns:
            The return value of the hook function, if any.
        """
        hook = self.hooks.get(hook_type)
        if hook:
            if asyncio.iscoroutinefunction(hook):
                return await hook(*args, **kwargs)
            else:
                return hook(*args, **kwargs)
        return args[0] if args else None

    def update_user_agent(self, user_agent: str):
        """
        Update the user agent for the browser.

        Args:
            user_agent (str): The new user agent string.

        Returns:
            None
        """
        self.user_agent = user_agent

    def set_custom_headers(self, headers: Dict[str, str]):
        """
        Set custom headers for the browser.

        Headers are merged into ``self.browser_config.headers`` — the store
        read by the crawl path (``_crawl_web`` and ``_handle_http``) and by
        ``BrowserManager.setup_context`` (which pushes them onto the
        Playwright context via ``context.set_extra_http_headers``). They are
        merged rather than replaced so the ``sec-ch-ua`` default seeded in
        ``BrowserConfig.__init__`` is preserved unless explicitly overridden.

        Note: headers are applied to the Playwright context at context-creation
        time. Call this before ``start()`` / the first crawl for the headers
        to take effect on the wire; calling it after a context is already live
        mutates the config object but does not retroactively push headers onto
        the existing context.

        Args:
            headers (Dict[str, str]): A dictionary of headers to set.

        Returns:
            None
        """
        self.browser_config.headers.update(headers)
        self._custom_headers_set = True

    async def smart_wait(self, page: BrowserPage, wait_for: str, timeout: float = 30000):
        """
        Wait for a condition in a smart way. This functions works as below:

        1. If wait_for starts with 'js:', it assumes it's a JavaScript function and waits for it to return true.
        2. If wait_for starts with 'css:', it assumes it's a CSS selector and waits for it to be present.
        3. Otherwise, it tries to evaluate wait_for as a JavaScript function and waits for it to return true.
        4. If it's not a JavaScript function, it assumes it's a CSS selector and waits for it to be present.

        This is a more advanced version of the wait_for parameter in CrawlerStrategy.crawl().
        Args:
            page: Playwright page object
            wait_for (str): The condition to wait for. Can be a CSS selector, a JavaScript function, or explicitly prefixed with 'js:' or 'css:'.
            timeout (float): Maximum time to wait in milliseconds

        Returns:
            None
        """
        wait_for = wait_for.strip()

        if wait_for.startswith("js:"):
            # Explicitly specified JavaScript
            js_code = wait_for[3:].strip()
            return await self.csp_compliant_wait(page, js_code, timeout)
        elif wait_for.startswith("css:"):
            # Explicitly specified CSS selector
            css_selector = wait_for[4:].strip()
            try:
                await page.wait_for_selector(css_selector, timeout=timeout)
            except Error as e:
                if "Timeout" in str(e):
                    raise TimeoutError(
                        f"Timeout after {timeout}ms waiting for selector '{css_selector}'"
                    )
                else:
                    raise ValueError(f"Invalid CSS selector: '{css_selector}'")
        else:
            # Auto-detect based on content
            if wait_for.startswith("()") or wait_for.startswith("function"):
                # It's likely a JavaScript function
                return await self.csp_compliant_wait(page, wait_for, timeout)
            else:
                # Assume it's a CSS selector first
                try:
                    await page.wait_for_selector(wait_for, timeout=timeout)
                except Error as e:
                    if "Timeout" in str(e):
                        raise TimeoutError(
                            f"Timeout after {timeout}ms waiting for selector '{wait_for}'"
                        )
                    else:
                        # If it's not a timeout error, it might be an invalid selector
                        # Let's try to evaluate it as a JavaScript function as a fallback
                        try:
                            return await self.csp_compliant_wait(
                                page, f"() => {{{wait_for}}}", timeout
                            )
                        except Error:
                            raise ValueError(
                                f"Invalid wait_for parameter: '{wait_for}'. "
                                "It should be either a valid CSS selector, a JavaScript function, "
                                "or explicitly prefixed with 'js:' or 'css:'."
                            )

    async def csp_compliant_wait(
        self, page: BrowserPage, user_wait_function: str, timeout: float = 30000
    ):
        """
        Wait for a condition in a CSP-compliant way.

        Args:
            page: Playwright page object
            user_wait_function: JavaScript function as string that returns boolean
            timeout: Maximum time to wait in milliseconds

        Returns:
            bool: True if condition was met, False if timed out

        Raises:
            RuntimeError: If there's an error evaluating the condition
        """
        wrapper_js = f"""
        async () => {{
            const userFunction = {user_wait_function};
            const startTime = Date.now();
            try {{
                while (true) {{
                    if (await userFunction()) {{
                        return true;
                    }}
                    if (Date.now() - startTime > {timeout}) {{
                        return false;  // Return false instead of throwing
                    }}
                    await new Promise(resolve => setTimeout(resolve, 100));
                }}
            }} catch (error) {{
                throw new Error(`Error evaluating condition: ${{error.message}}`);
            }}
        }}
        """

        try:
            result = await self.adapter.evaluate(page, wrapper_js)
            return result
        except Exception as e:
            if "Error evaluating condition" in str(e):
                raise RuntimeError(f"Failed to evaluate wait condition: {str(e)}")
            # For timeout or other cases, just return False
            return False

    async def process_iframes(self, page: BrowserPage, max_iframes: int = 20) -> BrowserPage:
        """
        Process iframes on a page. This function will extract the content of each iframe and replace it with a div containing the extracted content.

        Args:
            page: Playwright page object

        Returns:
            Playwright page object
        """
        # Find all iframes
        iframes = await page.query_selector_all("iframe")

        for i, iframe in enumerate(iframes[:max_iframes]):
            try:
                # Add a unique identifier to the iframe
                await iframe.evaluate(f'(element) => element.id = "iframe-{i}"')

                # Get the frame associated with this iframe
                frame = await iframe.content_frame()

                if frame:
                    # Wait for the frame to load
                    await frame.wait_for_load_state(
                        "load", timeout=30000
                    )  # 30 seconds timeout

                    # Extract the content of the iframe's body
                    iframe_content = await frame.evaluate(
                        "() => document.body.innerHTML"
                    )

                    # Generate a unique class name for this iframe
                    class_name = f"extracted-iframe-content-{i}"

                    # Replace the iframe with a div containing the extracted content
                    _iframe = iframe_content.replace("`", "\\`")
                    await self.adapter.evaluate(page,
                        f"""
                        () => {{
                            const iframe = document.getElementById('iframe-{i}');
                            const div = document.createElement('div');
                            const parser = new DOMParser();
                            const doc = parser.parseFromString(`{_iframe}`, 'text/html');
                            while (doc.body.firstChild) {{
                                div.appendChild(doc.body.firstChild);
                            }}
                            div.className = '{class_name}';
                            iframe.replaceWith(div);
                        }}
                    """
                    )
                else:
                    self.logger.warning(
                        message="Could not access content frame for iframe {index}",
                        tag="SCRAPE",
                        params={"index": i},
                    )
            except Exception as e:
                self._raise_if_page_crashed(page)
                self.logger.error(
                    message="Error processing iframe {index}: {error}",
                    tag="ERROR",
                    params={"index": i, "error": str(e)},
                )

        # Return the page object
        return page

    async def create_session(self, **kwargs) -> str:
        """
        Creates a new browser session and returns its ID. A browse session is a unique openned page can be reused for multiple crawls.
        This function is asynchronous and returns a string representing the session ID.

        Args:
            **kwargs: Optional keyword arguments to configure the session.

        Returns:
            str: The session ID.
        """
        await self.start()

        session_id = kwargs.get("session_id") or str(uuid.uuid4())

        user_agent = kwargs.get("user_agent", self.user_agent)
        forwarded = {k: v for k, v in kwargs.items() if k not in ("session_id", "user_agent")}
        # Use browser_manager to get a fresh page & context assigned to this session_id
        page, context = await self.browser_manager.get_page(CrawlerRunConfig(
            session_id=session_id,
            user_agent=user_agent,
            **forwarded,
        ))
        return session_id

    async def crawl(
        self, url: str, config: CrawlerRunConfig | None = None, *, robots_parser: RobotsParser | None = None, **kwargs
    ) -> AsyncCrawlResponse:
        """
        Crawls a given URL or processes raw HTML/local file content based on the URL prefix.

        Args:
            url (str): The URL to crawl. Supported prefixes:
                - 'http://' or 'https://': Web URL to crawl.
                - 'file://': Local file path to process.
                - 'raw://': Raw HTML content to process.
            **kwargs: Additional parameters:
                - 'screenshot' (bool): Whether to take a screenshot.
                - ... [other existing parameters]

        Returns:
            AsyncCrawlResponse: The response containing HTML, headers, status code, and optional screenshot.
        """
        config = config or CrawlerRunConfig.from_kwargs(kwargs)
        response_headers = {}
        status_code = 200  # Default for local/raw HTML

        if url.startswith(("http://", "https://", "view-source:")):
            if robots_parser is not None:
                return await self._crawl_web(url, config, robots_parser=robots_parser)
            return await self._crawl_web(url, config)

        elif url.startswith("file://") or url.startswith("raw://") or url.startswith("raw:"):
            # Check if browser processing is required for file:// or raw: URLs
            needs_browser = (
                config.process_in_browser or
                config.screenshot or
                config.pdf or
                config.capture_mhtml or
                config.js_code or
                config.wait_for or
                config.scan_full_page or
                config.remove_overlay_elements or
                config.remove_consent_popups or
                config.simulate_user or
                config.magic or
                config.process_iframes or
                config.capture_console_messages or
                config.capture_network_requests
            )

            if needs_browser:
                # Route through _crawl_web() for full browser pipeline
                # _crawl_web() will detect file:// and raw: URLs and use set_content()
                return await self._crawl_web(url, config)

            # Fast path: return HTML directly without browser interaction
            if url.startswith("file://"):
                # Process local file
                local_file_path = url[7:]  # Remove 'file://' prefix
                if not os.path.exists(local_file_path):
                    raise FileNotFoundError(f"Local file not found: {local_file_path}")
                with open(local_file_path, "r", encoding="utf-8") as f:
                    html = f.read()
            else:
                # Process raw HTML content (raw:// or raw:)
                html = url[6:] if url.startswith("raw://") else url[4:]

            return AsyncCrawlResponse(
                html=html,
                response_headers=response_headers,
                status_code=status_code,
                screenshot=None,
                pdf_data=None,
                mhtml_data=None,
                get_delayed_content=None,
                # For raw:/file:// URLs, use base_url if provided; don't fall back to the raw content
                redirected_url=config.base_url,
            )
        else:
            raise ValueError(
                "URL must start with 'http://', 'https://', 'file://', or 'raw:'"
            )

    async def _crawl_web(
        self, url: str, config: CrawlerRunConfig, *, robots_parser: RobotsParser | None = None
    ) -> AsyncCrawlResponse:
        # A navigation timeout alone does not bound evaluate(), content(), hooks,
        # or iframe work. They all spend the same budget, starting at admission.
        seconds = config.page_timeout / 1000
        token = page_deadline.set(asyncio.get_running_loop().time() + seconds)
        telemetry_state: Dict[str, Any] = {"hop": "target", "phase": "admit_page"}
        try:
            crawl = (
                self._crawl_web_impl(
                    url, config, robots_parser=robots_parser, telemetry_state=telemetry_state
                )
                if robots_parser is not None
                else self._crawl_web_impl(url, config, telemetry_state=telemetry_state)
            )
            return await asyncio.wait_for(crawl, seconds)
        except asyncio.TimeoutError as error:
            # The step names source text, so it stays in the server log; the
            # message reaches clients through crawl_stats and error_message.
            # force_verbose: the server runs with verbose off, and this line is
            # the only place the operator sees which step spent the budget.
            self.logger.warning(
                message="Page timeout after {timeout}ms at {step}: {url}",
                tag="TIMEOUT",
                params={"timeout": config.page_timeout, "step": _interrupted_step(error), "url": url},
                force_verbose=True,
            )
            timeout_error = asyncio.TimeoutError(f"Page timeout after {config.page_timeout}ms")
            _attach_failure_telemetry(timeout_error, telemetry_state)
            raise timeout_error from error
        finally:
            page_deadline.reset(token)

    @staticmethod
    async def _settled_content(page: BrowserPage) -> str:
        """Read the document a navigation in progress settles on.

        Site script can navigate after the readiness checks pass; Chromium then
        refuses the snapshot rather than return a half-replaced document. Wait
        for the new document and read that, so the HTML and page.url describe
        the same page. A client redirect chain refuses once per hop, and
        Playwright resolves the load-state wait at once while the old
        document's events are still recorded, so read until one document holds
        still; the page budget ends a page that never stops navigating.
        """
        while True:
            try:
                return await within_page_budget(page.content())
            except Error as error:
                if "page is navigating" not in str(error):
                    raise
            await within_page_budget(page.wait_for_load_state("domcontentloaded"))

    async def _terminate_page(
        self, page: BrowserPage, timeout: float, session: CDPSession | None = None
    ) -> None:
        """Interrupt through a session attached before site JavaScript can wedge it."""
        if getattr(self.browser_config, "browser_type", None) != "chromium":
            return
        try:
            async def terminate():
                target = session or await _new_page_cdp_session(page.context, page)
                await target.send("Runtime.terminateExecution")
            await asyncio.wait_for(terminate(), timeout)
        except asyncio.TimeoutError:
            self.browser_manager.request_pool_recycle("script termination timed out")
        except Exception:
            # A crashed/already-closed renderer has no script left to interrupt.
            pass

    async def _crawl_web_impl(
        self,
        url: str,
        config: CrawlerRunConfig,
        *,
        robots_parser: RobotsParser | None = None,
        telemetry_state: Optional[Dict[str, Any]] = None,
    ) -> AsyncCrawlResponse:
        """
        Internal method to crawl web URLs with the specified configuration.
        Includes optional network and console capturing.

        Args:
            url (str): The web URL to crawl
            config (CrawlerRunConfig): Configuration object controlling the crawl behavior

        Returns:
            AsyncCrawlResponse: The response containing HTML, headers, status code, and optional data
        """
        config.url = url
        preview = active_preview.get()
        # Its reader sees the page as it loads. A stopped one was left by an earlier request.
        is_watched = preview is not None and preview.write is not None
        undisturbed = preview.undisturbed if preview is not None else contextlib.nullcontext
        response_headers = {}
        execution_result = None
        status_code = None
        redirected_url = url
        redirected_status_code = None
        document_response = None
        navigation_response = None
        telemetry = telemetry_state if telemetry_state is not None else {}
        telemetry.setdefault("hop", "target")
        telemetry["phase"] = "admit_page"

        # Reset downloaded files list for new crawl
        self._downloaded_files = []
        
        # Initialize capture lists
        captured_requests = []
        captured_console = []

        # Handle user agent with magic mode.
        # For persistent contexts the UA is locked at browser launch time
        # (launch_persistent_context bakes it into the protocol layer), so
        # changing it here would only desync browser_config from reality.
        # Users should set user_agent or user_agent_mode on BrowserConfig.
        #
        # ``self.browser_config`` is shared by every crawl on this browser
        # (concurrent ``arun``/``arun_many`` calls and, in the Docker server,
        # later requests on the same pooled browser). A per-crawl UA and its
        # client hint therefore live only in these locals, threaded into
        # ``get_page`` and the page headers below; writing them back to the
        # shared config would leak them into every later crawl that sets none.
        override_ua = None
        if not self.browser_config.use_persistent_context:
            user_agent_to_override = config.user_agent
            if user_agent_to_override:
                override_ua = user_agent_to_override
            elif config.magic or config.user_agent_mode == "random":
                override_ua = ValidUAGenerator().generate(
                    **(config.user_agent_generator_config or {})
                )
        override_hint = (
            UAGen.generate_client_hints(override_ua) if override_ua is not None else None
        )

        if robots_parser is not None and (
            self.browser_config.browser_type != "chromium"
            or config.session_id
            or config.process_iframes
            or config.fetch_ssl_certificate
        ):
            refusal = RobotsPolicyRefusal(
                "Publisher policy requires an isolated Chromium page without separate document reads",
                status_code=400,
            )
            telemetry["hop"] = "robots"
            telemetry["phase"] = "robots_check"
            _attach_failure_telemetry(refusal, telemetry)
            raise refusal
        page: BrowserPage | None = None
        execution_session: CDPSession | None = None
        network_listeners: list[tuple[
            str,
            Callable[[BrowserRequest], Awaitable[None]] | Callable[[BrowserResponse], Awaitable[None]],
        ]] = []
        handle_console: Callable[..., object] | None = None
        handle_error: Callable[..., object] | None = None
        console_capture_started = False
        download_listener: Callable[[BrowserDownload], None] | None = None
        inflight_downloads: set[asyncio.Task[None]] = set()
        robots_navigation = None
        renderer_crashed = False
        browser_pid = None
        renderer_kill = None
        crashed_at = None
        crash_cleanup = None
        cdp_target_crash = None
        cdp_crash_listener_attached = False
        crash_telemetry: Optional[RendererCrashTelemetry] = None

        def on_cdp_target_crashed(params):
            nonlocal cdp_target_crash
            try:
                event = parse_target_crash_event(params, browser_pid=browser_pid)
                if event is not None:
                    cdp_target_crash = event
            except Exception:
                pass

        async def _resolve_crash_telemetry(*, allow_yield: bool) -> RendererCrashTelemetry:
            nonlocal crash_telemetry, renderer_kill
            if crash_telemetry is not None:
                return crash_telemetry
            effective_crashed_at = crashed_at if crashed_at is not None else time.monotonic()
            if renderer_kill is None and isinstance(self.browser_manager, BrowserManager):
                renderer_kill = self.browser_manager.attribute_renderer_kill(
                    effective_crashed_at, RENDERER_KILL_ATTRIBUTION_WINDOW_SECONDS,
                    browser_pid=browser_pid,
                )
            resolved_target_id = cdp_target_crash.target_id if cdp_target_crash is not None else None
            if (
                cdp_target_crash is None
                and allow_yield
                and isinstance(self.browser_manager, BrowserManager)
            ):
                # Yield once so any Target.targetCrashed queued behind page.crash on
                # the browser CDP transport is delivered before attribution runs.
                if not self.browser_manager.matching_target_crashes(
                    effective_crashed_at,
                    RENDERER_KILL_ATTRIBUTION_WINDOW_SECONDS,
                    browser_pid=browser_pid,
                ):
                    await asyncio.sleep(0)
                candidates = self.browser_manager.matching_target_crashes(
                    effective_crashed_at,
                    RENDERER_KILL_ATTRIBUTION_WINDOW_SECONDS,
                    browser_pid=browser_pid,
                )
                if len(candidates) > 1 and execution_session is not None:
                    try:
                        info = await asyncio.wait_for(
                            execution_session.send("Target.getTargetInfo"), 0.25
                        )
                        if isinstance(info, dict):
                            resolved_target_id = (info.get("targetInfo") or {}).get("targetId")
                    except Exception:
                        pass
            crash_telemetry = collect_renderer_crash_telemetry(
                self.browser_manager,
                crashed_at=effective_crashed_at,
                window=RENDERER_KILL_ATTRIBUTION_WINDOW_SECONDS,
                browser_pid=browser_pid,
                target_id=resolved_target_id,
                target_crash=cdp_target_crash,
                renderer_kill=renderer_kill,
            )
            return crash_telemetry

        def on_document_response(response: BrowserResponse) -> None:
            nonlocal navigation_response
            if (
                page is not None
                and response.request.is_navigation_request()
                and response.frame == page.main_frame
            ):
                navigation_response = response

        def on_document_commit(frame: BrowserFrame) -> None:
            nonlocal document_response, navigation_response
            if page is None or frame != page.main_frame:
                return
            # A readiness failure can precede capture of the final response URL.
            telemetry["document_host"] = urlparse(frame.url).hostname
            if navigation_response is not None:
                # Receiving headers alone does not replace the document (204,
                # 205 and downloads can leave the previous page in place).
                if navigation_response.status not in (204, 205) and (
                    urldefrag(navigation_response.url)[0] == urldefrag(frame.url)[0]
                ):
                    document_response = navigation_response
                    if preview is not None and execution_session is not None:
                        # Both drivers supply the same ok, headers, and url properties used by Preview.
                        preview.navigate(
                            execution_session, cast(Response, document_response),
                            hide_ads=self.browser_config.avoid_ads,
                            hide_consent=config.remove_consent_popups,
                        )
                navigation_response = None

        def on_document_request_failed(request: BrowserRequest) -> None:
            if page is None:
                return
            try:
                is_nav = request.is_navigation_request()
                frame = request.frame
            except Exception:
                return
            if isinstance(is_nav, bool) and is_nav and frame == page.main_frame:
                req_url = getattr(request, "url", None)
                failure = getattr(request, "failure", None)
                if isinstance(failure, str) and failure:
                    failed_error = failure
                elif isinstance(failure, dict):
                    failed_error = failure.get("errorText") or None
                else:
                    failed_error = None
                if isinstance(req_url, str) and req_url:
                    telemetry["failed_request_url"] = req_url
                if failed_error:
                    telemetry["requestfailed_error"] = failed_error
                hops = _count_redirect_hops(request)
                if hops > 0:
                    telemetry["redirect_hops"] = hops
                telemetry.setdefault("hop", "target")

        def on_crash(crashed_page: BrowserPage) -> None:
            nonlocal renderer_crashed, crashed_at, crash_cleanup, renderer_kill
            renderer_crashed = True
            crashed_at = time.monotonic()
            # Claim synchronously, before cleanup or an interrupted operation
            # can yield to another page's crash handler.
            renderer_kill = self.browser_manager.attribute_renderer_kill(
                crashed_at, RENDERER_KILL_ATTRIBUTION_WINDOW_SECONDS,
                browser_pid=browser_pid,
            )
            self._page_crash_errors[crashed_page] = (
                RendererResourceLimitError(renderer_kill)
                if renderer_kill is not None else Error("Target page crashed")
            )
            # Closing the crashed target rejects its pending Playwright calls;
            # cancelling only the Python waiter leaves protocol promises alive.
            crash_cleanup = asyncio.create_task(
                self.browser_manager._close_page_quietly(crashed_page)
            )

        try:
            # Thread the per-crawl UA / hint into ``get_page`` so the context
            # created (or reused) for this crawl is baked with THIS crawl's UA
            # (via ``new_context(user_agent=...)`` - the value that actually
            # goes on the wire, since Playwright's context-level user_agent
            # overrides ``page.set_extra_http_headers`` for User-Agent) and so
            # the config signature includes the per-crawl UA (distinct UAs get
            # distinct cached contexts). This closes the concurrent
            # cross-crawl UA-leak at the context-creation surface; the locals
            # captured above close the page-level set_extra_http_headers race.
            # With no override, get_page falls back to the browser config.
            page, allocated_context = await self.browser_manager.get_page(
                crawlerRunConfig=config,
                user_agent=override_ua,
                browser_hint=override_hint,
            )
            # A successful allocation returns the context that owns this page,
            # not the Browser value held by default_context in unmanaged mode.
            context = cast(BrowserContext | PatchrightContext, allocated_context)
            browser_pid = self.browser_manager.browser_pid

            # Playwright evaluate promises can remain pending after SIGKILL.
            # The page crash event is the renderer's terminal signal.
            page.on("crash", on_crash)
            page.on("response", on_document_response)
            page.on("framenavigated", on_document_commit)
            page.on("requestfailed", on_document_request_failed)
            # Attaching CDP to an already-busy renderer can itself hang. Attach
            # while this page is still blank, before hooks/navigation run JS.
            if getattr(self.browser_config, "browser_type", None) == "chromium":
                execution_session = await within_page_budget(_new_page_cdp_session(context, page))
                if execution_session is not None:
                    on_fn = getattr(execution_session, "on", None)
                    if callable(on_fn) and not inspect.iscoroutinefunction(on_fn):
                        try:
                            on_fn("Target.targetCrashed", on_cdp_target_crashed)
                            cdp_crash_listener_attached = True
                        except Exception:
                            pass

            # Push configured headers to the live page so headers added after
            # context creation reach the wire. Per-crawl UA locals are applied
            # last so a concurrent crawl cannot overwrite this crawl's values.
            configured_headers = getattr(self.browser_config, "headers", {})
            if override_ua is not None or getattr(self, "_custom_headers_set", False):
                combined_headers = dict(configured_headers)
                if override_ua is not None and override_hint is not None:
                    combined_headers = merge_headers(
                        combined_headers,
                        {"User-Agent": override_ua, "sec-ch-ua": override_hint},
                    )
                await page.set_extra_http_headers(combined_headers)

            if robots_parser is not None:
                if execution_session is None:
                    raise RobotsPolicyRefusal.unavailable()
                proxy = self.browser_config.proxy_config
                if not self.browser_config.use_persistent_context:
                    proxy = config.proxy_config or proxy
                if proxy is not None and (
                    not isinstance(proxy, ProxyConfig) or proxy.username or proxy.password
                ):
                    telemetry["hop"] = "robots"
                    telemetry["phase"] = "robots_check"
                    raise RobotsPolicyRefusal.unavailable()
                robots_navigation = RobotsNavigation(
                    execution_session,
                    partial(robots_parser.can_fetch, proxy=proxy.server if proxy else None),
                    override_ua or configured_user_agent(self.browser_config),
                )
                try:
                    telemetry["hop"] = "robots"
                    telemetry["phase"] = "robots_check"
                    await within_page_budget(robots_navigation.start())
                except (Error, KeyError, TimeoutError) as error:
                    raise RobotsPolicyRefusal.unavailable() from error
                telemetry["hop"] = "target"

            # await page.goto(URL)

            # Add default cookie
            # await context.add_cookies(
            #     [{"name": "cookiesEnabled", "value": "true", "url": url}]
            # )

            # Handle navigator overrides — only inject if not already done
            # at context level by setup_context(). This fallback covers
            # managed-browser / persistent / CDP paths where setup_context()
            # is called without a crawlerRunConfig.
            if config.override_navigator or config.simulate_user or config.magic:
                if not getattr(context, '_crawl4ai_nav_overrider_injected', False):
                    await context.add_init_script(load_js_script("navigator_overrider"))
                    setattr(context, "_crawl4ai_nav_overrider_injected", True)

            # Force-open closed shadow roots — same guard against duplication
            if config.flatten_shadow_dom:
                if not getattr(context, '_crawl4ai_shadow_dom_injected', False):
                    await context.add_init_script("""
                        const _origAttachShadow = Element.prototype.attachShadow;
                        Element.prototype.attachShadow = function(init) {
                            return _origAttachShadow.call(this, {...init, mode: 'open'});
                        };
                    """)
                    setattr(context, "_crawl4ai_shadow_dom_injected", True)

            # Call hook after page creation
            await self.execute_hook("on_page_context_created", page, context=context, config=config)

            # Network Request Capturing
            if config.capture_network_requests:
                async def handle_request_capture(request: BrowserRequest) -> None:
                    try:
                        post_data_str = None
                        try:
                            # Be cautious with large post data
                            post_data = request.post_data_buffer
                            if post_data:
                                 # Attempt to decode, fallback to base64 or size indication
                                 try:
                                     post_data_str = post_data.decode('utf-8', errors='replace')
                                 except UnicodeDecodeError:
                                     post_data_str = f"[Binary data: {len(post_data)} bytes]"
                        except Exception:
                            post_data_str = "[Error retrieving post data]"

                        captured_requests.append({
                            "event_type": "request",
                            "url": request.url,
                            "method": request.method,
                            "headers": dict(request.headers), # Convert Header dict
                            "post_data": post_data_str,
                            "resource_type": request.resource_type,
                            "is_navigation_request": request.is_navigation_request(),
                            "timestamp": time.time()
                        })
                    except Exception as e:
                        if self.logger:
                            self.logger.warning(f"Error capturing request details for {request.url}: {e}", tag="CAPTURE")
                        captured_requests.append({"event_type": "request_capture_error", "url": request.url, "error": str(e), "timestamp": time.time()})

                async def handle_response_capture(response: BrowserResponse) -> None:
                    try:
                        try:
                            # body = await response.body()
                            # json_body = await response.json()
                            text_body = await response.text()
                        except Exception:
                            text_body = None
                            # json_body = None
                            # text_body = None
                        captured_requests.append({
                            "event_type": "response",
                            "url": response.url,
                            "status": response.status,
                            "status_text": response.status_text,
                            "headers": dict(response.headers), # Convert Header dict
                            "from_service_worker": response.from_service_worker,
                            "request_timing": response.request.timing, # Detailed timing info
                            "timestamp": time.time(),
                            "body" : {
                                # "raw": body,
                                # "json": json_body,
                                "text": text_body
                            }
                        })
                    except Exception as e:
                        if self.logger:
                            self.logger.warning(f"Error capturing response details for {response.url}: {e}", tag="CAPTURE")
                        captured_requests.append({"event_type": "response_capture_error", "url": response.url, "error": str(e), "timestamp": time.time()})

                async def handle_request_failed_capture(request: BrowserRequest) -> None:
                     try:
                        captured_requests.append({
                            "event_type": "request_failed",
                            "url": request.url,
                            "method": request.method,
                            "resource_type": request.resource_type,
                            "failure_text": str(request.failure) if request.failure else "Unknown failure",
                            "timestamp": time.time()
                        })
                     except Exception as e:
                        if self.logger:
                            self.logger.warning(f"Error capturing request failed details for {request.url}: {e}", tag="CAPTURE")
                        captured_requests.append({"event_type": "request_failed_capture_error", "url": request.url, "error": str(e), "timestamp": time.time()})

                page.on("request", handle_request_capture)
                network_listeners.append(("request", handle_request_capture))
                page.on("response", handle_response_capture)
                network_listeners.append(("response", handle_response_capture))
                page.on("requestfailed", handle_request_failed_capture)
                network_listeners.append(("requestfailed", handle_request_failed_capture))

            # Console Message Capturing
            if config.capture_console_messages:
                console_capture_started = True
                # Set up console capture using adapter
                handle_console = await self.adapter.setup_console_capture(page, captured_console)
                handle_error = await self.adapter.setup_error_capture(page, captured_console)

            # Set up console logging if requested
            # Note: For undetected browsers, console logging won't work directly
            # but captured messages can still be logged after retrieval
            # Get SSL certificate information if requested and URL is HTTPS
            ssl_cert = None
            if config.fetch_ssl_certificate and url.lower().startswith("https://"):
                ssl_cert = SSLCertificate.from_url(url)

            # Set up download handling
            # Use a named handler with a stable identity so the `finally:`
            # block can remove it via `page.remove_listener`. A fresh anonymous
            # lambda each crawl would accumulate on a reused page (session_id /
            # managed / persistent browser) because pyee stores handlers keyed
            # by identity and never dedupes new closures. Track spawned tasks
            # so any download still in flight at crawl boundary can be
            # cancelled / awaited before the next crawl resets
            # `self._downloaded_files`.
            if self.browser_config.accept_downloads:
                def handle_download(download: BrowserDownload) -> None:
                    task = asyncio.create_task(self._handle_download(download))
                    inflight_downloads.add(task)
                    task.add_done_callback(inflight_downloads.discard)

                page.on("download", handle_download)
                download_listener = handle_download

            # Handle page navigation and content loading
            if not config.js_only:
                await self.execute_hook("before_goto", page, context=context, url=url, config=config)

                # Check if this is a file:// or raw: URL that needs set_content() instead of goto()
                is_local_content = url.startswith("file://") or url.startswith("raw://") or url.startswith("raw:")

                if is_local_content:
                    # Load local content using set_content() instead of network navigation
                    if url.startswith("file://"):
                        local_file_path = url[7:]  # Remove 'file://' prefix
                        if not os.path.exists(local_file_path):
                            raise FileNotFoundError(f"Local file not found: {local_file_path}")
                        with open(local_file_path, "r", encoding="utf-8") as f:
                            html_content = f.read()
                    else:
                        # raw:// or raw:
                        html_content = url[6:] if url.startswith("raw://") else url[4:]

                    await page.set_content(
                        html_content, wait_until=_navigation_wait_until(config.wait_until)
                    )
                    response = None
                    # For raw: URLs, only use base_url if provided; don't fall back to the raw HTML string
                    redirected_url = config.base_url
                    status_code = 200
                    response_headers = {}
                else:
                    # Standard web navigation with goto()
                    try:
                        # Generate a unique nonce for this request
                        if config.experimental.get("use_csp_nonce", False):
                            nonce = hashlib.sha256(os.urandom(32)).hexdigest()

                            # Add CSP headers to the request
                            await page.set_extra_http_headers(
                                {
                                    "Content-Security-Policy": f"default-src 'self'; script-src 'self' 'nonce-{nonce}' 'strict-dynamic'"
                                }
                            )

                        telemetry["phase"] = "navigation"
                        response = await page.goto(
                            url,
                            wait_until=_navigation_wait_until(config.wait_until),
                            timeout=config.page_timeout,
                        )
                        redirected_url = response.url if response else page.url
                        redirected_status_code = response.status if response else None
                    except Error as e:
                        if robots_navigation is not None:
                            robots_navigation.raise_if_refused()
                        # Allow navigation to be aborted when downloading files
                        # This is expected behavior for downloads in some browser engines
                        error_detail = str(e)
                        if 'net::ERR_ABORTED' in error_detail and self.browser_config.accept_downloads:
                            self.logger.info(
                                message=f"Navigation aborted, likely due to file download: {url}",
                                tag="GOTO",
                                params={"url": url},
                            )
                            response = None
                        elif "Download is starting" in error_detail:
                            # Chromium refuses to render an attachment response
                            # (Content-Disposition: attachment) as a page: the
                            # target answered with a file.
                            raise TargetNavigationError(
                                f"Target navigation refused: {error_detail.splitlines()[0]}"
                            ) from e
                        elif config.proxy_config is None and any(
                            refusal in error_detail
                            for refusal in _TARGET_NAVIGATION_REFUSALS
                        ):
                            raise TargetNavigationError(
                                f"Target navigation refused: {error_detail}"
                            ) from e
                        else:
                            raise RuntimeError(f"Failed on navigating ACS-GOTO:\n{error_detail}")

                    # ──────────────────────────────────────────────────────────────
                    # Walk the redirect chain.  Playwright returns only the last
                    # hop, so we trace the `request.redirected_from` links until the
                    # first response that differs from the final one and surface its
                    # status-code.
                    # ──────────────────────────────────────────────────────────────
                    if response is None:
                        status_code = 200
                        response_headers = {}
                    else:
                        first_resp = response
                        req = response.request
                        _nav_hops = _count_redirect_hops(req)
                        if _nav_hops > 0:
                            telemetry["redirect_hops"] = _nav_hops
                        while req and req.redirected_from:
                            prev_req = req.redirected_from
                            prev_resp = await prev_req.response()
                            if prev_resp:                       # keep earliest
                                first_resp = prev_resp
                            req = prev_req

                        status_code = first_resp.status
                        response_headers = first_resp.headers

                await self.execute_hook(
                    "after_goto", page, context=context, url=url, response=response, config=config
                )

            else:
                status_code = 200
                response_headers = {}

            # Wait for body element and visibility. A frameset document has no
            # body; the visibility wait reads its frameset through the same body
            # accessor, so the attachment step must admit it too.
            telemetry["phase"] = "body_wait"
            try:
                await page.wait_for_selector("body, frameset", state="attached", timeout=30000)

                # Use the new check_visibility function with csp_compliant_wait
                _visibility_wait_start = time.perf_counter()
                is_visible = await self.csp_compliant_wait(
                    page,
                    BODY_VISIBLE_JS,
                    timeout=config.body_visibility_timeout,
                )

                _visibility_wait_ms = (
                    time.perf_counter() - _visibility_wait_start
                ) * 1000

                # csp_compliant_wait also returns False when the evaluation itself
                # fails (page closed, context destroyed by a redirect), which costs
                # no time — only warn about a wait that actually burned its budget.
                if (
                    not is_visible
                    and config.ignore_body_visibility
                    and _visibility_wait_ms >= config.body_visibility_timeout * 0.9
                ):
                    # The wait timed out and its result is about to be discarded, so
                    # the crawl still succeeds — just this much slower, on every crawl
                    # of this page. force_verbose because the whole point is that the
                    # delay is otherwise invisible, and the servers and batch jobs that
                    # most need to see it run with verbose off (see #2144).
                    self.logger.warning(
                        message=(
                            "Body never became visible after {elapsed}ms — the page may "
                            "use ng-cloak/v-cloak. This delay is added to every crawl of "
                            "this page; lower CrawlerRunConfig.body_visibility_timeout "
                            "to shorten it."
                        ),
                        tag="WARNING",
                        params={"elapsed": round(_visibility_wait_ms)},
                        force_verbose=True,
                    )

                if not is_visible and not config.ignore_body_visibility:
                    visibility_info = await self.check_visibility(page)
                    raise Error(f"Body element is hidden: {visibility_info}")

            except Error:
                visibility_info = await self.check_visibility(page)

                if self.browser_config.verbose:
                    self.logger.debug(
                        message="Body visibility info: {info}",
                        tag="DEBUG",
                        params={"info": visibility_info},
                    )

                if not config.ignore_body_visibility:
                    raise Error(f"Body element is hidden: {visibility_info}")

            # try:
            #     await page.wait_for_selector("body", state="attached", timeout=30000)

            #     await page.wait_for_function(
            #         """
            #         () => {
            #             const body = document.body;
            #             const style = window.getComputedStyle(body);
            #             return style.display !== 'none' &&
            #                 style.visibility !== 'hidden' &&
            #                 style.opacity !== '0';
            #         }
            #     """,
            #         timeout=30000,
            #     )
            # except Error as e:
            #     visibility_info = await page.evaluate(
            #         """
            #         () => {
            #             const body = document.body;
            #             const style = window.getComputedStyle(body);
            #             return {
            #                 display: style.display,
            #                 visibility: style.visibility,
            #                 opacity: style.opacity,
            #                 hasContent: body.innerHTML.length,
            #                 classList: Array.from(body.classList)
            #             }
            #         }
            #     """
            #     )

            #     if self.config.verbose:
            #         self.logger.debug(
            #             message="Body visibility info: {info}",
            #             tag="DEBUG",
            #             params={"info": visibility_info},
            #         )

            #     if not config.ignore_body_visibility:
            #         raise Error(f"Body element is hidden: {visibility_info}")

            # Handle content loading and viewport adjustment
            if not self.browser_config.text_mode and (
                config.wait_for_images or config.adjust_viewport_to_content
            ):
                await page.wait_for_load_state("domcontentloaded")
                await asyncio.sleep(0.1)

                # Check for image loading with improved error handling
                images_loaded = await self.csp_compliant_wait(
                    page,
                    "() => Array.from(document.getElementsByTagName('img')).every(img => img.complete)",
                    timeout=1000,
                )

                if not images_loaded and self.logger:
                    self.logger.warning(
                        message="Some images failed to load within timeout",
                        tag="SCRAPE",
                    )

            # Adjust viewport if needed
            if not self.browser_config.text_mode and config.adjust_viewport_to_content:
                cdp = None
                try:
                    dimensions = await self.get_page_dimensions(page)
                    page_height = dimensions["height"]
                    page_width = dimensions["width"]
                    # page_width = await page.evaluate(
                    #     "document.documentElement.scrollWidth"
                    # )
                    # page_height = await page.evaluate(
                    #     "document.documentElement.scrollHeight"
                    # )

                    target_width = self.browser_config.viewport_width
                    target_height = max(int(target_width * page_height / page_width), page_height)
                    await page.set_viewport_size(
                        {"width": target_width, "height": target_height}
                    )

                    scale = min(target_width / page_width, target_height / page_height)
                    cdp = await _new_page_cdp_session(page.context, page)
                    await cdp.send(
                        "Emulation.setDeviceMetricsOverride",
                        {
                            "width": page_width,
                            "height": page_height,
                            "deviceScaleFactor": 1,
                            "mobile": False,
                            "scale": scale,
                        },
                    )
                except Exception as e:
                    self.logger.warning(
                        message="Failed to adjust viewport to content: {error}",
                        tag="VIEWPORT",
                        params={"error": str(e)},
                    )
                finally:
                    if cdp is not None:
                        try:
                            await cdp.detach()
                        except Exception:
                            pass

            # Handle full page scanning
            if config.scan_full_page:
                scan_timeout = (config.page_timeout or 30000) / 1000  # ms to seconds
                deadline = page_deadline.get()
                if deadline is not None:
                    # Keep a reserve for content capture: a scan that runs out
                    # of the crawl's budget continues with a partial scroll
                    # instead of failing a crawl that already has its HTML.
                    reserve = max(2.0, scan_timeout * 0.1)
                    remaining = deadline - asyncio.get_running_loop().time() - reserve
                    scan_timeout = max(0.0, min(scan_timeout, remaining))
                try:
                    await asyncio.wait_for(
                        self._handle_full_page_scan(page, config.scroll_delay, config.max_scroll_steps),
                        timeout=scan_timeout,
                    )
                except asyncio.TimeoutError:
                    self.logger.warning(
                        message="Full page scan timed out after {timeout}s, continuing with partial scroll",
                        tag="PAGE_SCAN",
                        params={"timeout": scan_timeout},
                    )

            # --- Phase 1: Pre-wait JS and interaction ---

            # Execute js_code_before_wait (for triggering loading that wait_for checks)
            if config.js_code_before_wait:
                telemetry["phase"] = "js_eval"
                bw_result = await self.robust_execute_user_script(
                    page, config.js_code_before_wait
                )
                if not bw_result["success"]:
                    self.logger.warning(
                        message="js_code_before_wait had issues: {error}",
                        tag="JS_EXEC",
                        params={"error": bw_result.get("error")},
                    )

            # Handle user simulation — generate mouse movement and scroll
            # signals that anti-bot systems look for, without firing keyboard
            # events (ArrowDown triggers JS framework navigation) or clicking
            # at fixed positions (may hit buttons/links and navigate away).
            if config.simulate_user or config.magic:
                await page.mouse.move(random.randint(100, 300), random.randint(150, 300))
                await page.mouse.move(random.randint(300, 600), random.randint(200, 400))
                await page.mouse.wheel(0, random.randint(200, 400))

            # --- Phase 2: Wait for page readiness ---

            if config.wait_for:
                telemetry["phase"] = "wait_for"
                try:
                    timeout = config.wait_for_timeout if config.wait_for_timeout is not None else config.page_timeout
                    await self.smart_wait(
                        page, config.wait_for, timeout=timeout
                    )
                except Exception as e:
                    raise RuntimeError(f"Wait condition failed: {str(e)}")

            # Handle virtual scroll if configured (after wait_for so container exists)
            if config.virtual_scroll_config:
                await self._handle_virtual_scroll(page, config.virtual_scroll_config)

            # Pre-content retrieval hooks and delay
            await self.execute_hook("before_retrieve_html", page, context=context, config=config)
            if config.delay_before_return_html:
                await asyncio.sleep(config.delay_before_return_html)

            # --- Phase 3: Post-wait JS (runs on fully-loaded page) ---

            if config.js_code:
                telemetry["phase"] = "js_eval"
                execution_result = await self.robust_execute_user_script(
                    page, config.js_code
                )

                if not execution_result["success"]:
                    self.logger.warning(
                        message="User script execution had issues: {error}",
                        tag="JS_EXEC",
                        params={"error": execution_result.get("error")},
                    )

                await self.execute_hook("on_execution_started", page, context=context, config=config)
                await self.execute_hook("on_execution_ended", page, context=context, config=config, result=execution_result)

            # --- Phase 4: DOM processing before HTML capture ---

            # Update image dimensions if needed
            if not self.browser_config.text_mode:
                update_image_dimensions_js = load_js_script("update_image_dimensions")
                try:
                    try:
                        await page.wait_for_load_state("domcontentloaded", timeout=5)
                    except PlaywrightTimeoutError:
                        pass
                    async with undisturbed():
                        await self.adapter.evaluate(page, update_image_dimensions_js)
                except Exception as e:
                    self._raise_if_page_crashed(page)
                    self.logger.error(
                        message="Error updating image dimensions: {error}",
                        tag="ERROR",
                        params={"error": str(e)},
                    )

            # Process iframes if needed
            if config.process_iframes or config.remove_consent_popups or config.remove_overlay_elements:
                telemetry["phase"] = "dom_processing"
            if config.process_iframes:
                await within_page_budget(self.process_iframes(page, config.max_iframes))

            # Handle CMP/consent popup removal (before generic overlay removal)
            if config.remove_consent_popups:
                async with undisturbed():
                    await self.remove_consent_popups(page)

            # Handle overlay removal
            if config.remove_overlay_elements:
                async with undisturbed():
                    await self.remove_overlay_elements(page)

            # --- Phase 5: HTML capture ---
            telemetry["phase"] = "html_capture"

            if config.flatten_shadow_dom:
                # Use JS to serialize the full DOM including shadow roots
                flatten_js = load_js_script("flatten_shadow_dom")
                html = await self.adapter.evaluate(page, flatten_js)
                if not html or not isinstance(html, str):
                    # Fallback to normal capture if JS returned nothing
                    self.logger.warning(
                        message="Shadow DOM flattening returned no content, falling back to page.content()",
                        tag="SCRAPE",
                    )
                    html = await self._settled_content(page)
            elif config.css_selector:
                try:
                    selectors = [s.strip() for s in config.css_selector.split(',')]
                    html_parts = []

                    for selector in selectors:
                        try:
                            content = await self.adapter.evaluate(page,
                                f"""Array.from(document.querySelectorAll("{selector}"))
                                    .map(el => el.outerHTML)
                                    .join('')"""
                            )
                            html_parts.append(content)
                        except Error as e:
                            print(f"Warning: Could not get content for selector '{selector}': {str(e)}")

                    html = "<div class='crawl4ai-result'>\n" + "\n".join(html_parts) + "\n</div>"
                except Error as e:
                    raise RuntimeError(f"Failed to extract HTML content: {str(e)}")
            else:
                html = await self._settled_content(page)

            # Original-request status/headers keep their first-hop contract.
            # Snapshot the landed pair with the HTML, before export/hooks can
            # navigate again; site script may have replaced goto's document.
            if not url.startswith(("file://", "raw://", "raw:")):
                landed_url = page.url
                if document_response is not None:
                    redirected_url = document_response.url
                    redirected_status_code = document_response.status
                    doc_hops = _count_redirect_hops(getattr(document_response, "request", None))
                    if doc_hops > 0:
                        telemetry["redirect_hops"] = doc_hops
                if urldefrag(redirected_url)[0] != urldefrag(landed_url)[0]:
                    redirected_status_code = None
                redirected_url = landed_url

            await self.execute_hook(
                "before_return_html", page=page, html=html, context=context, config=config
            )

            # Handle PDF, MHTML and screenshot generation
            start_export_time = time.perf_counter()
            pdf_data = None
            screenshot_data = None
            quote_capture = None
            mhtml_data = None

            if config.pdf or config.capture_mhtml or config.screenshot:
                telemetry["phase"] = "export"
            if config.pdf:
                async with undisturbed():
                    pdf_data = await self.export_pdf(page)

            if config.capture_mhtml:
                async with undisturbed():
                    mhtml_data = await self.capture_mhtml(page)

            if config.screenshot:
                if config.screenshot_wait_for:
                    await asyncio.sleep(config.screenshot_wait_for)
                if preview is not None:
                    await preview.finish()
                if config.screenshot_quotes and execution_session:
                    quote_capture = QuoteCapture(execution_session, config.screenshot_quotes)
                # The page and its early picture are good without this one, so running out of time here costs only it.
                is_pictured = preview is not None and is_watched and preview.reason == 'sent'
                deadline = page_deadline.get() if is_pictured else None
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout_at(deadline and deadline - _CLOSE_RESERVE_S), undisturbed():
                        screenshot_data = await self.take_screenshot(
                            page, quote_capture=quote_capture,
                            screenshot_height_threshold=config.screenshot_height_threshold,
                            force_viewport_screenshot=config.force_viewport_screenshot,
                            scan_full_page=config.scan_full_page,
                            scroll_delay=config.scroll_delay,
                            hide_ads=self.browser_config.avoid_ads,
                            hide_consent=config.remove_consent_popups,
                            skip_covered=is_watched,  # A notice would only take the page away again.
                            screenshot_format=config.screenshot_format,
                            screenshot_quality=config.screenshot_quality,
                        )

            if screenshot_data or pdf_data or mhtml_data:
                self.logger.info(
                    message="Exporting media (PDF/MHTML/screenshot) took {duration:.2f}s",
                    tag="EXPORT",
                    params={"duration": time.perf_counter() - start_export_time},
                )

            # Define delayed content getter
            async def get_delayed_content(delay: float | None = None) -> str:
                delay = 5.0 if delay is None else delay
                self.logger.info(
                    message="Waiting for {delay} seconds before retrieving content for {url}",
                    tag="INFO",
                    params={"delay": delay, "url": url},
                )
                await asyncio.sleep(delay)
                # When `config.session_id` keeps the page open, read the
                # current page content so any changes made during the delay
                # are reflected. Otherwise the `finally` block below may have
                # closed `page` before this callable runs, so fall back to the
                # HTML captured at crawl time.
                if config.session_id and page is not None and not page.is_closed():
                    try:
                        return await asyncio.wait_for(page.content(), config.page_timeout / 1000)
                    except Error as error:
                        if "closed" in str(error).lower():
                            return html
                        raise
                return html

            # For adapters that buffer console messages in-page (e.g.
            # UndetectedAdapter), surface them BEFORE building the response.
            # AsyncCrawlResponse is a Pydantic v2 model that copies its
            # console_messages list at construction, so the finally-block
            # retrieval alone would never reach the returned response. For
            # event-based adapters (PlaywrightAdapter/StealthAdapter),
            # retrieve_console_messages is a no-op, so this is safe for all
            # adapter types.
            if config.capture_console_messages:
                final_messages = await self.adapter.retrieve_console_messages(page)
                captured_console.extend(final_messages or [])

            # Return complete response
            if robots_navigation is not None:
                robots_navigation.raise_if_refused()
            if renderer_crashed or cdp_target_crash is not None:
                crash_info = await _resolve_crash_telemetry(allow_yield=True)
                if renderer_kill is not None:
                    err = RendererResourceLimitError(renderer_kill, telemetry=crash_info)
                else:
                    err = RendererCrashError("Target page crashed", telemetry=crash_info)
                _attach_failure_telemetry(
                    err, {**telemetry, "hop": "renderer"}
                )
                raise err
            self.browser_manager.consecutive_failures = 0
            assert status_code is not None, "Navigation did not supply a status code"
            response_failure_telemetry = None
            if not html or not html.strip():
                response_failure_telemetry = {**telemetry, "phase": "html_capture"}
                response_failure_telemetry["status_code"] = status_code
            elif any(
                telemetry.get(key) is not None
                for key in ("redirect_hops", "failed_request_url", "requestfailed_error")
            ):
                response_failure_telemetry = {
                    key: telemetry[key]
                    for key in ("redirect_hops", "failed_request_url", "requestfailed_error")
                    if telemetry.get(key) is not None
                }
            return AsyncCrawlResponse(
                html=html,
                response_headers=response_headers,
                js_execution_result=execution_result,
                status_code=status_code,
                screenshot=screenshot_data,
                quotes=quote_capture.locations if quote_capture else None,
                pdf_data=pdf_data,
                mhtml_data=mhtml_data,
                get_delayed_content=get_delayed_content,
                ssl_certificate=ssl_cert,
                downloaded_files=(
                    self._downloaded_files if self._downloaded_files else None
                ),
                redirected_url=redirected_url,
                redirected_status_code=redirected_status_code,
                # Include captured data if enabled
                network_requests=captured_requests if config.capture_network_requests else None,
                console_messages=captured_console if config.capture_console_messages else None,
                failure_telemetry=response_failure_telemetry,
            )

        except BaseException as error:
            if robots_navigation is not None:
                robots_navigation.close_admission()
            if isinstance(error, RobotsPolicyRefusal):
                telemetry["hop"] = "robots"
                telemetry["phase"] = "robots_check"
                _attach_failure_telemetry(error, telemetry, status_code=error.status_code)
            # Timeout cancellation reaches here before finally closes the page.
            # Playwright navigation errors may wrap its TimeoutError in RuntimeError.
            failure = str(error).lower()
            cancelled = isinstance(error, asyncio.CancelledError)
            deadline = page_deadline.get()
            timed_out = (isinstance(error, (asyncio.TimeoutError, PlaywrightTimeoutError))
                         or "timeout" in failure
                         or (cancelled and deadline is not None
                             and asyncio.get_running_loop().time() >= deadline))
            crashed = renderer_crashed or cdp_target_crash is not None
            effective_browser_pid = (
                browser_pid if browser_pid is not None
                else getattr(self.browser_manager, "browser_pid", None)
            )
            browser_kill = (
                self.browser_manager.active_browser_kill(effective_browser_pid)
                if isinstance(self.browser_manager, BrowserManager) else None
            )
            if renderer_kill is None and browser_kill is not None:
                renderer_kill = browser_kill
            closed = (
                "target closed" in failure
                or "targetclosed" in failure
                or "has been closed" in failure
            )
            if page is not None and not crashed and browser_kill is None and (timed_out or cancelled):
                await self._terminate_page(page, config.page_termination_timeout, execution_session)
            # Only faults of the browser itself count toward replacing it: a
            # batch of slow or dead target sites times out together, and
            # counting those recycled healthy browsers under live crawls.
            if crashed or closed:
                if renderer_kill is None:
                    self.browser_manager.consecutive_failures += 1
            if crashed:
                crash_info = await _resolve_crash_telemetry(
                    allow_yield=(not cancelled and browser_kill is None)
                )
                if renderer_kill is not None:
                    if isinstance(error, RendererResourceLimitError) and error.telemetry is crash_info:
                        _attach_failure_telemetry(error, {**telemetry, "hop": "renderer"})
                        raise
                    err = RendererResourceLimitError(renderer_kill, telemetry=crash_info)
                    _attach_failure_telemetry(err, {**telemetry, "hop": "renderer"})
                    raise err from error
                if isinstance(error, RendererCrashError) and error.telemetry is crash_info:
                    _attach_failure_telemetry(error, {**telemetry, "hop": "renderer"})
                    raise
                err = RendererCrashError("Target page crashed", telemetry=crash_info)
                _attach_failure_telemetry(err, {**telemetry, "hop": "renderer"})
                raise err from error
            if isinstance(error, RendererResourceLimitError):
                if error.telemetry is None:
                    error.telemetry = await _resolve_crash_telemetry(allow_yield=False)
                _attach_failure_telemetry(error, {**telemetry, "hop": "renderer"})
                raise
            if browser_kill is not None and (closed or timed_out or cancelled):
                crash_info = await _resolve_crash_telemetry(allow_yield=False)
                err = RendererResourceLimitError(browser_kill, telemetry=crash_info)
                _attach_failure_telemetry(err, {**telemetry, "hop": "renderer"})
                raise err from error
            if closed and self.browser_manager.tearing_down:
                # The pool is deliberately draining this browser (a renderer
                # kill, a resource-driven recycle, or teardown), so a page,
                # context or protocol call closed by that drain is a designed
                # rejection, not an unexpected fault.
                drain_err = Error(
                    "Target closed: browser drained by the resource watchdog"
                )
                _attach_failure_telemetry(drain_err, {**telemetry, "hop": "renderer"})
                raise drain_err from error
            _attach_failure_telemetry(error, telemetry, status_code=status_code)
            raise

        finally:
            if preview is not None:
                preview.stop()
            if page is not None:
                cleanup_cancelled = False
                # Always clean up event listeners to prevent accumulation across
                # reuses (even for session pages).
                try:
                    if robots_navigation is not None:
                        await asyncio.wait_for(robots_navigation.stop(), PAGE_CLOSE_SECONDS)
                    page.remove_listener("crash", on_crash)
                    page.remove_listener("response", on_document_response)
                    page.remove_listener("framenavigated", on_document_commit)
                    page.remove_listener("requestfailed", on_document_request_failed)
                    if cdp_crash_listener_attached and execution_session is not None:
                        try:
                            remove_fn = getattr(execution_session, "remove_listener", None)
                            if callable(remove_fn) and not inspect.iscoroutinefunction(remove_fn):
                                remove_fn("Target.targetCrashed", on_cdp_target_crashed)
                        except Exception:
                            pass
                    if crash_cleanup is not None:
                        await asyncio.shield(crash_cleanup)
                    for event, listener in network_listeners:
                        page.remove_listener(event, listener)
                    if console_capture_started:
                        final_messages = await asyncio.wait_for(
                            self.adapter.cleanup_console_capture(page, handle_console, handle_error),
                            PAGE_CLOSE_SECONDS,
                        )
                        captured_console.extend(final_messages or [])
                    # Remove the download listener registered in the try: block
                    # above and cancel any download still in flight. Without
                    # this, the handler (a fresh closure per crawl) would
                    # accumulate on a reused page, firing N times on the Nth
                    # crawl and leaking closures for the lifetime of the page.
                    if download_listener is not None:
                        page.remove_listener("download", download_listener)
                        for task in list(inflight_downloads):
                            task.cancel()
                        if inflight_downloads:
                            await asyncio.wait_for(
                                asyncio.gather(*inflight_downloads, return_exceptions=True),
                                PAGE_CLOSE_SECONDS,
                            )
                except asyncio.CancelledError:
                    cleanup_cancelled = True
                except Exception:
                    pass
                if not config.session_id:
                    # The manager owns bounded page/context teardown and settles
                    # the allocation token even if cleanup is cancelled.
                    try:
                        await self.browser_manager.release_page_with_context(page)
                    except asyncio.CancelledError:
                        cleanup_cancelled = True
                    except Exception:
                        pass

                if config.session_id and execution_session is not None:
                    try:
                        await asyncio.wait_for(execution_session.detach(), config.page_termination_timeout)
                    except asyncio.CancelledError:
                        cleanup_cancelled = True
                    except Exception:
                        pass
                self._page_crash_errors.pop(page, None)
                if cleanup_cancelled:
                    raise asyncio.CancelledError

    async def _handle_full_page_scan(
        self, page: BrowserPage, scroll_delay: float = 0.1, max_scroll_steps: int | None = None
    ):
        """
        Helper method to handle full page scanning.

        How it works:
        1. Get the viewport height.
        2. Scroll to the bottom of the page.
        3. Get the total height of the page.
        4. Scroll back to the top of the page.
        5. Scroll to the bottom of the page again.
        6. Continue scrolling until the bottom of the page is reached.

        Args:
            page (Page): The Playwright page object
            scroll_delay (float): The delay between page scrolls
            max_scroll_steps (Optional[int]): Maximum number of scroll steps to perform. Defaults to 10 to prevent infinite scroll hangs.

        """
        # Default to 10 steps to prevent infinite scroll on dynamic pages
        if max_scroll_steps is None:
            max_scroll_steps = 10

        try:
            viewport_size = page.viewport_size
            if viewport_size is None:
                default_viewport: ViewportSize = {
                    "width": self.browser_config.viewport_width,
                    "height": self.browser_config.viewport_height,
                }
                await page.set_viewport_size(default_viewport)
                viewport_size = default_viewport

            viewport_height = viewport_size.get("height", self.browser_config.viewport_height)
            current_position = viewport_height

            # await page.evaluate(f"window.scrollTo(0, {current_position})")
            await self.safe_scroll(page, 0, current_position, delay=scroll_delay)
            # await self.csp_scroll_to(page, 0, current_position)
            # await asyncio.sleep(scroll_delay)

            # total_height = await page.evaluate("document.documentElement.scrollHeight")
            dimensions = await self.get_page_dimensions(page)
            total_height = dimensions["height"]

            scroll_step_count = 0
            while current_position < total_height:
                #### 
                # NEW FEATURE: Check if we've reached the maximum allowed scroll steps
                # This prevents infinite scrolling on very long pages or infinite scroll scenarios
                # If max_scroll_steps is None, this check is skipped (unlimited scrolling - original behavior)
                ####
                if max_scroll_steps is not None and scroll_step_count >= max_scroll_steps:
                    break
                current_position = min(current_position + viewport_height, total_height)
                await self.safe_scroll(page, 0, current_position, delay=scroll_delay)

                # Increment the step counter for max_scroll_steps tracking
                scroll_step_count += 1
                
                # await page.evaluate(f"window.scrollTo(0, {current_position})")
                # await asyncio.sleep(scroll_delay)

                # new_height = await page.evaluate("document.documentElement.scrollHeight")
                dimensions = await self.get_page_dimensions(page)
                new_height = dimensions["height"]

                if new_height > total_height:
                    total_height = new_height

            # await page.evaluate("window.scrollTo(0, 0)")
            await self.safe_scroll(page, 0, 0)

        except Exception as e:
            self.logger.warning(
                message="Failed to perform full page scan: {error}",
                tag="PAGE_SCAN",
                params={"error": str(e)},
            )
        else:
            # await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            await self.safe_scroll(page, 0, total_height)

    async def _handle_virtual_scroll(self, page: BrowserPage, config: "VirtualScrollConfig"):
        """
        Handle virtual scroll containers (e.g., Twitter-like feeds) by capturing
        content at different scroll positions and merging unique elements.
        
        Following the design:
        1. Get container HTML
        2. Scroll by container height
        3. Wait and check if container HTML changed
        4. Three cases:
           - No change: continue scrolling
           - New items added (appended): continue (items already in page)
           - Items replaced: capture HTML chunk and add to list
        5. After N scrolls, merge chunks if any were captured
        
        Args:
            page: The Playwright page object
            config: Virtual scroll configuration
        """
        try:
            # Ensure config is a VirtualScrollConfig instance
            if isinstance(config, dict):
                config = VirtualScrollConfig.from_dict(config)
            
            self.logger.info(
                message="Starting virtual scroll capture for container: {selector}",
                tag="VSCROLL",
                params={"selector": config.container_selector}
            )
            
            # JavaScript function to handle virtual scroll capture
            virtual_scroll_js = """
            async (config) => {
                const container = document.querySelector(config.container_selector);
                if (!container) {
                    throw new Error(`Container not found: ${config.container_selector}`);
                }
                
                // List to store HTML chunks when content is replaced
                const htmlChunks = [];
                let previousHTML = container.innerHTML;
                let scrollCount = 0;
                
                // Determine scroll amount
                let scrollAmount;
                if (typeof config.scroll_by === 'number') {
                    scrollAmount = config.scroll_by;
                } else if (config.scroll_by === 'page_height') {
                    scrollAmount = window.innerHeight;
                } else { // container_height
                    scrollAmount = container.offsetHeight;
                }
                
                // Perform scrolling
                while (scrollCount < config.scroll_count) {
                    // Scroll the container
                    container.scrollTop += scrollAmount;
                    
                    // Wait for content to potentially load
                    await new Promise(resolve => setTimeout(resolve, config.wait_after_scroll * 1000));
                    
                    // Get current HTML
                    const currentHTML = container.innerHTML;
                    
                    // Determine what changed
                    if (currentHTML === previousHTML) {
                        // Case 0: No change - continue scrolling
                        console.log(`Scroll ${scrollCount + 1}: No change in content`);
                    } else if (currentHTML.startsWith(previousHTML)) {
                        // Case 1: New items appended - content already in page
                        console.log(`Scroll ${scrollCount + 1}: New items appended`);
                    } else {
                        // Case 2: Items replaced - capture the previous HTML
                        console.log(`Scroll ${scrollCount + 1}: Content replaced, capturing chunk`);
                        htmlChunks.push(previousHTML);
                    }
                    
                    // Update previous HTML for next iteration
                    previousHTML = currentHTML;
                    scrollCount++;
                    
                    // Check if we've reached the end
                    if (container.scrollTop + container.clientHeight >= container.scrollHeight - 10) {
                        console.log(`Reached end of scrollable content at scroll ${scrollCount}`);
                        // Capture final chunk if content was replaced
                        if (htmlChunks.length > 0) {
                            htmlChunks.push(currentHTML);
                        }
                        break;
                    }
                }
                
                // If we have chunks (case 2 occurred), merge them
                if (htmlChunks.length > 0) {
                    console.log(`Merging ${htmlChunks.length} HTML chunks`);
                    
                    // Parse all chunks to extract unique elements
                    const tempDiv = document.createElement('div');
                    const seenTexts = new Set();
                    const uniqueElements = [];
                    
                    // Process each chunk
                    for (const chunk of htmlChunks) {
                        tempDiv.innerHTML = chunk;
                        const elements = tempDiv.children;
                        
                        for (let i = 0; i < elements.length; i++) {
                            const element = elements[i];
                            // Normalize text for deduplication
                            const normalizedText = element.innerText
                                .toLowerCase()
                                .replace(/[\\s\\W]/g, ''); // Remove spaces and symbols
                            
                            if (!seenTexts.has(normalizedText)) {
                                seenTexts.add(normalizedText);
                                uniqueElements.push(element.outerHTML);
                            }
                        }
                    }
                    
                    // Replace container content with merged unique elements
                    container.innerHTML = uniqueElements.join('\\n');
                    console.log(`Merged ${uniqueElements.length} unique elements from ${htmlChunks.length} chunks`);
                    
                    return {
                        success: true,
                        chunksCount: htmlChunks.length,
                        uniqueCount: uniqueElements.length,
                        replaced: true
                    };
                } else {
                    console.log('No content replacement detected, all content remains in page');
                    return {
                        success: true,
                        chunksCount: 0,
                        uniqueCount: 0,
                        replaced: false
                    };
                }
            }
            """
            
            # Execute virtual scroll capture
            result = await self.adapter.evaluate(page, virtual_scroll_js, config.to_dict())
            
            if result.get("replaced", False):
                self.logger.success(
                    message="Virtual scroll completed. Merged {unique} unique elements from {chunks} chunks",
                    tag="VSCROLL",
                    params={
                        "unique": result.get("uniqueCount", 0),
                        "chunks": result.get("chunksCount", 0)
                    }
                )
            else:
                self.logger.info(
                    message="Virtual scroll completed. Content was appended, no merging needed",
                    tag="VSCROLL"
                )
            
        except Exception as e:
            self._raise_if_page_crashed(page)
            self.logger.error(
                message="Virtual scroll capture failed: {error}",
                tag="VSCROLL",
                params={"error": str(e)}
            )
            # Continue with normal flow even if virtual scroll fails

    async def _handle_download(self, download: BrowserDownload) -> None:
        """
        Handle file downloads.

        How it works:
        1. Get the suggested filename.
        2. Get the download path.
        3. Log the download.
        4. Start the download.
        5. Save the downloaded file.
        6. Log the completion.

        Args:
            download (Download): The Playwright download object

        Returns:
            None
        """
        try:
            suggested_filename = download.suggested_filename
            download_path = _safe_download_filepath(self.browser_config.downloads_path, suggested_filename)
            # Playwright's save_as performs the write itself (no O_NOFOLLOW
            # hook), so reject a symlink planted at the target before writing.
            if os.path.islink(download_path):
                raise ValueError(f"Refusing to write download through symlink: {download_path}")

            self.logger.info(
                message="Downloading {filename} to {path}",
                tag="FETCH",
                params={"filename": suggested_filename, "path": download_path},
            )

            start_time = time.perf_counter()
            await download.save_as(download_path)
            end_time = time.perf_counter()
            self._downloaded_files.append(download_path)

            self.logger.success(
                message="Downloaded {filename} successfully",
                tag="COMPLETE",
                params={
                    "filename": suggested_filename,
                    "path": download_path,
                    "duration": f"{end_time - start_time:.2f}s",
                },
            )
        except Exception as e:
            self.logger.error(
                message="Failed to handle download: {error}",
                tag="ERROR",
                params={"error": str(e)},
            )

    async def remove_overlay_elements(self, page: BrowserPage) -> None:
        """
        Removes popup overlays, modals, cookie notices, and other intrusive elements from the page.

        Args:
            page (Page): The Playwright page instance
        """
        remove_overlays_js = load_js_script("remove_overlay_elements")

        try:
            await self.adapter.evaluate(page,
                f"""
                (async () => {{
                    try {{
                        const removeOverlays = {remove_overlays_js};
                        await removeOverlays();
                        return {{ success: true }};
                    }} catch (error) {{
                        return {{
                            success: false,
                            error: error.toString(),
                            stack: error.stack
                        }};
                    }}
                }})()
            """
            )
            await page.wait_for_timeout(600)  # Wait for any animations to complete
        except Exception as e:
            self.logger.warning(
                message="Failed to remove overlay elements: {error}",
                tag="SCRAPE",
                params={"error": str(e)},
            )

    async def remove_consent_popups(self, page: BrowserPage) -> None:
        """
        Removes GDPR/cookie consent popups from known CMP providers (OneTrust, Cookiebot,
        TrustArc, Quantcast, Didomi, Usercentrics, Sourcepoint, Klaro, Osano, Iubenda,
        Complianz, CookieYes, ConsentManager, LiveRamp/Fides, etc.).

        Strategy:
        1. Try clicking "Accept All" buttons (cleanest dismissal, sets cookies)
        2. Try IAB TCF / CMP JavaScript APIs
        3. Remove known CMP containers by selector
        4. Handle iframe-based CMPs
        5. Restore body scroll

        Args:
            page (Page): The Playwright page instance
        """
        remove_consent_js = load_js_script("remove_consent_popups")

        try:
            await self.adapter.evaluate(page,
                f"""
                (async () => {{
                    try {{
                        const removeConsent = {remove_consent_js};
                        await removeConsent();
                        return {{ success: true }};
                    }} catch (error) {{
                        return {{
                            success: false,
                            error: error.toString(),
                            stack: error.stack
                        }};
                    }}
                }})()
            """
            )
            await page.wait_for_timeout(500)  # Wait for any animations to complete
        except Exception as e:
            self.logger.warning(
                message="Failed to remove consent popups: {error}",
                tag="SCRAPE",
                params={"error": str(e)},
            )

    async def export_pdf(self, page: BrowserPage) -> bytes:
        """
        Exports the current page as a PDF.

        Args:
            page (Page): The Playwright page object

        Returns:
            bytes: The PDF data
        """
        pdf_data = await page.pdf(print_background=True)
        return pdf_data
        
    async def capture_mhtml(self, page: BrowserPage) -> Optional[str]:
        """
        Captures the current page as MHTML using CDP.
        
        MHTML (MIME HTML) is a web page archive format that combines the HTML content 
        with its resources (images, CSS, etc.) into a single MIME-encoded file.
        
        Args:
            page (Page): The Playwright page object
            
        Returns:
            Optional[str]: The MHTML content as a string, or None if there was an error
        """
        cdp_session = None
        try:
            # Ensure the page is fully loaded before capturing
            try:
                # Wait for DOM content and network to be idle
                await page.wait_for_load_state("domcontentloaded", timeout=5000)
                await page.wait_for_load_state("networkidle", timeout=5000)
                
                # Give a little extra time for JavaScript execution
                await page.wait_for_timeout(1000)
                
                # Wait for any animations to complete
                await page.evaluate("""
                    () => new Promise(resolve => {
                        // First requestAnimationFrame gets scheduled after the next repaint
                        requestAnimationFrame(() => {
                            // Second requestAnimationFrame gets called after all animations complete
                            requestAnimationFrame(resolve);
                        });
                    })
                """)
            except Error as e:
                if self.logger:
                    self.logger.warning(
                        message="Wait for load state timed out: {error}",
                        tag="MHTML",
                        params={"error": str(e)},
                    )
            
            # Create a new CDP session
            cdp_session = await _new_page_cdp_session(page.context, page)
            
            # Call Page.captureSnapshot with format "mhtml"
            result = await cdp_session.send("Page.captureSnapshot", {"format": "mhtml"})
            
            # The result contains a 'data' field with the MHTML content
            mhtml_content = result.get("data")
            
            return mhtml_content
        except Exception as e:
            self._raise_if_page_crashed(page)
            # Log the error but don't raise it - we'll just return None for the MHTML
            if self.logger:
                self.logger.error(
                    message="Failed to capture MHTML: {error}",
                    tag="MHTML",
                    params={"error": str(e)},
                )
            return None
        finally:
            # Detach the CDP session to clean up resources. This must run even
            # when send() raises, otherwise the CDP session leaks (orphaned
            # session accumulating on the page/context for long-running crawls).
            if cdp_session is not None:
                try:
                    await cdp_session.detach()
                except Exception:
                    pass

    async def take_screenshot(self, page: BrowserPage, **kwargs) -> Optional[str]:
        """
        Take a screenshot of the current page.

        Args:
            page (Page): The Playwright page object
            kwargs: Additional keyword arguments

        Returns:
            str: The base64-encoded screenshot data
        """
        # Check if viewport-only screenshot is forced
        force_viewport = kwargs.get('force_viewport_screenshot', False)
        scan_full_page = kwargs.get('scan_full_page', True)
        screenshot_format = kwargs.get('screenshot_format', 'png')
        screenshot_quality = kwargs.get('screenshot_quality', 85)

        async def _capture_naive():
            if screenshot_format == 'png' and not kwargs.get('quote_capture') and not kwargs.get('hide_ads'):
                return await self.take_screenshot_naive(page)
            return await self.take_screenshot_naive(
                page, quote_capture=kwargs.get('quote_capture'),
                hide_ads=kwargs.get('hide_ads', False),
                hide_consent=kwargs.get('hide_consent', False),
                skip_covered=kwargs.get('skip_covered', False),
                screenshot_format=screenshot_format,
                screenshot_quality=screenshot_quality,
            )

        if force_viewport or not scan_full_page:
            # Use viewport-only screenshot
            return await _capture_naive()

        need_scroll = await self.page_need_scroll(page)

        if not need_scroll:
            # Page is short enough, just take a screenshot
            return await _capture_naive()
        # Page is too long, try to take a full-page screenshot
        if not kwargs.get('hide_ads'):
            return await self.take_screenshot_scroller(page, **kwargs)
        await self._wait_for_paint_settle(page, wait_for_load=True)
        kwargs['is_settled'] = True
        # The ad-slot helper uses the owning context to attach CDP for either driver.
        async with page_without_ad_slots(cast(Page, page), consent=kwargs.get('hide_consent', False)) as covered:
            if covered and kwargs.get('skip_covered'):
                return None
            return await self.take_screenshot_scroller(page, **kwargs)

    async def take_screenshot_scroller(self, page: BrowserPage, **kwargs) -> Optional[str]:
        """
        Attempt to set a large viewport and take a full-page screenshot.
        If still too large, segment the page as before.

        Requires pdf2image and poppler.

        Args:
            page (Page): The Playwright page object
            kwargs: Additional keyword arguments

        Returns:
            Optional[str]: The base64-encoded screenshot, or None when capture failed
        """
        try:
            if not kwargs.get('is_settled'):
                await self._wait_for_paint_settle(page, wait_for_load=True)
            # Save original viewport so we can restore it after capture
            original_viewport = page.viewport_size
            if original_viewport is None:
                raise Error("Cannot restore an unset viewport after a scrolling screenshot")

            # Content wider than the layout viewport (a sideways carousel) would
            # otherwise set the capture width, and an endless page its height.
            # These bounds cap the renderer surface and the stitched image in memory.
            dimensions = await self.get_page_dimensions(page)
            layout_width = original_viewport["width"] or self.browser_config.viewport_width
            page_width = min(dimensions["width"], layout_width)

            # Freeze element dimensions before viewport change to prevent
            # responsive CSS from rescaling images (fixes Elementor distortion)
            await page.evaluate("""
                document.querySelectorAll('img, video, picture, svg, canvas').forEach(el => {
                    const rect = el.getBoundingClientRect();
                    if (rect.width > 0 && rect.height > 0) {
                        el.style.setProperty('width', rect.width + 'px', 'important');
                        el.style.setProperty('height', rect.height + 'px', 'important');
                        el.dataset.crawl4aiFrozen = '1';
                    }
                });
            """)

            # Captures come back in device pixels, so the budget divides by the
            # device pixel ratio squared as well as the CSS width.
            pixel_ratio = await page.evaluate("window.devicePixelRatio") or 1
            page_height = min(
                dimensions["height"],
                int(_MAX_RENDER_PIXELS // (page_width * pixel_ratio * pixel_ratio)),
            )

            # Set a large viewport
            large_viewport_height = min(
                page_height,
                kwargs.get("screenshot_height_threshold", SCREENSHOT_HEIGHT_TRESHOLD),
            )
            await page.set_viewport_size(
                {"width": page_width, "height": large_viewport_height}
            )

            # Page still too long, segment approach
            scroll_delay = kwargs.get("scroll_delay", 0.2)
            segments = []
            viewport_height = large_viewport_height

            num_segments = (page_height // viewport_height) + 1
            for i in range(num_segments):
                y_offset = i * viewport_height
                # Special handling for the last segment
                if i == num_segments - 1:
                    last_part_height = page_height % viewport_height

                    # If page_height is an exact multiple of viewport_height,
                    # we don't need an extra segment
                    if last_part_height == 0:
                        # Skip last segment if page height is exact multiple of viewport
                        break

                    # Adjust viewport to exactly match the remaining content height
                    await page.set_viewport_size({"width": page_width, "height": last_part_height})

                await page.evaluate(f"window.scrollTo(0, {y_offset})")
                await asyncio.sleep(scroll_delay)  # wait for render (respects scroll_delay config)
                await self._wait_for_paint_settle(page, wait_for_load=False)

                # Capture the current segment
                seg_shot = await page.screenshot(full_page=False, type="jpeg", quality=85)
                img = Image.open(BytesIO(seg_shot)).convert("RGB")
                segments.append(img)

            # Unfreeze element dimensions and restore original viewport
            await page.evaluate("""
                document.querySelectorAll('[data-crawl4ai-frozen]').forEach(el => {
                    el.style.removeProperty('width');
                    el.style.removeProperty('height');
                    delete el.dataset.crawl4aiFrozen;
                });
            """)
            await page.set_viewport_size(original_viewport)

            total_height = sum(img.height for img in segments)
            stitched = Image.new("RGB", (segments[0].width, total_height))
            offset = 0
            for img in segments:
                # stitched.paste(img, (0, offset))
                stitched.paste(img.convert("RGB"), (0, offset))
                offset += img.height

            buffered = BytesIO()
            stitched = stitched.convert("RGB")
            screenshot_format = kwargs.get("screenshot_format", "png")
            if screenshot_format == "webp":
                stitched.save(
                    buffered,
                    format="WEBP",
                    quality=kwargs.get("screenshot_quality", 85),
                )
            else:
                stitched.save(buffered, format="PNG")
            encoded = base64.b64encode(buffered.getvalue()).decode("utf-8")

            return encoded
        except Exception as e:
            self._raise_if_page_crashed(page)
            error_message = f"Failed to take large viewport screenshot: {str(e)}"
            self.logger.error(
                message="Large viewport screenshot failed: {error}",
                tag="ERROR",
                params={"error": error_message},
            )
            return None
        # finally:
        #     await page.close()

    async def take_screenshot_naive(
        self,
        page: BrowserPage,
        screenshot_format: str = "png",
        screenshot_quality: int = 85,
        quote_capture: QuoteCapture | None = None,
        hide_ads: bool = False,
        hide_consent: bool = False,
        skip_covered: bool = False,
    ) -> Optional[str]:
        """
        Takes a screenshot of the current page.

        A failed capture returns None rather than a picture of the error, which
        callers would otherwise store as the page's screenshot.

        Args:
            page (Page): The Playwright page instance
            screenshot_format (str): Target output format ('png' or 'webp')
            screenshot_quality (int): Compression quality (1-100) for 'webp'
            hide_ads (bool): Leave out the room kept for blocked ads
            hide_consent (bool): With hide_ads, leave out cookie notices that opened late
            skip_covered (bool): With hide_ads, take none while a notice the page insists on covers it

        Returns:
            Optional[str]: Base64-encoded screenshot, or None when capture failed or was skipped
        """
        try:
            await self._wait_for_paint_settle(page, wait_for_load=True)
            # The picture helpers use only the shared CDP and screenshot operations.
            picture_page = cast(Page, page)
            async with page_without_ad_slots(picture_page, consent=hide_consent) if hide_ads else contextlib.nullcontext(False) as covered:
                if covered and skip_covered:
                    return None
                screenshot = await quote_capture.screenshot(picture_page) if quote_capture else await page.screenshot(full_page=False)
            if screenshot_format == "webp":
                return await asyncio.to_thread(
                    _encode_screenshot_bytes,
                    screenshot,
                    screenshot_format,
                    screenshot_quality,
                )
            return base64.b64encode(screenshot).decode("utf-8")
        except Exception as e:
            self._raise_if_page_crashed(page)
            error_message = f"Failed to take screenshot: {str(e)}"
            self.logger.error(
                message="Screenshot failed: {error}",
                tag="ERROR",
                params={"error": error_message},
            )
            return None
        # finally:
        #     await page.close()

    async def robust_execute_user_script(
        self, page: BrowserPage, js_code: Union[str, List[str]]
    ) -> Dict[str, Any]:
        """
        Executes user-provided JavaScript code with proper error handling and context,
        supporting both synchronous and async user code, plus navigations.

        How it works:
        1. Wait for load state 'domcontentloaded'
        2. If js_code is a string, execute it directly
        3. If js_code is a list, execute each element in sequence
        4. Wait for load state 'networkidle'
        5. Return results

        Args:
            page (Page): The Playwright page instance
            js_code (Union[str, List[str]]): The JavaScript code to execute

        Returns:
            Dict[str, Any]: The results of the execution
        """
        try:
            await page.wait_for_load_state("domcontentloaded")

            if isinstance(js_code, str):
                scripts = [js_code]
            else:
                scripts = js_code

            results = []
            for script in scripts:
                try:
                    # Attempt the evaluate
                    # If the user code triggers navigation, we catch the "context destroyed" error
                    # then wait for the new page to load before continuing
                    result = None
                    try:
                        # OLD VERSION:
                        # result = await page.evaluate(
                        #     f"""
                        # (async () => {{
                        #     try {{
                        #         const script_result = {script};
                        #         return {{ success: true, result: script_result }};
                        #     }} catch (err) {{
                        #         return {{ success: false, error: err.toString(), stack: err.stack }};
                        #     }}
                        # }})();
                        # """
                        # )
                        
                        # """ NEW VERSION:
                        # When {script} contains statements (e.g., const link = …; link.click();), 
                        # this forms invalid JavaScript, causing Playwright execution error: SyntaxError: Unexpected token 'const'.
                        # """
                        result = await self.adapter.evaluate(page,
                            f"""
                        (async () => {{
                            try {{
                                return await (async () => {{
                                    {script}
                                }})();
                            }} catch (err) {{
                                return {{ success: false, error: err.toString(), stack: err.stack }};
                            }}
                        }})();
                        """
                        )
                    except Error as e:
                        # If it's due to navigation destroying the context, handle gracefully
                        self._raise_if_page_crashed(page)
                        if "Execution context was destroyed" in str(e):
                            self.logger.info(
                                "Navigation triggered by script, waiting for load state",
                                tag="JS_EXEC",
                            )
                            try:
                                await page.wait_for_load_state("load", timeout=30000)
                            except Error as nav_err:
                                self.logger.warning(
                                    message="Navigation wait failed: {error}",
                                    tag="JS_EXEC",
                                    params={"error": str(nav_err)},
                                )
                            try:
                                await page.wait_for_load_state(
                                    "networkidle", timeout=30000
                                )
                            except Error as nav_err:
                                self.logger.warning(
                                    message="Network idle wait failed: {error}",
                                    tag="JS_EXEC",
                                    params={"error": str(nav_err)},
                                )
                            # Return partial success, or adapt as you see fit
                            result = {
                                "success": True,
                                "info": "Navigation triggered, ignoring context destroyed error",
                            }
                        else:
                            # It's some other error, log and continue
                            self.logger.error(
                                message="Playwright execution error: {error}",
                                tag="JS_EXEC",
                                params={"error": str(e)},
                            )
                            result = {"success": False, "error": str(e)}

                    # If we made it this far with no repeated error, do post-load waits
                    try:
                        await page.wait_for_load_state("domcontentloaded", timeout=5000)
                    except Error as e:
                        self.logger.warning(
                            message="DOM content load timeout: {error}",
                            tag="JS_EXEC",
                            params={"error": str(e)},
                        )

                    # t1 = time.time()
                    # try:
                    #     await page.wait_for_load_state('networkidle', timeout=5000)
                    #     print("Network idle after script execution in", time.time() - t1)
                    # except Error as e:
                    #     self.logger.warning(
                    #         message="Network idle timeout: {error}",
                    #         tag="JS_EXEC",
                    #         params={"error": str(e)}
                    #     )

                    results.append(result if result else {"success": True})

                except Exception as e:
                    self._raise_if_page_crashed(page)
                    # Catch anything else
                    self.logger.error(
                        message="Script chunk failed: {error}",
                        tag="JS_EXEC",
                        params={"error": str(e)},
                    )
                    results.append({"success": False, "error": str(e)})

            return {"success": True, "results": results}

        except Exception as e:
            self._raise_if_page_crashed(page)
            self.logger.error(
                message="Script execution failed: {error}",
                tag="JS_EXEC",
                params={"error": str(e)},
            )
            return {"success": False, "error": str(e)}

    async def check_visibility(self, page):
        """
        Checks if an element is visible on the page.

        Args:
            page: Playwright page object

        Returns:
            Boolean indicating visibility
        """
        return await self.adapter.evaluate(page, BODY_VISIBLE_JS)

    async def safe_scroll(self, page: BrowserPage, x: int, y: int, delay: float = 0.1):
        """
        Safely scroll the page with rendering time.

        Args:
            page: Playwright page object
            x: Horizontal scroll position
            y: Vertical scroll position
        """
        result = await self.csp_scroll_to(page, x, y)
        if result["success"]:
            await page.wait_for_timeout(delay * 1000)
        return result

    async def csp_scroll_to(self, page: BrowserPage, x: int, y: int) -> Dict[str, Any]:
        """
        Performs a CSP-compliant scroll operation and returns the result status.

        Args:
            page: Playwright page object
            x: Horizontal scroll position
            y: Vertical scroll position

        Returns:
            Dict containing scroll status and position information
        """
        try:
            result = await self.adapter.evaluate(page,
                f"""() => {{
                    try {{
                        const startX = window.scrollX;
                        const startY = window.scrollY;
                        window.scrollTo({x}, {y});
                        
                        // Get final position after scroll
                        const endX = window.scrollX;
                        const endY = window.scrollY;
                        
                        return {{
                            success: true,
                            startPosition: {{ x: startX, y: startY }},
                            endPosition: {{ x: endX, y: endY }},
                            targetPosition: {{ x: {x}, y: {y} }},
                            delta: {{
                                x: Math.abs(endX - {x}),
                                y: Math.abs(endY - {y})
                            }}
                        }};
                    }} catch (e) {{
                        return {{
                            success: false,
                            error: e.toString()
                        }};
                    }}
                }}"""
            )

            if not result["success"]:
                self.logger.warning(
                    message="Scroll operation failed: {error}",
                    tag="SCROLL",
                    params={"error": result.get("error")},
                )

            return result

        except Exception as e:
            self.logger.error(
                message="Failed to execute scroll: {error}",
                tag="SCROLL",
                params={"error": str(e)},
            )
            return {"success": False, "error": str(e)}

    async def get_page_dimensions(self, page: BrowserPage):
        """
        Get the dimensions of the page.

        Args:
            page: Playwright page object

        Returns:
            Dict containing width and height of the page
        """
        return await self.adapter.evaluate(page,
            """
            () => {
                const {scrollWidth, scrollHeight} = document.documentElement;
                return {width: scrollWidth, height: scrollHeight};
            }
        """
        )

    async def page_need_scroll(self, page: BrowserPage) -> bool:
        """
        Determine whether the page need to scroll

        Args:
            page: Playwright page object

        Returns:
            bool: True if page needs scrolling
        """
        try:
            need_scroll = await self.adapter.evaluate(page,
                """
            () => {
                const scrollHeight = document.documentElement.scrollHeight;
                const viewportHeight = window.innerHeight;
                return scrollHeight > viewportHeight;
            }
            """
            )
            return need_scroll
        except Exception as e:
            self.logger.warning(
                message="Failed to check scroll need: {error}. Defaulting to True for safety.",
                tag="SCROLL",
                params={"error": str(e)},
            )
            return True  # Default to scrolling if check fails


####################################################################################################
# HTTP Crawler Strategy
####################################################################################################

def _safe_download_filepath(downloads_path: str, filename: str) -> str:
    """Resolve a download destination confined to ``downloads_path``.

    The filename is derived from attacker-influenced input (a remote
    Content-Disposition header, or the browser's suggested filename), so it is
    reduced to a bare basename (dropping absolute paths and ``..`` traversal)
    and the resolved path is re-checked to live inside the downloads root,
    rejecting any pre-existing symlink that points outside. Raises ValueError
    on any escape. The final write must still use ``_nofollow_opener`` (or an
    equivalent ``O_NOFOLLOW`` / pre-write symlink check) to close the TOCTOU
    window between this check and the open.
    """
    safe_name = os.path.basename(filename or "")
    if not safe_name or safe_name in (".", ".."):
        safe_name = f"download_{hashlib.md5((filename or '').encode()).hexdigest()[:10]}"
    real_root = os.path.realpath(downloads_path)
    real_path = os.path.realpath(os.path.join(real_root, safe_name))
    if os.path.commonpath([real_root, real_path]) != real_root:
        raise ValueError(f"Unsafe download filename rejected: {filename!r}")
    return real_path


def _nofollow_opener(path, flags):
    """Opener for ``open``/``aiofiles.open`` that refuses to follow a symlink at
    the final path component, closing the TOCTOU symlink-swap race after a path
    has been confined by ``_safe_download_filepath``."""
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None:
        # Windows does not expose O_NOFOLLOW. Keep the portable path usable,
        # while rejecting an already-present link immediately before open.
        if os.path.islink(path):
            raise OSError(f"Refusing to open download through symlink: {path}")
        return os.open(path, flags)
    return os.open(path, flags | nofollow)


class HTTPCrawlerError(Exception):
    """Base error class for HTTP crawler specific exceptions"""
    pass


class ConnectionTimeoutError(HTTPCrawlerError):
    """Raised when connection timeout occurs"""
    pass


class HTTPStatusError(HTTPCrawlerError):
    """Raised for unexpected status codes"""
    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        super().__init__(f"HTTP {status_code}: {message}")


class AsyncHTTPCrawlerStrategy(AsyncCrawlerStrategy):
    """
    Fast, lightweight HTTP-only crawler strategy optimized for memory efficiency.
    """
    
    __slots__ = ('logger', 'max_connections', 'dns_cache_ttl', 'chunk_size', '_session', 'hooks', 'browser_config')

    DEFAULT_TIMEOUT: Final[int] = 30
    DEFAULT_CHUNK_SIZE: Final[int] = 64 * 1024  
    DEFAULT_MAX_CONNECTIONS: Final[int] = min(32, (os.cpu_count() or 1) * 4)
    DEFAULT_DNS_CACHE_TTL: Final[int] = 300
    VALID_SCHEMES: Final = frozenset({'http', 'https', 'file', 'raw'})

    _BASE_HEADERS: Final = MappingProxyType({
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5',
        'Accept-Encoding': 'gzip, deflate, br',
        'Connection': 'keep-alive',
        'Upgrade-Insecure-Requests': '1',
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    })
    
    def __init__(
        self, 
        browser_config: Optional[HTTPCrawlerConfig] = None,
        logger: Optional[AsyncLogger] = None,
        max_connections: int = DEFAULT_MAX_CONNECTIONS,
        dns_cache_ttl: int = DEFAULT_DNS_CACHE_TTL,
        chunk_size: int = DEFAULT_CHUNK_SIZE
    ):
        """Initialize the HTTP crawler with config"""
        self.browser_config = browser_config or HTTPCrawlerConfig()
        self.logger = logger
        self.max_connections = max_connections
        self.dns_cache_ttl = dns_cache_ttl
        self.chunk_size = chunk_size
        self._session: Optional[aiohttp.ClientSession] = None
        
        self.hooks: dict[str, Callable[..., Awaitable[object]]] = {
            name: partial(self._execute_hook, lambda *args, **kwargs: None)
            for name in ('before_request', 'after_request', 'on_error')
        }
                      

    async def __aenter__(self) -> AsyncHTTPCrawlerStrategy:
        await self.start()
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        await self.close()

    @contextlib.asynccontextmanager
    async def _session_context(self) -> AsyncGenerator[aiohttp.ClientSession, None]:
        if self._session is None:
            await self.start()
        session = self._session
        if session is None:
            raise RuntimeError("HTTP crawler did not start a client session")
        yield session

    def set_hook(self, hook_type: str, hook_func: BrowserHook) -> None:
        if hook_type in self.hooks:
            self.hooks[hook_type] = partial(self._execute_hook, hook_func)
        else:
            raise ValueError(f"Invalid hook type: {hook_type}")

    async def _execute_hook(self, hook_func: BrowserHook, *args: object, **kwargs: object) -> object:
        if asyncio.iscoroutinefunction(hook_func):
            return await hook_func(*args, **kwargs)
        return hook_func(*args, **kwargs)

    async def start(self) -> None:
        if not self._session:
            connector = aiohttp.TCPConnector(
                limit=self.max_connections,
                ttl_dns_cache=self.dns_cache_ttl,
                use_dns_cache=True,
                force_close=False
            )
            self._session = aiohttp.ClientSession(
                headers=dict(self._BASE_HEADERS),
                connector=connector,
                timeout=ClientTimeout(total=self.DEFAULT_TIMEOUT)
            )

    async def close(self) -> None:
        if self._session and not self._session.closed:
            try:
                await asyncio.wait_for(self._session.close(), timeout=5.0)
            except asyncio.TimeoutError:
                if self.logger:
                    self.logger.warning(
                        message="Session cleanup timed out",
                        tag="CLEANUP"
                    )
            finally:
                self._session = None

    async def _stream_file(self, path: str) -> AsyncGenerator[memoryview, None]:
        async with aiofiles.open(path, mode='rb') as f:
            while chunk := await f.read(self.chunk_size):
                yield memoryview(chunk)

    async def _handle_file(self, path: str) -> AsyncCrawlResponse:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Local file not found: {path}")
            
        chunks = []
        async for chunk in self._stream_file(path):
            chunks.append(chunk.tobytes().decode('utf-8', errors='replace'))
            
        return AsyncCrawlResponse(
            html=''.join(chunks),
            response_headers={},
            status_code=200
        )

    async def _handle_raw(self, content: str, base_url: str | None = None) -> AsyncCrawlResponse:
        return AsyncCrawlResponse(
            html=content,
            response_headers={},
            status_code=200,
            # For raw: URLs, use base_url if provided; don't fall back to the raw content
            redirected_url=base_url
        )


    def _format_proxy_url(self, proxy_config: ProxyConfig | None) -> str | None:
        """Format ProxyConfig into aiohttp-compatible proxy URL."""
        if not proxy_config:
            return None

        server = proxy_config.server
        username = getattr(proxy_config, 'username', None)
        password = getattr(proxy_config, 'password', None)

        if username and password:
            # Insert credentials into URL: http://user:pass@host:port
            username = quote(username, safe='')
            password = quote(password, safe='')
            if '://' in server:
                protocol, rest = server.split('://', 1)
                return f"{protocol}://{username}:{password}@{rest}"
            else:
                return f"http://{username}:{password}@{server}"

        return server

    # Content types treated as text (decoded into html field)
    _TEXT_CONTENT_TYPES: Final = frozenset({
        'text/csv', 'text/plain', 'text/tab-separated-values', 'text/xml',
        'application/json', 'application/xml', 'application/xhtml+xml',
        'application/rss+xml', 'application/atom+xml', 'application/ld+json',
        'application/x-ndjson', 'text/calendar', 'text/vcard',
    })

    def _is_file_download(self, content_type: str, content_disposition: str) -> bool:
        """Detect if the HTTP response is a file download rather than an HTML page."""
        if 'attachment' in content_disposition:
            return True
        if not content_type or content_type == 'text/html':
            return False
        # Anything that isn't text/html is a file download
        return True

    def _is_text_content(self, content_type: str) -> bool:
        """Check if content type is text-based (safe to decode and put in html field)."""
        if content_type in self._TEXT_CONTENT_TYPES:
            return True
        # Catch-all for text/* subtypes not in the explicit set
        return content_type.startswith('text/')

    def _extract_filename(self, content_disposition: str, url: str, content_type: str) -> str:
        """Extract filename from Content-Disposition header or URL path."""
        # Try Content-Disposition first
        if content_disposition:
            import re
            # filename*=UTF-8''encoded_name (RFC 5987)
            match = re.search(r"filename\*=(?:UTF-8''|utf-8'')(.+?)(?:;|$)", content_disposition)
            if match:
                from urllib.parse import unquote
                return unquote(match.group(1).strip())
            # filename="name" or filename=name
            match = re.search(r'filename="?([^";]+)"?', content_disposition)
            if match:
                return match.group(1).strip()

        # Fall back to URL path
        path = urlparse(url).path
        if path and '/' in path:
            basename = path.rsplit('/', 1)[-1]
            if '.' in basename and len(basename) <= 255:
                return basename

        # Last resort: hash-based name with extension from content type
        ext_map = {
            'text/csv': '.csv', 'application/pdf': '.pdf',
            'application/zip': '.zip', 'image/png': '.png',
            'image/jpeg': '.jpg', 'application/json': '.json',
            'text/plain': '.txt', 'application/xml': '.xml',
        }
        ext = ext_map.get(content_type, '')
        return f"download_{hashlib.md5(url.encode()).hexdigest()[:10]}{ext}"

    async def _handle_http(
        self,
        url: str,
        config: CrawlerRunConfig
    ) -> AsyncCrawlResponse:
        async with self._session_context() as session:
            # page_timeout is in ms (Playwright convention), but aiohttp expects seconds
            timeout_sec = (config.page_timeout / 1000) if config.page_timeout else self.DEFAULT_TIMEOUT
            timeout = ClientTimeout(
                total=timeout_sec,
                connect=10,
                sock_read=30
            )

            headers = dict(self._BASE_HEADERS)
            if self.browser_config.headers:
                headers.update(self.browser_config.headers)

            request_kwargs = {
                'timeout': timeout,
                'allow_redirects': self.browser_config.follow_redirects,
                'ssl': self.browser_config.verify_ssl,
                'headers': headers
            }

            # Add proxy support - use config.proxy_config (set by arun() from rotation strategy or direct config)
            proxy_config = config.proxy_config
            if proxy_config:
                if isinstance(proxy_config, list):
                    raise AttributeError("HTTP crawling requires a single selected proxy")
                request_kwargs['proxy'] = self._format_proxy_url(proxy_config)

            if self.browser_config.method == "POST":
                if self.browser_config.data:
                    request_kwargs['data'] = self.browser_config.data
                if self.browser_config.json:
                    request_kwargs['json'] = self.browser_config.json

            await self.hooks['before_request'](url, request_kwargs)

            try:
                async with session.request(self.browser_config.method, url, **request_kwargs) as response:
                    raw_bytes = await response.read()
                    content = memoryview(raw_bytes)

                    if not (200 <= response.status < 300):
                        raise HTTPStatusError(
                            response.status,
                            f"Unexpected status code for {url}"
                        )

                    response_headers = dict(response.headers)
                    content_type = response.content_type or 'text/html'
                    content_type = content_type.split(';')[0].strip().lower()
                    content_disposition = response_headers.get('Content-Disposition', '')

                    downloaded_files = None
                    html = ""

                    if self._is_file_download(content_type, content_disposition):
                        # Save file to disk
                        downloads_path = self.browser_config.downloads_path or os.path.join(
                            os.path.expanduser("~"), ".crawl4ai", "downloads"
                        )
                        os.makedirs(downloads_path, exist_ok=True)

                        filename = self._extract_filename(content_disposition, url, content_type)
                        filepath = _safe_download_filepath(downloads_path, filename)

                        async with aiofiles.open(filepath, 'wb', opener=_nofollow_opener) as f:
                            await f.write(raw_bytes)

                        downloaded_files = [filepath]

                        # For text-based files, also decode into html (backward compatible)
                        if self._is_text_content(content_type):
                            encoding = response.charset
                            if not encoding:
                                detection_result = await asyncio.to_thread(chardet.detect, raw_bytes)
                                encoding = detection_result['encoding'] or 'utf-8'
                            html = raw_bytes.decode(encoding, errors='replace')
                    else:
                        # Standard HTML response — existing behavior
                        encoding = response.charset
                        if not encoding:
                            detection_result = await asyncio.to_thread(chardet.detect, content.tobytes())
                            encoding = detection_result['encoding'] or 'utf-8'
                        html = content.tobytes().decode(encoding, errors='replace')

                    result = AsyncCrawlResponse(
                        html=html,
                        response_headers=response_headers,
                        status_code=response.status,
                        redirected_url=str(response.url),
                        downloaded_files=downloaded_files,
                    )

                    await self.hooks['after_request'](result)
                    return result

            except aiohttp.ServerTimeoutError as e:
                await self.hooks['on_error'](e)
                raise ConnectionTimeoutError(f"Request timed out: {str(e)}")
                
            except aiohttp.ClientConnectorError as e:
                await self.hooks['on_error'](e)
                raise ConnectionError(f"Connection failed: {str(e)}")
                
            except aiohttp.ClientError as e:
                await self.hooks['on_error'](e)
                raise HTTPCrawlerError(f"HTTP client error: {str(e)}")
            
            except asyncio.exceptions.TimeoutError as e:
                await self.hooks['on_error'](e)
                raise ConnectionTimeoutError(f"Request timed out: {str(e)}")
            
            except Exception as e:
                await self.hooks['on_error'](e)
                raise HTTPCrawlerError(f"HTTP request failed: {str(e)}")

    async def crawl(
        self, 
        url: str, 
        config: Optional[CrawlerRunConfig] = None, 
        **kwargs
    ) -> AsyncCrawlResponse:
        config = config or CrawlerRunConfig.from_kwargs(kwargs)
        
        parsed = urlparse(url)
        scheme = parsed.scheme.rstrip('/')
        
        if scheme not in self.VALID_SCHEMES:
            raise ValueError(f"Unsupported URL scheme: {scheme}")
            
        try:
            if scheme == 'file':
                return await self._handle_file(parsed.path)
            elif scheme == 'raw':
                # Don't use parsed.path - urlparse truncates at '#' which is common in CSS
                # Strip prefix directly: "raw://" (6 chars) or "raw:" (4 chars)
                raw_content = url[6:] if url.startswith("raw://") else url[4:]
                return await self._handle_raw(raw_content, base_url=config.base_url)
            else:  # http or https
                return await self._handle_http(url, config)
                
        except Exception as e:
            if self.logger:
                self.logger.error(
                    message="Crawl failed: {error}",
                    tag="CRAWL",
                    params={"error": str(e), "url": url}
                )
            raise
