import asyncio
from collections import deque
from dataclasses import dataclass
import hashlib
import inspect
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import warnings
import weakref
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlsplit

import psutil
from playwright.async_api import BrowserContext, TimeoutError as PlaywrightTimeoutError

from .async_configs import BrowserConfig, CrawlerRunConfig
from .config import DOWNLOAD_PAGE_TIMEOUT, PAGE_TIMEOUT
from .js_snippet import load_js_script
from .utils import get_chromium_path


@dataclass(frozen=True)
class RendererKill:
    killed_at: float
    reason: str
    renderer_pid: int
    browser_pid: int
    rss_bytes: int
    rss_limit_bytes: int
    cpu_cores: Optional[float] = None
    cpu_limit_cores: Optional[float] = None


_TELEMETRY_TOKEN_RE = re.compile(r"[^A-Za-z0-9_.:-]+")
_MAX_RENDERER_PIDS = 16
# Linux Chromium reports SIGTRAP as raw signal 5 or shell-style wait status 128 + 5 (133).
_SIGTRAP_ERROR_CODES = frozenset({5, 133})


def _sanitize_telemetry_token(value: object, *, max_length: int = 64) -> Optional[str]:
    if not isinstance(value, str):
        return None
    cleaned = _TELEMETRY_TOKEN_RE.sub("", value.strip())
    return cleaned[:max_length] if cleaned else None


def _coerce_optional_int(value: object) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


@dataclass(frozen=True)
class TargetCrashEvent:
    observed_at: float
    target_id: Optional[str] = None
    status: Optional[str] = None
    error_code: Optional[int] = None
    browser_pid: Optional[int] = None


def parse_target_crash_event(
    params: object,
    *,
    observed_at: Optional[float] = None,
    browser_pid: Optional[int] = None,
) -> Optional[TargetCrashEvent]:
    """Normalize a CDP ``Target.targetCrashed`` payload without raising."""
    if not isinstance(params, dict):
        return None
    target_id = _sanitize_telemetry_token(params.get("targetId"))
    status = _sanitize_telemetry_token(params.get("status"))
    error_code = _coerce_optional_int(params.get("errorCode"))
    if target_id is None and status is None and error_code is None:
        return None
    return TargetCrashEvent(
        observed_at=time.monotonic() if observed_at is None else observed_at,
        target_id=target_id,
        status=status,
        error_code=error_code,
        browser_pid=_coerce_optional_int(browser_pid),
    )


@dataclass(frozen=True)
class RendererCrashTelemetry:
    renderer_crashed: bool = True
    browser_pid: Optional[int] = None
    renderer_pids: Tuple[int, ...] = ()
    browser_connected: Optional[bool] = None
    target_id: Optional[str] = None
    crash_status: Optional[str] = None
    error_code: Optional[int] = None
    crash_count: int = 1
    crash_reason: Optional[str] = None
    watchdog_kill_reason: Optional[str] = None
    watchdog_renderer_pid: Optional[int] = None
    last_renderer_rss_bytes: Optional[int] = None

    def to_dict(self) -> Dict[str, object]:
        data: Dict[str, object] = {
            "renderer_crashed": bool(self.renderer_crashed),
            "crash_count": self.crash_count,
        }
        if self.crash_reason is not None:
            data["crash_reason"] = self.crash_reason
        if self.crash_status is not None:
            data["crash_status"] = self.crash_status
        if self.error_code is not None:
            data["error_code"] = self.error_code
        if self.target_id is not None:
            data["target_id"] = self.target_id
        if self.browser_pid is not None:
            data["browser_pid"] = self.browser_pid
        if self.renderer_pids:
            data["renderer_pids"] = list(self.renderer_pids)
        if self.browser_connected is not None:
            data["browser_connected"] = self.browser_connected
        if self.watchdog_kill_reason is not None:
            data["watchdog_kill_reason"] = self.watchdog_kill_reason
        if self.watchdog_renderer_pid is not None:
            data["watchdog_renderer_pid"] = self.watchdog_renderer_pid
        if self.last_renderer_rss_bytes is not None:
            data["last_renderer_rss_bytes"] = self.last_renderer_rss_bytes
        return data


def _live_renderer_pids(browser_pid: Optional[int], *, limit: int = _MAX_RENDERER_PIDS) -> Tuple[int, ...]:
    """Return sorted live Chromium renderer child PIDs under ``browser_pid``, fail-safe."""
    pid = _coerce_optional_int(browser_pid)
    if pid is None or pid <= 0:
        return ()
    try:
        descendants = psutil.Process(pid).children(recursive=True)
    except Exception:
        return ()
    pids: List[int] = []
    for child in descendants:
        try:
            cmdline = child.cmdline()
            if "--type=renderer" in cmdline:
                child_pid = _coerce_optional_int(child.pid)
                if child_pid is not None:
                    pids.append(child_pid)
        except Exception:
            continue
    return tuple(sorted(set(pids))[:limit])


def _is_browser_connected(browser_manager: object) -> Optional[bool]:
    """Probe browser/context liveness without raising or triggering network I/O."""
    try:
        browser = getattr(browser_manager, "browser", None)
        if browser is not None:
            checker = getattr(browser, "is_connected", None)
            if callable(checker):
                connected = checker()
                if isinstance(connected, bool):
                    return connected
        default_context = getattr(browser_manager, "default_context", None)
        if default_context is not None:
            checker = getattr(default_context, "is_closed", None)
            if callable(checker):
                closed = checker()
                if isinstance(closed, bool):
                    return not closed
    except Exception:
        return None
    return None


def collect_renderer_crash_telemetry(
    browser_manager: object,
    *,
    crashed_at: float,
    window: float = 2.0,
    browser_pid: Optional[int] = None,
    target_id: Optional[str] = None,
    target_crash: Optional[TargetCrashEvent] = None,
    renderer_kill: Optional[RendererKill] = None,
) -> RendererCrashTelemetry:
    """Build structured crash attribution from page crash, CDP event, and process tree.

    Must never raise: callers invoke this while handling a renderer crash.
    """
    try:
        effective_pid = _coerce_optional_int(browser_pid)
        if effective_pid is None:
            effective_pid = _coerce_optional_int(getattr(browser_manager, "browser_pid", None))
        resolved_crash = target_crash if isinstance(target_crash, TargetCrashEvent) else None
        if resolved_crash is None and isinstance(browser_manager, BrowserManager):
            resolved_crash = browser_manager.attribute_target_crash(
                crashed_at, window, target_id=target_id, browser_pid=effective_pid,
            )
        kill = renderer_kill if isinstance(renderer_kill, RendererKill) else None
        watchdog_kill_reason = None
        watchdog_renderer_pid = None
        if kill is not None:
            watchdog_kill_reason = _sanitize_telemetry_token(kill.reason)
            watchdog_renderer_pid = _coerce_optional_int(kill.renderer_pid)
        crash_status = resolved_crash.status if resolved_crash is not None else None
        error_code = resolved_crash.error_code if resolved_crash is not None else None
        count = 1
        if isinstance(browser_manager, BrowserManager):
            browser_manager.renderer_crash_count += 1
            count = browser_manager.renderer_crash_count
            if kill is None:
                browser_manager.unexpected_renderer_crash_count += 1
                if error_code in _SIGTRAP_ERROR_CODES:
                    browser_manager.fatal_crash_error_code = error_code
        else:
            existing_count = _coerce_optional_int(getattr(browser_manager, "renderer_crash_count", None))
            if existing_count is not None and existing_count >= 0:
                count = existing_count + 1
                try:
                    setattr(browser_manager, "renderer_crash_count", count)
                except Exception:
                    pass
            if kill is None:
                existing_unexpected = _coerce_optional_int(
                    getattr(browser_manager, "unexpected_renderer_crash_count", None)
                )
                if existing_unexpected is not None and existing_unexpected >= 0:
                    try:
                        setattr(
                            browser_manager,
                            "unexpected_renderer_crash_count",
                            existing_unexpected + 1,
                        )
                    except Exception:
                        pass
                if error_code in _SIGTRAP_ERROR_CODES and hasattr(
                    browser_manager, "fatal_crash_error_code"
                ):
                    try:
                        setattr(browser_manager, "fatal_crash_error_code", error_code)
                    except Exception:
                        pass
        resolved_target_id = (
            (resolved_crash.target_id if resolved_crash is not None else None)
            or _sanitize_telemetry_token(target_id)
        )
        if kill is not None:
            crash_reason = "renderer_memory_limit" if kill.reason == "rss" else "renderer_cpu_limit"
        elif crash_status:
            crash_reason = crash_status
        else:
            crash_reason = "target_page_crashed"
        last_renderer_rss_bytes = _coerce_optional_int(
            getattr(browser_manager, "last_renderer_rss_bytes", None)
        )
        if last_renderer_rss_bytes is not None and last_renderer_rss_bytes < 0:
            last_renderer_rss_bytes = None
        return RendererCrashTelemetry(
            renderer_crashed=True,
            browser_pid=effective_pid,
            renderer_pids=_live_renderer_pids(effective_pid),
            browser_connected=_is_browser_connected(browser_manager),
            target_id=resolved_target_id,
            crash_status=crash_status,
            error_code=error_code,
            crash_count=count,
            crash_reason=crash_reason,
            watchdog_kill_reason=watchdog_kill_reason,
            watchdog_renderer_pid=watchdog_renderer_pid,
            last_renderer_rss_bytes=last_renderer_rss_bytes,
        )
    except Exception:
        return RendererCrashTelemetry(
            renderer_crashed=True,
            crash_count=1,
            crash_reason="target_page_crashed",
        )

# A hung Playwright call must not make the awaits above it uncancellable: the
# pool's 60s close cap is what SIGKILLs an abandoned Chromium, and it only
# fires if its cancellation is actually delivered.
CANCELLATION_GRACE_SECONDS = 20.0
# A recycle that never finishes would hold admission closed forever, which
# wedges the whole browser rather than degrading it.
RECYCLE_CLOSE_SECONDS = 60.0
RECYCLE_START_SECONDS = 120.0
# A due recycle waits for in-flight pages to release for as long as the longest
# page_timeout this browser has admitted, within these bounds, then restarts
# anyway. A page that never released held admission closed for 50 minutes on a
# production replica, failing every request on that browser after 235s.
RECYCLE_DRAIN_MIN_SECONDS = PAGE_TIMEOUT / 1000
RECYCLE_DRAIN_MAX_SECONDS = 5 * RECYCLE_DRAIN_MIN_SECONDS
# Stopping the driver transport is the last resort for a wedged close; its exit
# handler ends the whole Chromium process group. Capped because it can wedge too.
DRIVER_STOP_SECONDS = 5.0
# The whole worst-case legitimate recycle: a close that runs its cap, one
# absorbed cancellation inside it, driver-stop fallback, a launch and its
# bounded failure rollback, and margin.
RECYCLE_WAIT_SECONDS = (
    2 * RECYCLE_CLOSE_SECONDS
    + CANCELLATION_GRACE_SECONDS
    + 2 * DRIVER_STOP_SECONDS
    + RECYCLE_START_SECONDS
    + 30.0
)
# Discarding one page must not outlast Playwright's own close, and must never
# hold the request that is already rolling its allocation back.
PAGE_CLOSE_SECONDS = 30.0
# Window during which _get_page_by_target_id keeps polling Playwright for the
# page identified by target_id. Targets created via raw CDP commands (as a
# cloud browser service does before handing off context_id + target_id) can
# take a moment to surface in context.pages, so a short poll is required
# before giving up and letting get_page create a fresh page. Bounded so a
# stale/typo target_id surfaces as a missing page (None) rather than silently
# attaching to an arbitrary tab.
TARGET_ID_DISCOVERY_SECONDS = 2.0

# Playwright 1.64.1 / Patchright 1.64.2 bundled-driver defaults. Chromium uses the
# last --disable-features switch, so appending ours alone drops these defaults.
PLAYWRIGHT_DISABLED_FEATURES = (
    "AvoidUnnecessaryBeforeUnloadCheckSync", "DestroyProfileOnBrowserClose",
    "DialMediaRouteProvider", "GlobalMediaControls", "HttpsUpgrades", "LensOverlay",
    "MediaRouter", "PaintHolding", "ThirdPartyStoragePartitioning",
    "BlockOriginHeaderModificationOnRedirect", "AvoidCorsURLLoaderRestartOnRedirect",
    "Translate", "AutoDeElevate", "OptimizationHints", "NetworkTimeServiceQuerying",
    "AimEnabled", "msForceBrowserSignIn", "msEdgeUpdateLaunchServicesPreferredVersion",
)
PATCHRIGHT_DISABLED_FEATURES = PLAYWRIGHT_DISABLED_FEATURES


def merge_headers(base: Dict[str, str], overrides: Dict[str, str]) -> Dict[str, str]:
    """Return ``base`` with ``overrides`` applied by case-insensitive name.

    HTTP header names ignore case, but a dict does not: merging
    ``{"user-agent": ...}`` over ``{"User-Agent": ...}`` keeps both, and the
    browser then picks one of them regardless of which was meant to win.
    """
    merged = dict(base)
    for name, value in overrides.items():
        for existing in [key for key in merged if key.lower() == name.lower()]:
            del merged[existing]
        merged[name] = value
    return merged


def configured_user_agent(config) -> str:
    """The agent a fresh context sends when the crawl sets none of its own:
    a configured ``User-Agent`` header in any casing, else ``user_agent``.
    Of several casings the last wins, as it does in ``merge_headers``."""
    agent = config.user_agent
    for name, value in config.headers.items():
        if name.lower() == "user-agent":
            agent = value
    return agent


def _merge_disabled_features(args, defaults=()):
    """Keep one effective feature switch, preserving caller additions."""
    features = list(defaults)
    result = []
    for arg in args:
        if arg.startswith("--disable-features="):
            features.extend(arg.split("=", 1)[1].split(","))
        elif arg != "--disable-ipc-flooding-protection":
            result.append(arg)
    if features:
        result.append("--disable-features=" + ",".join(dict.fromkeys(features)))
    return list(dict.fromkeys(result))


def _chromium_launch_options(args, use_undetected=False):
    defaults = (
        PATCHRIGHT_DISABLED_FEATURES if use_undetected
        else PLAYWRIGHT_DISABLED_FEATURES
    )
    args = _merge_disabled_features(args, defaults)
    default_features = "--disable-features=" + ",".join(defaults)
    ignore_default_args = ["--disable-ipc-flooding-protection"]
    if default_features in args:
        # ignore_default_args also filters user arguments. If our merged switch
        # is identical, let the driver supply it instead of filtering both out.
        args.remove(default_features)
    else:
        ignore_default_args.insert(0, default_features)
    return {
        "args": args,
        "ignore_default_args": ignore_default_args,
    }


BROWSER_DISABLE_OPTIONS = [
    "--disable-background-networking",
    "--disable-background-timer-throttling",
    "--disable-backgrounding-occluded-windows",
    "--disable-breakpad",
    "--disable-client-side-phishing-detection",
    "--disable-component-extensions-with-background-pages",
    "--disable-default-apps",
    "--disable-extensions",
    "--disable-features=TranslateUI",
    "--disable-hang-monitor",
    "--disable-popup-blocking",
    "--disable-prompt-on-repost",
    "--disable-sync",
    "--force-color-profile=srgb",
    "--metrics-recording-only",
    "--no-first-run",
    "--password-store=basic",
    "--use-mock-keychain",
]


class ManagedBrowser:
    """
    Manages the browser process and context. This class allows to connect to the browser using CDP protocol.

    Attributes:
        browser_type (str): The type of browser to launch. Supported values: "chromium", "firefox", "webkit".
                            Default: "chromium".
        user_data_dir (str or None): Path to a user data directory for persistent sessions. If None, a
                                     temporary directory may be used. Default: None.
        headless (bool): Whether to run the browser in headless mode (no visible GUI).
                         Default: True.
        browser_process (subprocess.Popen): The process object for the browser.
        temp_dir (str): Temporary directory for user data if not provided.
        debugging_port (int): Port for debugging the browser.
        host (str): Host for debugging the browser.

        Methods:
            start(): Starts the browser process and returns the CDP endpoint URL.
            _get_browser_path(): Returns the browser executable path based on OS and browser type.
            _get_browser_args(): Returns browser-specific command line arguments.
            _get_user_data_dir(): Returns the user data directory path.
            _cleanup(): Terminates the browser process and removes the temporary directory.
            create_profile(): Static method to create a user profile by launching a browser for user interaction.
    """
    
    @staticmethod
    def build_browser_flags(config: BrowserConfig) -> List[str]:
        """Common CLI flags for launching Chromium"""
        flags = [
            "--disable-dev-shm-usage",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-infobars",
            "--window-position=0,0",
            "--disable-blink-features=AutomationControlled",
            "--window-position=400,0",
            "--disable-renderer-backgrounding",
            "--force-color-profile=srgb",
            "--mute-audio",
            "--disable-background-timer-throttling",
            # Memory-saving flags: disable unused Chrome features
            "--disable-features=OptimizationHints,MediaRouter,DialMediaRouteProvider",
            "--disable-component-update",
            "--disable-domain-reliability",
        ]
        if config.ignore_https_errors:
            flags.extend([
                "--ignore-certificate-errors",
                "--ignore-certificate-errors-spki-list",
            ])
        # --no-sandbox is an operator policy, supplied explicitly through
        # BrowserConfig.extra_args when the runtime cannot use Chromium's sandbox.
        # GPU flags disable WebGL which anti-bot sensors detect as headless.
        # Keep WebGL working (via SwiftShader) when stealth mode is active.
        if not config.enable_stealth:
            flags.extend([
                "--disable-gpu",
                "--disable-gpu-compositing",
                "--disable-software-rasterizer",
            ])
        if config.memory_saving_mode:
            flags.extend([
                "--aggressive-cache-discard",
                '--js-flags=--max-old-space-size=512',
            ])
        if config.light_mode:
            flags.extend(BROWSER_DISABLE_OPTIONS)
        if config.text_mode:
            flags.extend([
                "--blink-settings=imagesEnabled=false",
                "--disable-remote-fonts",
                "--disable-images",
                "--disable-javascript",
                "--disable-software-rasterizer",
                "--disable-dev-shm-usage",
            ])
        # proxy support — only pass server URL, never credentials.
        # Chromium's --proxy-server flag silently ignores inline user:pass@.
        # Auth credentials are handled at the Playwright context level instead.
        if config.proxy:
            flags.append(f"--proxy-server={config.proxy}")
        elif config.proxy_config:
            flags.append(f"--proxy-server={config.proxy_config.server}")
        # A browser crawl4ai launches itself gets no driver defaults, so carry
        # them here; Chromium honors only the last --disable-features switch.
        return _merge_disabled_features(flags, PLAYWRIGHT_DISABLED_FEATURES)

    browser_type: str
    user_data_dir: str
    headless: bool
    browser_process: subprocess.Popen
    temp_dir: str
    debugging_port: int
    host: str

    def __init__(
        self,
        browser_type: str = "chromium",
        user_data_dir: Optional[str] = None,
        headless: bool = False,
        logger=None,
        host: str = "localhost",
        debugging_port: int = 9222,
        cdp_url: Optional[str] = None, 
        browser_config: Optional[BrowserConfig] = None,
    ):
        """
        Initialize the ManagedBrowser instance.

        Args:
            browser_type (str): The type of browser to launch. Supported values: "chromium", "firefox", "webkit".
                                Default: "chromium".
            user_data_dir (str or None): Path to a user data directory for persistent sessions. If None, a
                                         temporary directory may be used. Default: None.
            headless (bool): Whether to run the browser in headless mode (no visible GUI).
                             Default: True.
            logger (logging.Logger): Logger instance for logging messages. Default: None.
            host (str): Host for debugging the browser. Default: "localhost".
            debugging_port (int): Port for debugging the browser. Default: 9222.
            cdp_url (str or None): CDP URL to connect to the browser. Default: None.
            browser_config (BrowserConfig): Configuration object containing all browser settings. Default: None.
        """
        self.browser_type = browser_config.browser_type
        self.user_data_dir = browser_config.user_data_dir
        self.headless = browser_config.headless
        self.browser_process = None
        self.temp_dir = None
        self.debugging_port = browser_config.debugging_port
        self.host = browser_config.host
        self.logger = logger
        self.shutting_down = False
        self.cdp_url = browser_config.cdp_url
        self.browser_config = browser_config

    async def start(self) -> str:
        """
        Starts the browser process or returns CDP endpoint URL.
        If cdp_url is provided, returns it directly.
        If user_data_dir is not provided for local browser, creates a temporary directory.
        
        Returns:
            str: CDP endpoint URL
        """
        # If CDP URL provided, just return it
        if self.cdp_url:
            return self.cdp_url

        # Create temp dir if needed
        if not self.user_data_dir:
            self.temp_dir = tempfile.mkdtemp(prefix="browser-profile-")
            self.user_data_dir = self.temp_dir

        # Get browser path and args based on OS and browser type
        # browser_path = self._get_browser_path()
        args = await self._get_browser_args()
        
        if self.browser_config.extra_args:
            args.extend(self.browser_config.extra_args)
        if self.browser_type == "chromium":
            args = _merge_disabled_features(args)
            

        # ── make sure no old Chromium instance is owning the same port/profile ──
        try:
            if sys.platform == "win32":
                if psutil is None:
                    raise RuntimeError("psutil not available, cannot clean old browser")
                for p in psutil.process_iter(["pid", "name", "cmdline"]):
                    cl = " ".join(p.info.get("cmdline") or [])
                    if (
                        f"--remote-debugging-port={self.debugging_port}" in cl
                        and f"--user-data-dir={self.user_data_dir}" in cl
                    ):
                        p.kill()
                        p.wait(timeout=5)
            else:  # macOS / Linux
                # kill any process listening on the same debugging port
                try:
                    pids = (
                        subprocess.check_output(
                            shlex.split(f"lsof -t -i:{self.debugging_port}"),
                            stderr=subprocess.DEVNULL,
                        )
                        .decode()
                        .strip()
                        .splitlines()
                    )
                except (FileNotFoundError, subprocess.CalledProcessError):
                    pids = []
                for pid in pids:
                    try:
                        os.kill(int(pid), signal.SIGTERM)
                    except ProcessLookupError:
                        pass

                # remove Chromium singleton locks, or new launch exits with
                # “Opening in existing browser session.”
                for f in ("SingletonLock", "SingletonSocket", "SingletonCookie"):
                    fp = os.path.join(self.user_data_dir, f)
                    if os.path.exists(fp):
                        os.remove(fp)
        except Exception as _e:
            # non-fatal — we'll try to start anyway, but log what happened
            self.logger.warning(f"pre-launch cleanup failed: {_e}", tag="BROWSER")            
            

        # Start browser process
        try:
            # Use DETACHED_PROCESS flag on Windows to fully detach the process
            # On Unix, we'll use preexec_fn=os.setpgrp to start the process in a new process group
            if sys.platform == "win32":
                self.browser_process = subprocess.Popen(
                    args, 
                    stdout=subprocess.PIPE, 
                    stderr=subprocess.PIPE,
                    creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                )
            else:
                self.browser_process = subprocess.Popen(
                    args, 
                    stdout=subprocess.PIPE, 
                    stderr=subprocess.PIPE,
                    preexec_fn=os.setpgrp  # Start in a new process group
                )
                
            # If verbose is True print args used to run the process
            if self.logger and self.browser_config.verbose:
                self.logger.debug(
                    f"Starting browser with args: {' '.join(args)}",
                    tag="BROWSER"
                )    
                
            # We'll monitor for a short time to make sure it starts properly, but won't keep monitoring
            await asyncio.sleep(0.5)  # Give browser time to start
            await self._initial_startup_check()
            await asyncio.sleep(2)  # Give browser time to start
            return f"http://{self.host}:{self.debugging_port}"
        except Exception as e:
            await self.cleanup()
            raise Exception(f"Failed to start browser: {e}")

    async def _initial_startup_check(self):
        """
        Perform a quick check to make sure the browser started successfully.
        This only runs once at startup rather than continuously monitoring.
        """
        if not self.browser_process:
            return
            
        # Check that process started without immediate termination
        await asyncio.sleep(0.5)
        if self.browser_process.poll() is not None:
            # Process already terminated
            stdout, stderr = b"", b""
            try:
                stdout, stderr = self.browser_process.communicate(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
                
            self.logger.error(
                message="Browser process terminated during startup | Code: {code} | STDOUT: {stdout} | STDERR: {stderr}",
                tag="ERROR",
                params={
                    "code": self.browser_process.returncode,
                    "stdout": stdout.decode() if stdout else "",
                    "stderr": stderr.decode() if stderr else "",
                },
            )
    
    async def _get_browser_path(self) -> str:
        browser_path = await get_chromium_path(self.browser_type)
        return browser_path

    async def _get_browser_args(self) -> List[str]:
        """Returns full CLI args for launching the browser"""
        base = [await self._get_browser_path()]
        if self.browser_type == "chromium":
            flags = [
                f"--remote-debugging-port={self.debugging_port}",
                f"--user-data-dir={self.user_data_dir}",
            ]
            if self.headless:
                flags.append("--headless=new")
            # Add viewport flag if specified in config
            if self.browser_config.viewport_height and self.browser_config.viewport_width:
                flags.append(f"--window-size={self.browser_config.viewport_width},{self.browser_config.viewport_height}")
            # merge common launch flags
            flags.extend(self.build_browser_flags(self.browser_config))
        elif self.browser_type == "firefox":
            flags = [
                "--remote-debugging-port",
                str(self.debugging_port),
                "--profile",
                self.user_data_dir,
            ]
            if self.headless:
                flags.append("--headless")
        else:
            raise NotImplementedError(f"Browser type {self.browser_type} not supported")
        return base + flags

    async def cleanup(self):
        """Cleanup browser process and temporary directory"""
        # Set shutting_down flag BEFORE any termination actions
        self.shutting_down = True

        if self.browser_process:
            try:
                # For builtin browsers that should persist, we should check if it's a detached process
                # Only terminate if we have proper control over the process
                if not self.browser_process.poll():
                    # Process is still running
                    self.browser_process.terminate()
                    # Wait for process to end gracefully
                    for _ in range(10):  # 10 attempts, 100ms each
                        if self.browser_process.poll() is not None:
                            break
                        await asyncio.sleep(0.1)

                    # Force kill if still running
                    if self.browser_process.poll() is None:
                        if sys.platform == "win32":
                            # On Windows, use taskkill /T to kill the entire process tree
                            try:
                                subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.browser_process.pid)])
                            except Exception:
                                self.browser_process.kill()
                        else:
                            # On Unix, kill entire process group to reap child processes
                            try:
                                os.killpg(os.getpgid(self.browser_process.pid), signal.SIGKILL)
                            except (ProcessLookupError, OSError):
                                pass
                        await asyncio.sleep(0.1)  # Brief wait for kill to take effect

            except Exception as e:
                self.logger.error(
                    message="Error terminating browser: {error}",
                    tag="ERROR", 
                    params={"error": str(e)},
                )

        if self.temp_dir and os.path.exists(self.temp_dir):
            try:
                shutil.rmtree(self.temp_dir)
            except Exception as e:
                self.logger.error(
                    message="Error removing temporary directory: {error}",
                    tag="ERROR",
                    params={"error": str(e)},
                )
                
    # These methods have been moved to BrowserProfiler class
    @staticmethod
    async def create_profile(browser_config=None, profile_name=None, logger=None):
        """
        This method has been moved to the BrowserProfiler class.
        
        Creates a browser profile by launching a browser for interactive user setup
        and waits until the user closes it. The profile is stored in a directory that
        can be used later with BrowserConfig.user_data_dir.
        
        Please use BrowserProfiler.create_profile() instead.
        
        Example:
            ```python
            from crawl4ai.browser_profiler import BrowserProfiler
            
            profiler = BrowserProfiler()
            profile_path = await profiler.create_profile(profile_name="my-login-profile")
            ```
        """
        from .browser_profiler import BrowserProfiler
        
        # Create a BrowserProfiler instance and delegate to it
        profiler = BrowserProfiler(logger=logger)
        return await profiler.create_profile(profile_name=profile_name, browser_config=browser_config)
    
    @staticmethod
    def list_profiles():
        """
        This method has been moved to the BrowserProfiler class.
        
        Lists all available browser profiles in the Crawl4AI profiles directory.
        
        Please use BrowserProfiler.list_profiles() instead.
        
        Example:
            ```python
            from crawl4ai.browser_profiler import BrowserProfiler
            
            profiler = BrowserProfiler()
            profiles = profiler.list_profiles()
            ```
        """
        from .browser_profiler import BrowserProfiler
        
        # Create a BrowserProfiler instance and delegate to it
        profiler = BrowserProfiler()
        return profiler.list_profiles()
        
    @staticmethod
    def delete_profile(profile_name_or_path):
        """
        This method has been moved to the BrowserProfiler class.
        
        Delete a browser profile by name or path.
        
        Please use BrowserProfiler.delete_profile() instead.
        
        Example:
            ```python
            from crawl4ai.browser_profiler import BrowserProfiler
            
            profiler = BrowserProfiler()
            success = profiler.delete_profile("my-profile")
            ```
        """
        from .browser_profiler import BrowserProfiler
        
        # Create a BrowserProfiler instance and delegate to it
        profiler = BrowserProfiler()
        return profiler.delete_profile(profile_name_or_path)


async def clone_runtime_state(
    src: BrowserContext,
    dst: BrowserContext,
    crawlerRunConfig: CrawlerRunConfig | None = None,
    browserConfig: BrowserConfig | None = None,
    page=None,
) -> None:
    """
    Bring everything that *can* be changed at runtime from `src` → `dst`.

    1. Cookies
    2. localStorage (and sessionStorage, same API)
    3. Extra headers, permissions, geolocation if supplied in configs

    When ``dst`` is a context shared across concurrent crawls (the managed/CDP
    ``default_context``), the caller MUST pass the page it created for *this*
    crawl via ``page=``. Selecting a destination page from ``dst.pages`` here
    would race with other crawls appending their own pages to the same shared
    context and could navigate another crawl's in-flight page to the storage
    origin. The ``page`` parameter keeps the clone pinned to the caller's page
    and is only used for the localStorage injection path; the cookie copy is
    context-wide and unaffected.
    """

    # ── 1. cookies ────────────────────────────────────────────────────────────
    cookies = await src.cookies()
    if cookies:
        await dst.add_cookies(cookies)

    # ── 2. localStorage / sessionStorage ──────────────────────────────────────
    # ``page`` is rebound per-origin below only when the caller did not supply
    # one, so each crawl's clone drives exactly its own page on the shared
    # context rather than whichever page happens to be ``dst.pages[0]``.
    state = await src.storage_state()
    for origin in state.get("origins", []):
        url = origin["origin"]
        kvs = origin.get("localStorage", [])
        if not kvs:
            continue

        if page is None:
            page = dst.pages[0] if dst.pages else await dst.new_page()
        await page.goto(url, wait_until="domcontentloaded")
        for item in kvs:
            await page.evaluate(
                "({name, value}) => localStorage.setItem(name, value)",
                item,
            )

    # ── 3. runtime-mutable extras from configs ────────────────────────────────
    # headers
    if browserConfig and browserConfig.headers:
        await dst.set_extra_http_headers(browserConfig.headers)

    # geolocation
    if crawlerRunConfig and crawlerRunConfig.geolocation:
        await dst.grant_permissions(["geolocation"])
        await dst.set_geolocation(
            {
                "latitude": crawlerRunConfig.geolocation.latitude,
                "longitude": crawlerRunConfig.geolocation.longitude,
                "accuracy": crawlerRunConfig.geolocation.accuracy,
            }
        )
        
    return dst



class _CDPConnectionLoopState(type):
    """Exposes the running event loop's cache as ``_CDPConnectionCache._cache``."""

    @property
    def _cache(cls) -> Dict[str, Tuple]:
        return cls._loop_state()[0]


class _CDPConnectionCache(metaclass=_CDPConnectionLoopState):
    """
    Class-level cache for Playwright + CDP browser connections.

    When enabled via BrowserConfig(cache_cdp_connection=True), multiple
    BrowserManager instances connecting to the same cdp_url will share
    a single Playwright subprocess and CDP WebSocket. Reference-counted;
    the connection is closed when the last user releases it.

    A Playwright driver is bound to the event loop that started it, so entries
    and their lock belong to one loop: cdp_url -> (playwright, browser, ref_count).
    """

    _states: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()

    @classmethod
    def _loop_state(cls) -> Tuple[Dict[str, Tuple], asyncio.Lock]:
        loop = asyncio.get_running_loop()
        state = cls._states.get(loop)
        if state is None:
            state = cls._states[loop] = ({}, asyncio.Lock())
        return state

    @classmethod
    def _get_lock(cls) -> asyncio.Lock:
        return cls._loop_state()[1]

    @classmethod
    async def acquire(cls, cdp_url: str, use_undetected: bool = False):
        """Get or create a cached (playwright, browser) for this cdp_url."""
        async with cls._get_lock():
            if cdp_url in cls._cache:
                pw, browser, count = cls._cache[cdp_url]
                if browser.is_connected():
                    cls._cache[cdp_url] = (pw, browser, count + 1)
                    return pw, browser
                # Stale connection — clean up and fall through to create new
                try:
                    await pw.stop()
                except Exception:
                    pass
                del cls._cache[cdp_url]

            # Create new connection
            if use_undetected:
                from patchright.async_api import async_playwright
            else:
                from playwright.async_api import async_playwright
            pw = await async_playwright().start()
            try:
                browser = await pw.chromium.connect_over_cdp(cdp_url)
            except BaseException:
                # Stop the driver we just started so a failed connect doesn't leak it
                try:
                    await pw.stop()
                except BaseException:
                    pass
                raise
            cls._cache[cdp_url] = (pw, browser, 1)
            return pw, browser

    @classmethod
    async def release(cls, cdp_url: str, browser):
        """Decrement ref count; close connection when last user releases.

        ``browser`` is the one the caller acquired: if acquire() already
        replaced it as stale, the cached entry belongs to newer users and must
        not be touched (acquire() stopped the stale driver already).
        """
        async with cls._get_lock():
            if cdp_url not in cls._cache:
                return
            pw, cached, count = cls._cache[cdp_url]
            if cached is not browser:
                return
            if count <= 1:
                try:
                    await browser.close()
                except Exception:
                    pass
                try:
                    await pw.stop()
                except Exception:
                    pass
                del cls._cache[cdp_url]
            else:
                cls._cache[cdp_url] = (pw, browser, count - 1)

    @classmethod
    async def close_all(cls):
        """Force-close all cached connections. Call on application shutdown."""
        async with cls._get_lock():
            for cdp_url in list(cls._cache.keys()):
                pw, browser, _ = cls._cache[cdp_url]
                try:
                    await browser.close()
                except Exception:
                    pass
                try:
                    await pw.stop()
                except Exception:
                    pass
            cls._cache.clear()


class BrowserManager:
    """
    Manages the browser instance and context.

    Attributes:
        config (BrowserConfig): Configuration object containing all browser settings
        logger: Logger instance for recording events and errors
        browser (Browser): The browser instance
        default_context (BrowserContext): The default browser context
        managed_browser (ManagedBrowser): The managed browser instance
        playwright (Playwright): The Playwright instance
        sessions (dict): Dictionary to store session information
        session_ttl (int): Session timeout in seconds
    """

    # Class-level tracking of pages in use, keyed by browser endpoint (CDP URL or instance id)
    # This ensures multiple BrowserManager instances connecting to the same browser
    # share the same page tracking, preventing race conditions.
    _global_pages_in_use: dict = {}  # endpoint_key -> set of pages
    _global_pages_lock: Optional[asyncio.Lock] = None  # lazy-init to avoid event loop issues
    _global_pages_lock_loop: Optional[asyncio.AbstractEventLoop] = None

    @classmethod
    def _get_global_lock(cls) -> asyncio.Lock:
        """Get or create the global pages lock (lazy initialization for async context).

        Recreate the lock when the running event loop changes, so the class-level
        lock stays valid across separate ``asyncio.run`` calls (each of which makes
        a fresh, independent loop). Mirrors ``_CDPConnectionCache._get_lock``.
        """
        loop = asyncio.get_running_loop()
        if cls._global_pages_lock is None or cls._global_pages_lock_loop is not loop:
            cls._global_pages_lock = asyncio.Lock()
            cls._global_pages_lock_loop = loop
        return cls._global_pages_lock

    def __init__(self, browser_config: BrowserConfig, logger=None, use_undetected: bool = False):
        """
        Initialize the BrowserManager with a browser configuration.

        Args:
            browser_config (BrowserConfig): Configuration object containing all browser settings
            logger: Logger instance for recording events and errors
            use_undetected (bool): Whether to use undetected browser (Patchright)
        """
        self.config: BrowserConfig = browser_config
        self.logger = logger
        self.use_undetected = use_undetected

        # Browser state
        self.browser = None
        self.default_context = None
        self.managed_browser = None
        self.playwright = None
        self._using_cached_cdp = False
        # Serializes this manager's shared-connection release so overlapping
        # closes and a start rollback give back its one reference once.
        self._cdp_release_lock = asyncio.Lock()
        self._launched_persistent = False  # True when using launch_persistent_context
        # True when self.default_context was created by this manager via
        # create_browser_context() (rather than reused from connect_over_cdp's
        # contexts[0]). Such contexts must be explicitly closed in close() --
        # connect_over_cdp's default context cannot be closed, and cached CDP
        # connections share a browser whose contexts would leak otherwise.
        self._default_context_owned = False

        # Session management
        self.sessions = {}
        self._session_locks = weakref.WeakValueDictionary()
        self.session_ttl = 1800  # 30 minutes

        # Contexts belong to individual allocations, retained only by sessions.
        self.contexts_by_config = {}
        self._contexts_lock = asyncio.Lock()

        # Allocation lifecycle tracking; a unique key prevents cross-crawl reuse.
        self._context_refcounts = {}    # sig -> int  (active crawls using this context)
        self._context_last_used = {}    # sig -> float (monotonic timestamp for LRU)
        self._page_to_sig = {}          # page -> sig  (for decrement lookup on release)
        self._max_contexts = 20         # LRU eviction threshold

        # Serialize context.new_page() across concurrent tasks to avoid races
        # when using a shared persistent context (context.pages may be empty
        # for all racers). Prevents 'Target page/context closed' errors.
        self._page_lock = asyncio.Lock()

        # Browser endpoint key for global page tracking (set after browser starts).
        # Keep this manager's contribution separately: CDP endpoint keys are shared
        # by managers, but a manager must only remove pages it marked itself.
        self._browser_endpoint_key: Optional[str] = None
        self._owned_pages_in_use = {}
        # Allocations abandoned past their cancellation grace, held only so the
        # event loop keeps a reference until they land and clean up after
        # themselves. Deliberately not in _background_tasks; close() drains those.
        self._abandoned_tasks = set()

        # Recycling is a drain barrier, not a context-signature rotation.  A
        # token is issued before allocation and remains live until its page is
        # released (or its session is killed), so a threshold cannot race a
        # partially-created page.
        self._pages_served = 0
        self.consecutive_failures = 0
        # Unclaimed watchdog kills for this owned browser.
        self.renderer_kills: deque[RendererKill] = deque(maxlen=12)
        # Recent CDP Target.targetCrashed events observed on this browser.
        self.target_crashes: deque[TargetCrashEvent] = deque(maxlen=16)
        self.renderer_crash_count: int = 0
        self.unexpected_renderer_crash_count: int = 0
        self.fatal_crash_error_code: Optional[int] = None
        self.last_renderer_rss_bytes: Optional[int] = None
        self._target_crash_session = None
        self._target_crash_listener = None
        self._recycle_due = False
        self._recycling = False
        self._closing = False
        self._recycle_lock = asyncio.Lock()
        self._recycle_done = asyncio.Event()
        self._recycle_done.set()
        self._active_acquisitions = set()
        self._page_to_admission = {}
        self._recycle_task = None
        self._drain_deadline = None
        self._drain_seconds = RECYCLE_DRAIN_MIN_SECONDS
        self._background_tasks = set()
        self.pool_recycle_requested = False
        self.pool_recycle_reason = None
        self._pool_recycle_task = None
        self._pool_recycle_pending = False
        self.browser_pid = None
        self._explicit_pages = {}  # context -> pages created by this manager
        self._pending_page_creations = {}  # context -> allocation tasks
        self._page_guard_handlers = {}

        # Stealth adapter for stealth mode
        self._stealth_adapter = None
        if self.config.enable_stealth and not self.use_undetected:
            from .browser_adapter import StealthAdapter
            self._stealth_adapter = StealthAdapter()

        # Initialize ManagedBrowser if needed.
        if self.config.use_managed_browser:
            self.managed_browser = self._new_managed_browser()

    def _new_managed_browser(self):
        """Build the owned CDP process wrapper for an initial start or restart."""
        return ManagedBrowser(
            browser_type=self.config.browser_type,
            user_data_dir=self.config.user_data_dir,
            headless=self.config.headless,
            logger=self.logger,
            debugging_port=self.config.debugging_port,
            cdp_url=self.config.cdp_url,
            browser_config=self.config,
        )

    def _owns_browser_process(self) -> bool:
        """An explicit CDP endpoint is owned by somebody else."""
        return not self.config.cdp_url

    @property
    def tearing_down(self) -> bool:
        """The pool or this manager is deliberately closing or recycling the browser."""
        return bool(
            self._closing
            or self._recycling
            or (self._recycle_due and not self._recycle_done.is_set())
            or self.pool_recycle_requested
            or self._pool_recycle_pending
        )

    def attribute_renderer_kill(
        self, crashed_at: float, window: float, *, browser_pid: Optional[int] = None,
    ) -> Optional[RendererKill]:
        """Claim one matching watchdog kill for a page's terminal crash."""
        if browser_pid is None:
            return None
        candidates = [
            kill for kill in self.renderer_kills
            if 0 <= crashed_at - kill.killed_at <= window
            and kill.browser_pid == browser_pid
        ]
        # ponytail: an orphaned kill or unrelated same-browser crash inside the
        # two-second window can still misattribute a crash. Upgrade to exact
        # attribution if CDP exposes a target-to-renderer PID mapping.
        # Ambiguous kills stay faults, and a kill can explain only one crash.
        if len(candidates) != 1:
            return None
        kill = candidates[0]
        # Keep browser-wide watchdog kills visible so every in-flight page reports the limit.
        if kill.renderer_pid != kill.browser_pid:
            self.renderer_kills.remove(kill)
        return kill

    def active_browser_kill(
        self,
        browser_pid: Optional[int],
        *,
        now: Optional[float] = None,
        window: float = 120.0,
    ) -> Optional[RendererKill]:
        """Return a recent browser-wide watchdog kill for ``browser_pid``."""
        if browser_pid is None:
            return None
        current = time.monotonic() if now is None else now
        for kill in reversed(self.renderer_kills):
            if (
                kill.browser_pid == browser_pid
                and kill.renderer_pid == browser_pid
                and 0 <= current - kill.killed_at <= window
            ):
                return kill
        return None

    def record_target_crash(
        self,
        params: object,
        *,
        observed_at: Optional[float] = None,
        browser_pid: Optional[int] = None,
    ) -> Optional[TargetCrashEvent]:
        """Record one browser-level CDP ``Target.targetCrashed`` event."""
        event = parse_target_crash_event(
            params,
            observed_at=observed_at,
            browser_pid=self.browser_pid if browser_pid is None else browser_pid,
        )
        if event is not None:
            self.target_crashes.append(event)
            if event.error_code in _SIGTRAP_ERROR_CODES:
                self.fatal_crash_error_code = event.error_code
        return event

    def matching_target_crashes(
        self,
        crashed_at: float,
        window: float,
        *,
        target_id: Optional[str] = None,
        browser_pid: Optional[int] = None,
    ) -> List[TargetCrashEvent]:
        """Return unclaimed ``TargetCrashEvent`` candidates near ``crashed_at``."""
        pid = _coerce_optional_int(browser_pid)
        clean_target_id = _sanitize_telemetry_token(target_id)
        candidates = [
            event for event in self.target_crashes
            if abs(crashed_at - event.observed_at) <= window
            and (pid is None or event.browser_pid is None or event.browser_pid == pid)
        ]
        if clean_target_id is not None:
            exact = [event for event in candidates if event.target_id == clean_target_id]
            if exact:
                return exact
        return candidates

    def attribute_target_crash(
        self,
        crashed_at: float,
        window: float,
        *,
        target_id: Optional[str] = None,
        browser_pid: Optional[int] = None,
    ) -> Optional[TargetCrashEvent]:
        """Claim one matching CDP target crash event, avoiding ambiguous misattribution."""
        candidates = self.matching_target_crashes(
            crashed_at, window, target_id=target_id, browser_pid=browser_pid,
        )
        if len(candidates) != 1:
            return None
        event = candidates[0]
        try:
            self.target_crashes.remove(event)
        except ValueError:
            pass
        return event

    async def _detach_target_crash_session(self) -> None:
        """Remove listener and detach the browser-level crash telemetry CDP session."""
        session = self._target_crash_session
        listener = self._target_crash_listener
        self._target_crash_session = None
        self._target_crash_listener = None
        if session is None:
            return
        try:
            if listener is not None:
                remove_fn = getattr(session, "remove_listener", None)
                if callable(remove_fn) and not inspect.iscoroutinefunction(remove_fn):
                    remove_fn("Target.targetCrashed", listener)
        except Exception:
            pass
        detach = getattr(session, "detach", None)
        if callable(detach):
            try:
                await asyncio.wait_for(detach(), DRIVER_STOP_SECONDS)
            except Exception:
                pass

    async def _attach_target_crash_monitor(self) -> None:
        """Subscribe once per browser instance to CDP ``Target.targetCrashed`` events."""
        await self._detach_target_crash_session()
        if self.config.browser_type != "chromium" or self.browser is None:
            return
        factory = getattr(self.browser, "new_browser_cdp_session", None)
        if not callable(factory):
            return
        session = None
        listener = None
        try:
            session = await asyncio.wait_for(factory(), DRIVER_STOP_SECONDS)
            on_fn = getattr(session, "on", None)
            if (
                not callable(on_fn)
                or inspect.iscoroutinefunction(on_fn)
                or not callable(getattr(session, "send", None))
            ):
                raise RuntimeError("CDP session does not support event subscription")
            browser_pid = self.browser_pid

            def on_target_crashed(params):
                try:
                    self.record_target_crash(params, browser_pid=browser_pid)
                except Exception:
                    pass

            listener = on_target_crashed
            on_fn("Target.targetCrashed", listener)
            await asyncio.wait_for(
                session.send("Target.setDiscoverTargets", {"discover": True}),
                DRIVER_STOP_SECONDS,
            )
            self._target_crash_session = session
            self._target_crash_listener = listener
        except BaseException as exc:
            if session is not None:
                try:
                    if listener is not None:
                        remove_fn = getattr(session, "remove_listener", None)
                        if callable(remove_fn) and not inspect.iscoroutinefunction(remove_fn):
                            remove_fn("Target.targetCrashed", listener)
                except Exception:
                    pass
                detach = getattr(session, "detach", None)
                if callable(detach) and not isinstance(exc, asyncio.CancelledError):
                    try:
                        await asyncio.wait_for(detach(), DRIVER_STOP_SECONDS)
                    except Exception:
                        pass
            if isinstance(exc, asyncio.CancelledError):
                raise

    def request_pool_recycle(self, reason: str) -> None:
        """Drain and restart an unhealthy browser.

        Closing it at once failed every other crawl still running on it (up to
        12), so it takes the same drain-then-restart path as a page-count
        recycle: admission closes, in-flight pages finish within the drain
        bound, then the browser restarts.
        """
        if (
            self._closing
            or self._recycling
            or self.pool_recycle_requested
            or self._pool_recycle_pending
        ):
            return
        self.pool_recycle_reason = reason
        self._pool_recycle_pending = True
        # This API is synchronous: close the barrier before its scheduled task
        # runs, including for retained sessions that otherwise bypass admission.
        self._recycle_done.clear()
        if self._pool_recycle_task is None or self._pool_recycle_task.done():
            self._pool_recycle_task = asyncio.get_running_loop().create_task(
                self._drain_recycle()
            )
            self._pool_recycle_task.add_done_callback(self._consume_recycle_result)

    async def _drain_recycle(self) -> None:
        async with self._recycle_lock:
            if self._closing or self._recycling:
                return
            self._recycle_due = True
            self._close_admission_if_recycle_due_locked()

    async def _attribute_browser_pid(self) -> None:
        self.browser_pid = None
        if not self._owns_browser_process():
            return
        process = getattr(self.managed_browser, "browser_process", None)
        if process is not None:
            self.browser_pid = process.pid
            return
        if self.config.browser_type != "chromium" or self.browser is None:
            return
        session = None

        async def query():
            nonlocal session
            session = await self.browser.new_browser_cdp_session()
            info = await session.send("SystemInfo.getProcessInfo")
            return next(
                (int(item["id"]) for item in info["processInfo"]
                 if item["type"] == "browser"),
                None,
            )

        try:
            self.browser_pid = await asyncio.wait_for(query(), DRIVER_STOP_SECONDS)
        except Exception:
            pass
        finally:
            if session is not None:
                try:
                    await asyncio.wait_for(session.detach(), DRIVER_STOP_SECONDS)
                except Exception:
                    pass

    async def _started_browser(self) -> None:
        """Publish a successful owned-browser start to the recycle barrier."""
        self.renderer_kills.clear()
        self.target_crashes.clear()
        self.renderer_crash_count = 0
        self.unexpected_renderer_crash_count = 0
        self.fatal_crash_error_code = None
        self.last_renderer_rss_bytes = None
        await self._attribute_browser_pid()
        await self._attach_target_crash_monitor()
        self.consecutive_failures = 0
        self.pool_recycle_requested = False
        async with self._recycle_lock:
            if not self._recycling:
                self._closing = False
                self._recycle_done.set()

    async def start(self):
        """
        Start the browser instance and set up the default context.

        How it works:
        1. Check if Playwright is already initialized.
        2. If not, initialize Playwright.
        3. If managed browser is used, start it and connect to the CDP endpoint.
        4. If managed browser is not used, launch the browser and set up the default context.

        Note: This method should be called in a separate task to avoid blocking the main event loop.
        """
        try:
            await self._start_impl()
        except BaseException:
            # Roll back partial startup (e.g. Playwright driver) since a failed __aenter__ never triggers __aexit__
            try:
                # A failed restart is already inside the recycle task. Its
                # rollback must not join the parent waiting for this start.
                await asyncio.wait_for(
                    self.close(_for_recycle=self._recycling), RECYCLE_CLOSE_SECONDS
                )
            except BaseException:
                pass
            if self._using_cached_cdp:
                # close() may fail before releasing our shared-cache reference.
                try:
                    await self._release_cached_cdp()
                except BaseException:
                    pass
                self._using_cached_cdp = False
                self.playwright = None
            elif self.playwright is not None:
                # A failed external-CDP startup still owns its local driver.
                try:
                    await asyncio.wait_for(self.playwright.stop(), DRIVER_STOP_SECONDS)
                except BaseException:
                    pass
                self.playwright = None
            self.browser = None
            raise

    async def _release_cached_cdp(self):
        """Give back this manager's one shared-connection reference, once."""
        async with self._cdp_release_lock:
            if not self._using_cached_cdp:
                return
            if self.browser is not None:
                await _CDPConnectionCache.release(self.config.cdp_url, self.browser)
            self._using_cached_cdp = False

    async def _start_impl(self):
        if self.playwright is not None:
            await self.close()

        # Use cached CDP connection if enabled and cdp_url is set
        if self.config.cache_cdp_connection and self.config.cdp_url:
            self.config.use_managed_browser = True
            self.playwright, self.browser = await _CDPConnectionCache.acquire(
                self.config.cdp_url, self.use_undetected
            )
            # Only after acquire() returns does this manager hold a reference.
            self._using_cached_cdp = True
        else:
            self._using_cached_cdp = False
            if self.use_undetected:
                from patchright.async_api import async_playwright
            else:
                from playwright.async_api import async_playwright

            # Initialize playwright
            self.playwright = await async_playwright().start()

        # ── Persistent context via Playwright's native API ──────────────
        # When use_persistent_context is set and we're not connecting to an
        # external CDP endpoint, use launch_persistent_context() instead of
        # subprocess + CDP.  This properly supports proxy authentication
        # (server + username + password) which the --proxy-server CLI flag
        # cannot handle.
        if (
            self.config.use_persistent_context
            and not self.config.cdp_url
            and not self._using_cached_cdp
        ):
            # Collect stealth / optimization CLI flags, excluding ones that
            # launch_persistent_context handles via keyword arguments.
            _skip_prefixes = (
                "--proxy-server",
                "--remote-debugging-port",
                "--user-data-dir",
                "--headless",
                "--window-size",
            )
            cli_args = [
                flag
                for flag in ManagedBrowser.build_browser_flags(self.config)
                if not flag.startswith(_skip_prefixes)
            ]
            if self.config.extra_args:
                cli_args.extend(self.config.extra_args)

            launch_kwargs = {
                "headless": self.config.headless,
                "args": list(dict.fromkeys(cli_args)),  # dedupe
                "chromium_sandbox": "--no-sandbox" not in cli_args,
                "viewport": {
                    "width": self.config.viewport_width,
                    "height": self.config.viewport_height,
                },
                "user_agent": self.config.user_agent or None,
                "ignore_https_errors": self.config.ignore_https_errors,
                "accept_downloads": self.config.accept_downloads,
                # See create_browser_context: a registered service worker keeps a
                # renderer alive after every page closes.
                "service_workers": "block",
            }

            if self.config.proxy_config:
                launch_kwargs["proxy"] = {
                    "server": self.config.proxy_config.server,
                    "username": self.config.proxy_config.username,
                    "password": self.config.proxy_config.password,
                }

            if self.config.storage_state:
                launch_kwargs["storage_state"] = self.config.storage_state

            user_data_dir = self.config.user_data_dir or tempfile.mkdtemp(
                prefix="crawl4ai-persistent-"
            )

            launch_kwargs.update(_chromium_launch_options(cli_args, self.use_undetected))
            self.default_context = (
                await self.playwright.chromium.launch_persistent_context(
                    user_data_dir, **launch_kwargs
                )
            )
            # New contexts belong to the same browser process; persistent
            # profile state must not leak into an unrelated crawl.
            self.browser = self.default_context.browser
            self._launched_persistent = True

            await self.setup_context(self.default_context)

            # Set the browser endpoint key for global page tracking
            self._browser_endpoint_key = self._compute_browser_endpoint_key()
            await self._started_browser()
            return

        if self.config.cdp_url or self.config.use_managed_browser:
            self.config.use_managed_browser = True

            if not self._using_cached_cdp:
                if not self.config.cdp_url and self.managed_browser is None:
                    self.managed_browser = self._new_managed_browser()
                cdp_url = await self.managed_browser.start() if not self.config.cdp_url else self.config.cdp_url

                # Add CDP endpoint verification before connecting
                if not await self._verify_cdp_ready(cdp_url):
                    raise Exception(f"CDP endpoint at {cdp_url} is not ready after startup")

                self.browser = await self.playwright.chromium.connect_over_cdp(cdp_url)

            contexts = self.browser.contexts

            # If browser_context_id is provided, we're using a pre-created context
            if self.config.browser_context_id:
                if self.logger:
                    self.logger.debug(
                        f"Using pre-existing browser context: {self.config.browser_context_id}",
                        tag="BROWSER"
                    )
                # When connecting to a pre-created context, it should be in contexts
                if contexts:
                    self.default_context = contexts[0]
                    self._default_context_owned = False
                    if self.logger:
                        self.logger.debug(
                            f"Found {len(contexts)} existing context(s), using first one",
                            tag="BROWSER"
                        )
                else:
                    # Context was created but not yet visible - wait a bit
                    await asyncio.sleep(0.2)
                    contexts = self.browser.contexts
                    if contexts:
                        self.default_context = contexts[0]
                        self._default_context_owned = False
                    else:
                        # Still no contexts - this shouldn't happen with pre-created context
                        if self.logger:
                            self.logger.warning(
                                "Pre-created context not found, creating new one",
                                tag="BROWSER"
                            )
                        self.default_context = await self.create_browser_context()
                        self._default_context_owned = True
            elif contexts:
                if self.config.proxy_config:
                    # Chromium's default context (contexts[0]) is launched with
                    # only --proxy-server=<server> (no credentials). Playwright
                    # cannot retrofit proxy credentials onto an already-created
                    # context, so create a new context carrying the full
                    # proxy_config (server + username + password) instead.
                    self.default_context = await self.create_browser_context()
                    self._default_context_owned = True
                else:
                    self.default_context = contexts[0]
                    self._default_context_owned = False
            else:
                self.default_context = await self.create_browser_context()
                self._default_context_owned = True
            await self.setup_context(self.default_context)
        else:
            browser_args = self._build_browser_args()

            # Launch appropriate browser type
            if self.config.browser_type == "firefox":
                self.browser = await self.playwright.firefox.launch(**browser_args)
            elif self.config.browser_type == "webkit":
                self.browser = await self.playwright.webkit.launch(**browser_args)
            else:
                self.browser = await self.playwright.chromium.launch(**browser_args)

            self.default_context = self.browser
            self._default_context_owned = False

        # Set the browser endpoint key for global page tracking
        self._browser_endpoint_key = self._compute_browser_endpoint_key()
        await self._started_browser()

    def _compute_browser_endpoint_key(self) -> str:
        """
        Compute a unique key identifying this browser connection.

        For CDP connections, uses the normalized CDP URL so all BrowserManager
        instances connecting to the same browser share page tracking.
        For standalone browsers, uses instance id since each is independent.

        Returns:
            str: Unique identifier for this browser connection
        """
        # For CDP connections, use the CDP URL as the key (normalized)
        if self.config.cdp_url:
            return self._normalize_cdp_url(self.config.cdp_url)

        # For managed browsers, use the CDP URL/port that was assigned
        if self.managed_browser:
            # Use debugging port as the key since it uniquely identifies the browser
            port = getattr(self.managed_browser, 'debugging_port', None)
            host = getattr(self.managed_browser, 'host', 'localhost')
            if port:
                return f"cdp:http://{host}:{port}"

        # For standalone browsers, use instance id (no sharing needed)
        return f"instance:{id(self)}"

    def _normalize_cdp_url(self, cdp_url: str) -> str:
        """
        Normalize a CDP URL to a canonical form for consistent tracking.

        Handles various formats:
        - http://localhost:9222
        - ws://localhost:9222/devtools/browser/xxx
        - http://localhost:9222?browser_id=xxx

        Returns:
            str: Normalized CDP key in format "cdp:http://host:port"
        """
        from urllib.parse import urlparse

        parsed = urlparse(cdp_url)
        host = parsed.hostname or 'localhost'
        port = parsed.port or 9222

        return f"cdp:http://{host}:{port}"

    def _get_pages_in_use(self) -> set:
        """Get the endpoint's shared in-use set while holding the global lock."""
        if self._browser_endpoint_key:
            return BrowserManager._global_pages_in_use.get(
                self._browser_endpoint_key, set()
            )
        return set()

    def _mark_page_in_use_locked(self, page) -> None:
        """Record a page in the shared endpoint set and this manager's share."""
        endpoint = self._browser_endpoint_key
        if not endpoint:
            return
        BrowserManager._global_pages_in_use.setdefault(endpoint, set()).add(page)
        self._owned_pages_in_use.setdefault(endpoint, set()).add(page)

    def _release_page_from_use_nowait(self, page) -> None:
        """Remove one page from this manager's ownership without awaiting."""
        for endpoint, owned_pages in list(self._owned_pages_in_use.items()):
            if page not in owned_pages:
                continue
            owned_pages.discard(page)
            pages = BrowserManager._global_pages_in_use.get(endpoint)
            if pages is not None:
                pages.discard(page)
                if not pages:
                    BrowserManager._global_pages_in_use.pop(endpoint, None)
            if not owned_pages:
                self._owned_pages_in_use.pop(endpoint, None)

    async def _release_page_from_use(self, page) -> None:
        """Release only this manager's contribution and prune empty endpoint keys."""
        async with BrowserManager._get_global_lock():
            self._release_page_from_use_nowait(page)

    async def _release_all_pages_from_use(self) -> None:
        """Remove this manager's residual pages without touching peer managers."""
        async with BrowserManager._get_global_lock():
            for endpoint, owned_pages in list(self._owned_pages_in_use.items()):
                pages = BrowserManager._global_pages_in_use.get(endpoint)
                if pages is not None:
                    pages.difference_update(owned_pages)
                    if not pages:
                        BrowserManager._global_pages_in_use.pop(endpoint, None)
            self._owned_pages_in_use.clear()

    async def _verify_cdp_ready(self, cdp_url: str) -> bool:
        """Verify CDP endpoint is ready with exponential backoff.

        Supports multiple URL formats:
        - HTTP URLs: http://localhost:9222
        - HTTP URLs with query params: http://localhost:9222?browser_id=XXX
        - WebSocket URLs: ws://localhost:9222/devtools/browser/XXX
        """
        from urllib.parse import urlparse, urlunparse

        import aiohttp

        # If WebSocket URL, Playwright handles connection directly - skip HTTP verification
        if cdp_url.startswith(('ws://', 'wss://')):
            self.logger.debug("WebSocket CDP URL provided, skipping HTTP verification", tag="BROWSER")
            return True

        # Parse HTTP URL and properly construct /json/version endpoint
        parsed = urlparse(cdp_url)
        # Build URL with /json/version path, preserving query params
        verify_url = urlunparse((
            parsed.scheme,
            parsed.netloc,
            '/json/version',  # Always use this path for verification
            '',  # params
            parsed.query,  # preserve query string
            ''   # fragment
        ))

        self.logger.debug(f"Starting CDP verification for {verify_url}", tag="BROWSER")
        for attempt in range(5):
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get(verify_url, timeout=aiohttp.ClientTimeout(total=2)) as response:
                        if response.status == 200:
                            self.logger.debug(f"CDP endpoint ready after {attempt + 1} attempts", tag="BROWSER")
                            return True
            except Exception as e:
                self.logger.debug(f"CDP check attempt {attempt + 1} failed: {e}", tag="BROWSER")
            delay = 0.5 * (1.4 ** attempt)
            self.logger.debug(f"Waiting {delay:.2f}s before next CDP check...", tag="BROWSER")
            await asyncio.sleep(delay)
        self.logger.debug("CDP verification failed after 5 attempts", tag="BROWSER")
        return False

    def _build_browser_args(self) -> dict:
        """Build browser launch arguments from config."""
        args = [
            "--disable-gpu",
            "--disable-gpu-compositing",
            "--disable-software-rasterizer",
            "--disable-dev-shm-usage",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-infobars",
            "--window-position=0,0",
            "--disable-blink-features=AutomationControlled",
            "--window-position=400,0",
            "--disable-renderer-backgrounding",
            "--force-color-profile=srgb",
            "--mute-audio",
            "--disable-background-timer-throttling",
            # Memory-saving flags: disable unused Chrome features
            "--disable-features=OptimizationHints,MediaRouter,DialMediaRouteProvider",
            "--disable-component-update",
            "--disable-domain-reliability",
            # "--single-process",
            f"--window-size={self.config.viewport_width},{self.config.viewport_height}",
        ]

        if self.config.ignore_https_errors:
            args.extend([
                "--ignore-certificate-errors",
                "--ignore-certificate-errors-spki-list",
            ])

        if self.config.memory_saving_mode:
            args.extend([
                "--aggressive-cache-discard",
                '--js-flags=--max-old-space-size=512',
            ])

        if self.config.light_mode:
            args.extend(BROWSER_DISABLE_OPTIONS)

        if self.config.text_mode:
            args.extend(
                [
                    "--blink-settings=imagesEnabled=false",
                    "--disable-remote-fonts",
                    "--disable-images",
                    "--disable-javascript",
                    "--disable-software-rasterizer",
                    "--disable-dev-shm-usage",
                ]
            )

        if self.config.extra_args:
            args.extend(self.config.extra_args)

        # Deduplicate args
        args = list(dict.fromkeys(args))
        
        browser_args = {"headless": self.config.headless, "args": args}
        if self.config.browser_type == "chromium":
            browser_args["chromium_sandbox"] = "--no-sandbox" not in args
            browser_args.update(_chromium_launch_options(args, self.use_undetected))

        # On Windows, passing channel='chromium' (the default) causes Playwright
        # to look for a system Chrome installation instead of using the bundled
        # ms-playwright binary.  This makes Chrome exit immediately with code 0,
        # resulting in TargetClosedError.  Skip the default channel.
        if self.config.chrome_channel and self.config.chrome_channel != "chromium":
            browser_args["channel"] = self.config.chrome_channel

        if self.config.accept_downloads:
            browser_args["downloads_path"] = self.config.downloads_path or os.path.join(
                os.getcwd(), "downloads"
            )
            os.makedirs(browser_args["downloads_path"], exist_ok=True)

        if self.config.proxy:
            warnings.warn(
                "BrowserConfig.proxy is deprecated and ignored. Use proxy_config instead.",
                DeprecationWarning,
            )
        if self.config.proxy_config:
            from playwright.async_api import ProxySettings

            proxy_settings = ProxySettings(
                server=self.config.proxy_config.server,
                username=self.config.proxy_config.username,
                password=self.config.proxy_config.password,
            )
            browser_args["proxy"] = proxy_settings

        return browser_args

    async def setup_context(
        self,
        context: BrowserContext,
        crawlerRunConfig: CrawlerRunConfig = None,
        is_default=False,
        user_agent: Optional[str] = None,
        browser_hint: Optional[str] = None,
    ):
        """
        Set up a browser context with the configured options.

        How it works:
        1. Set extra HTTP headers if provided.
        2. Add cookies if provided.
        3. Load storage state if provided.
        4. Accept downloads if enabled.
        5. Set default timeouts for navigation and download.
        6. Set user agent if provided.
        7. Set browser hints if provided.
        8. Set proxy if provided.
        9. Set downloads path if provided.
        10. Set storage state if provided.
        11. Set cache if provided.
        12. Set extra HTTP headers if provided.
        13. Add cookies if provided.
        14. Set default timeouts for navigation and download if enabled.
        15. Set user agent if provided.
        16. Set browser hints if provided.

        Args:
            context (BrowserContext): The browser context to set up
            crawlerRunConfig (CrawlerRunConfig): Configuration object containing all browser settings
            is_default (bool): Flag indicating if this is the default context
            user_agent (str): Per-crawl User-Agent override. When provided, used
                in place of ``self.config.user_agent`` for the context-level
                HTTP headers so concurrent UA-changing crawls do not race on
                the shared ``BrowserConfig``. When ``None``, falls back to
                ``self.config.user_agent`` (existing behavior).
            browser_hint (str): Per-crawl ``sec-ch-ua`` (client hints) override.
                When provided, used in place of ``self.config.browser_hint``.
                When ``None``, falls back to ``self.config.browser_hint``.
        Returns:
            None
        """
        if self.config.headers:
            await context.set_extra_http_headers(self.config.headers)

        if self.config.cookies:
            await context.add_cookies(self.config.cookies)

        if self.config.accept_downloads:
            context.set_default_timeout(DOWNLOAD_PAGE_TIMEOUT)
            context.set_default_navigation_timeout(DOWNLOAD_PAGE_TIMEOUT)
            if self.config.downloads_path:
                context._impl_obj._options["accept_downloads"] = True
                context._impl_obj._options[
                    "downloads_path"
                ] = self.config.downloads_path

        # Handle user agent and browser hints. Prefer the per-crawl overrides
        # (threaded from _crawl_web) over the shared ``self.config`` fields so
        # concurrent UA-changing crawls do not race on the shared mutable
        # BrowserConfig (TOCTOU on the context-level HTTP User-Agent / sec-ch-ua
        # headers, and on ``navigator.userAgent``-dependent state at first
        # context creation). Fall back to ``self.config`` when no override is
        # provided (existing behavior for callers that do not thread a UA).
        effective_ua = (
            user_agent if user_agent is not None else self.config.user_agent
        )
        effective_hint = (
            browser_hint if browser_hint is not None else self.config.browser_hint
        )
        if effective_ua:
            combined_headers = merge_headers(
                {"User-Agent": effective_ua, "sec-ch-ua": effective_hint},
                self.config.headers,
            )
            # config.headers carries the browser default's sec-ch-ua, so a
            # per-crawl override must be applied after it. The page-level
            # headers carry the same override, but a hook that replaces them
            # (set_extra_http_headers) falls back to these context headers.
            overrides = {}
            if user_agent is not None:
                overrides["User-Agent"] = user_agent
            if browser_hint is not None:
                overrides["sec-ch-ua"] = browser_hint
            await context.set_extra_http_headers(
                merge_headers(combined_headers, overrides)
            )

        # Add default cookie (skip for raw:/file:// URLs which are not valid cookie URLs)
        cookie_url = None
        if crawlerRunConfig and crawlerRunConfig.url:
            url = crawlerRunConfig.url
            # Only set cookie for http/https URLs
            if url.startswith(("http://", "https://")):
                cookie_url = url
            elif crawlerRunConfig.base_url and crawlerRunConfig.base_url.startswith(("http://", "https://")):
                # Use base_url as fallback for raw:/file:// URLs
                cookie_url = crawlerRunConfig.base_url

        if cookie_url:
            # Playwright derives a cookie path from the URL. Document paths
            # containing semicolons are valid URLs but invalid cookie paths.
            cookie_url = urlsplit(cookie_url)._replace(path="/", query="", fragment="").geturl()
            await context.add_cookies(
                [
                    {
                        "name": "cookiesEnabled",
                        "value": "true",
                        "url": cookie_url,
                    }
                ]
            )

        # Handle navigator overrides
        if crawlerRunConfig:
            if (
                crawlerRunConfig.override_navigator
                or crawlerRunConfig.simulate_user
                or crawlerRunConfig.magic
            ):
                await context.add_init_script(load_js_script("navigator_overrider"))
                context._crawl4ai_nav_overrider_injected = True

        # Force-open closed shadow roots when flatten_shadow_dom is enabled
        if crawlerRunConfig and crawlerRunConfig.flatten_shadow_dom:
            await context.add_init_script("""
                const _origAttachShadow = Element.prototype.attachShadow;
                Element.prototype.attachShadow = function(init) {
                    return _origAttachShadow.call(this, {...init, mode: 'open'});
                };
            """)
            context._crawl4ai_shadow_dom_injected = True

        # Apply custom init_scripts from BrowserConfig (for stealth evasions, etc.)
        if self.config.init_scripts:
            for script in self.config.init_scripts:
                await context.add_init_script(script)

    async def create_browser_context(
        self,
        crawlerRunConfig: CrawlerRunConfig = None,
        user_agent: Optional[str] = None,
    ):
        """
        Creates and returns a new browser context with configured settings.
        Applies text-only mode settings if text_mode is enabled in config.

        Args:
            crawlerRunConfig (CrawlerRunConfig): Per-crawl config (e.g. for
                per-crawl proxy / locale / timezone).
            user_agent (str): Per-crawl User-Agent override. When provided,
                baked into the new context via ``new_context(user_agent=...)``
                - this is the value that actually goes on the wire for the
                ``User-Agent`` HTTP header (Playwright's context-level
                ``user_agent`` overrides ``page.set_extra_http_headers`` for
                User-Agent). Threading the per-crawl UA here (rather than
                reading the shared, mutable ``self.config.user_agent``) closes
                the concurrent cross-crawl UA-leak at the context-creation
                surface. When ``None``, falls back to
                ``self.config.user_agent`` (existing behavior).

        Returns:
            Context: Browser context object with the specified configurations
        """
        if self.browser is None:
            if self._launched_persistent:
                raise RuntimeError(
                    "Cannot create new browser contexts when using "
                    "use_persistent_context=True. Persistent context uses a "
                    "single shared context."
                )
            raise RuntimeError(
                "Browser is not available. It may have been closed, crashed, "
                "or not yet started. Ensure the browser is running before "
                "creating contexts."
            )
        # Base settings. Prefer the threaded per-crawl UA (non-racy local) over
        # the shared, mutable ``self.config.user_agent`` (which a concurrent
        # crawl may have overwritten).
        if user_agent is not None:
            user_agent_to_bake = user_agent
        else:
            user_agent_to_bake = configured_user_agent(self.config)
        viewport_settings = {
            "width": self.config.viewport_width,
            "height": self.config.viewport_height,
        }
        from playwright.async_api import ProxySettings

        # Per-crawl proxy settings take precedence over browser configuration.
        proxy_config = (
            crawlerRunConfig.proxy_config if crawlerRunConfig else None
        ) or self.config.proxy_config
        if proxy_config:
            proxy_settings = ProxySettings(
                server=proxy_config.server,
                username=proxy_config.username,
                password=proxy_config.password,
            )
        else:
            proxy_settings = None

        # CSS extensions (blocked separately via avoid_css flag)
        css_extensions = ["css", "less", "scss", "sass"]

        # Static resource extensions (blocked when text_mode is enabled)
        static_extensions = [
            # Images
            "jpg", "jpeg", "png", "gif", "webp", "svg", "ico", "bmp", "tiff", "psd",
            # Fonts
            "woff", "woff2", "ttf", "otf", "eot",
            # Media
            "mp4", "webm", "ogg", "avi", "mov", "wmv", "flv", "m4v",
            "mp3", "wav", "aac", "m4a", "opus", "flac",
            # Documents
            "pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx",
            # Archives
            "zip", "rar", "7z", "tar", "gz",
            # Scripts and data
            "xml", "swf", "wasm",
        ]

        # Ad and tracker hosts (curated from uBlock/EasyList sources) and their
        # subdomains. A "**/host/**" glob compiles to the bare host only, so
        # www.googletagmanager.com or securepubads.g.doubleclick.net passed it.
        ad_tracker_hosts = (
            "google-analytics.com", "googletagmanager.com", "googlesyndication.com",
            "doubleclick.net", "adservice.google.com", "adsystem.com", "adzerk.net",
            "adnxs.com", "ads.linkedin.com", "facebook.net", "analytics.twitter.com",
            "ads-twitter.com", "hotjar.com", "clarity.ms", "scorecardresearch.com",
            "pixel.wp.com", "amazon-adsystem.com", "mixpanel.com", "segment.com",
        )
        ad_tracker_url = re.compile(
            r"^[a-z][a-z0-9+.-]*://([^/?#]*\.)?("
            + "|".join(map(re.escape, ad_tracker_hosts)) + r")(:\d+)?/",
            re.IGNORECASE,
        )

        # Common context settings
        context_settings = {
            "user_agent": user_agent_to_bake,
            "viewport": viewport_settings,
            "proxy": proxy_settings,
            "accept_downloads": self.config.accept_downloads,
            "storage_state": self.config.storage_state,
            "ignore_https_errors": self.config.ignore_https_errors,
            "device_scale_factor": self.config.device_scale_factor,
            "java_script_enabled": self.config.java_script_enabled,
            # A crawled site's service worker keeps its own renderer process
            # running after every page of the context closes, and cached
            # contexts outlive their crawls, so each SW-registering site leaks a
            # renderer until the browser dies. Service-worker fetches also bypass
            # the context routes that text_mode/avoid_css blocking relies on.
            "service_workers": "block",
        }
        
        if self.config.text_mode:
            text_mode_settings = {
                "has_touch": False,
                "is_mobile": False,
            }
            # Update context settings with text mode settings
            context_settings.update(text_mode_settings)

        # inject locale / tz / geo if user provided them
        if crawlerRunConfig:
            if crawlerRunConfig.locale:
                context_settings["locale"] = crawlerRunConfig.locale
            if crawlerRunConfig.timezone_id:
                context_settings["timezone_id"] = crawlerRunConfig.timezone_id
            if crawlerRunConfig.geolocation:
                context_settings["geolocation"] = {
                    "latitude": crawlerRunConfig.geolocation.latitude,
                    "longitude": crawlerRunConfig.geolocation.longitude,
                    "accuracy": crawlerRunConfig.geolocation.accuracy,
                }
                # ensure geolocation permission
                perms = context_settings.get("permissions", [])
                perms.append("geolocation")
                context_settings["permissions"] = perms

        # Create and return the context with all settings
        context = await self.browser.new_context(**context_settings)

        try:
            # Build dynamic blocking list based on config flags
            to_block = []
            if self.config.avoid_css:
                to_block.extend(css_extensions)
            if self.config.text_mode:
                to_block.extend(static_extensions)

            if to_block:
                for ext in to_block:
                    await context.route(f"**/*.{ext}", lambda route: route.abort())

            if self.config.avoid_ads:
                await context.route(ad_tracker_url, lambda route: route.abort())

            return context
        except BaseException:
            await self._run_cleanup(self._close_context_quietly(context))
            raise

    def _make_config_signature(
        self,
        crawlerRunConfig: CrawlerRunConfig,
        user_agent: Optional[str] = None,
    ) -> str:
        """
        Hash ONLY the CrawlerRunConfig fields that affect browser context
        creation (create_browser_context) or context setup (setup_context).

        Whitelist approach: fields like css_selector, word_count_threshold,
        screenshot, verbose, etc. do NOT cause a new context to be created.

        ``user_agent``: the per-crawl effective User-Agent to bake into the
        context. When provided (by ``AsyncPlaywrightCrawlerStrategy._crawl_web``
        for crawls that override the UA), it is included in the signature so
        concurrent crawls that request DISTINCT UAs get DISTINCT cached
        contexts (and each context is baked with the crawl's own UA). When
        ``None``, falls back to ``self.config.user_agent`` to preserve the
        existing behavior for callers that do not thread a per-crawl UA.
        """
        import json

        sig_dict = {}

        # Fields that flow into create_browser_context()
        pc = crawlerRunConfig.proxy_config
        if pc is not None:
            sig_dict["proxy_config"] = {
                "server": getattr(pc, "server", None),
                "username": getattr(pc, "username", None),
                "password": getattr(pc, "password", None),
            }
        else:
            sig_dict["proxy_config"] = None

        sig_dict["locale"] = crawlerRunConfig.locale
        sig_dict["timezone_id"] = crawlerRunConfig.timezone_id

        geo = crawlerRunConfig.geolocation
        if geo is not None:
            sig_dict["geolocation"] = {
                "latitude": geo.latitude,
                "longitude": geo.longitude,
                "accuracy": geo.accuracy,
            }
        else:
            sig_dict["geolocation"] = None

        # Fields that flow into setup_context() as init scripts
        sig_dict["override_navigator"] = crawlerRunConfig.override_navigator
        sig_dict["simulate_user"] = crawlerRunConfig.simulate_user
        sig_dict["magic"] = crawlerRunConfig.magic

        # Per-crawl User-Agent flows into create_browser_context() (baked into
        # the context via ``new_context(user_agent=...)`` - the value that
        # actually goes on the wire) and into setup_context() (context-level
        # ``sec-ch-ua`` header). Concurrent UA-changing crawls MUST get
        # distinct signatures so they do not share a context that was baked
        # with another crawl's UA. See async_crawler_strategy.py:_crawl_web
        # for where this is threaded.
        effective_ua = (
            user_agent if user_agent is not None else self.config.user_agent
        )
        sig_dict["user_agent"] = effective_ua

        signature_json = json.dumps(sig_dict, sort_keys=True, default=str)
        return hashlib.sha256(signature_json.encode("utf-8")).hexdigest()

    def _evict_lru_context_locked(self):
        """
        If contexts exceed the limit, find the least-recently-used context
        with zero active crawls and remove it from all tracking dicts.

        MUST be called while holding self._contexts_lock.

        Returns the BrowserContext to close (caller closes it OUTSIDE the
        lock), or None if no eviction is needed or possible.
        """
        if len(self.contexts_by_config) <= self._max_contexts:
            return None

        # Sort candidates by last-used timestamp (oldest first)
        candidates = sorted(
            self._context_last_used.items(),
            key=lambda item: item[1],
        )
        for evict_sig, _ in candidates:
            if self._context_refcounts.get(evict_sig, 0) == 0:
                ctx = self.contexts_by_config.pop(evict_sig, None)
                self._context_refcounts.pop(evict_sig, None)
                self._context_last_used.pop(evict_sig, None)
                # Clean up stale page->sig mappings for evicted context
                stale_pages = [
                    p for p, s in self._page_to_sig.items() if s == evict_sig
                ]
                for p in stale_pages:
                    del self._page_to_sig[p]
                return ctx

        # All contexts are in active use — cannot evict
        return None

    async def _apply_stealth_to_page(self, page):
        """Apply stealth to a page if stealth mode is enabled"""
        if self._stealth_adapter:
            try:
                await self._stealth_adapter.apply_stealth(page)
            except Exception as e:
                if self.logger:
                    self.logger.warning(
                        message="Failed to apply stealth to page: {error}",
                        tag="STEALTH",
                        params={"error": str(e)}
                    )

    async def _get_page_by_target_id(self, context: BrowserContext, target_id: str):
        """
        Get an existing page by its CDP target ID.

        This is used when connecting to a pre-created browser context with an
        existing page. Playwright does not expose a target ID on its Page
        object, so a CDP session is opened per candidate page and the
        ``targetId`` returned by ``Target.getTargetInfo`` is compared with the
        requested id. Targets created via raw CDP commands can take a moment
        to surface in ``context.pages``, so the lookup is retried briefly
        before giving up.

        Args:
            context: The browser context to search in
            target_id: The CDP target ID to find

        Returns:
            Page object if found, None otherwise. This method never falls
            back to an arbitrary page (e.g. ``context.pages[0]``): returning
            None lets ``get_page`` create a fresh page rather than silently
            attaching the crawler to the wrong tab when ``target_id`` is
            stale, mistyped, or belongs to a different context.
        """
        try:
            wait_seconds = getattr(
                self, "_target_id_wait_seconds", TARGET_ID_DISCOVERY_SECONDS
            )
            loop = asyncio.get_event_loop()
            deadline = loop.time() + wait_seconds
            # Cache each page's targetId for the lifetime of this call so the
            # poll loop does not re-query pages it has already inspected.
            checked: Dict[int, tuple[object, str]] = {}
            while True:
                for page in context.pages:
                    key = id(page)
                    cached = checked.get(key)
                    if cached is not None and cached[0] is page:
                        page_target_id = cached[1]
                    else:
                        page_target_id = await self._query_page_target_id(context, page)
                        # Failed probes are intentionally not cached: a target
                        # can surface in CDP after the page list does.
                        if page_target_id is not None:
                            checked[key] = (page, page_target_id)
                    if page_target_id == target_id:
                        return page
                if wait_seconds <= 0 or loop.time() >= deadline:
                    return None
                await asyncio.sleep(0.1)
        except Exception as e:
            if self.logger:
                self.logger.warning(
                    message="Failed to get page by target ID: {error}",
                    tag="BROWSER",
                    params={"error": str(e)}
                )
            return None

    async def _query_page_target_id(self, context: BrowserContext, page) -> Optional[str]:
        """
        Return the CDP ``targetId`` of ``page`` (when it is a page-type
        target), or None if the id cannot be queried. A fresh CDP session is
        opened and detached per call so no per-page state leaks out.
        """
        try:
            session = await context.new_cdp_session(page)
        except Exception:
            return None
        try:
            result = await session.send("Target.getTargetInfo")
        except Exception:
            return None
        finally:
            try:
                await session.detach()
            except Exception:
                pass
        if not isinstance(result, dict):
            return None
        info = result.get("targetInfo")
        if not isinstance(info, dict) or info.get("type") != "page":
            return None
        return info.get("targetId")

    def _track_background_task(self, task):
        """Retain cleanup started after a caller was cancelled."""
        self._background_tasks.add(task)

        def done(completed):
            self._background_tasks.discard(completed)
            try:
                completed.result()
            except BaseException:
                pass

        task.add_done_callback(done)
        return task

    async def _await_task_despite_cancellation(self, task, on_abandon=None):
        """Finish an allocation/cleanup task, then report a delivered cancel.

        Absorption is bounded. Without a deadline a hung Playwright call makes
        every await above this one uncancellable, so crawler_pool's 60s close
        cap never raises TimeoutError and the abandoned Chromium is never
        SIGKILLed - the leak that cap exists to stop. Past the grace period the
        task is abandoned to a background cleanup and the cancel is delivered.
        """
        cancelled = False
        deadline = None
        while True:
            try:
                if deadline is None:
                    return await asyncio.shield(task), cancelled
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise asyncio.TimeoutError
                return (
                    await asyncio.wait_for(asyncio.shield(task), remaining),
                    cancelled,
                )
            except asyncio.TimeoutError:
                self._abandon_hung_task(task, on_abandon)
                # Re-arm the cancellation rather than only raising it. Callers
                # such as _run_cleanup catch BaseException, which would clear
                # the request's cancelled state and send the next absorber on
                # this path back to an unbounded wait.
                current = asyncio.current_task()
                if current is not None:
                    current.cancel()
                raise asyncio.CancelledError from None
            except asyncio.CancelledError:
                if task.cancelled():
                    raise
                cancelled = True
                if deadline is None:
                    deadline = (
                        asyncio.get_running_loop().time()
                        + CANCELLATION_GRACE_SECONDS
                    )
                current = asyncio.current_task()
                uncancel = getattr(current, "uncancel", None)
                if uncancel:
                    uncancel()
                if task.done():
                    try:
                        return task.result(), cancelled
                    except BaseException as error:
                        # The cancel still wins (uncancel() cleared it above),
                        # but the task's own failure stays attached as the cause.
                        raise asyncio.CancelledError from error
            except BaseException as error:
                if cancelled:
                    raise asyncio.CancelledError from error
                raise

    def _abandon_hung_task(self, task, on_abandon) -> None:
        """Stop waiting on a task, but still close whatever it hands back.

        The task is held here rather than in _background_tasks: close() drains
        those, and re-waiting on a task already declared hung would spend
        another grace period on every close.
        """
        self._abandoned_tasks.add(task)
        task.add_done_callback(self._abandoned_tasks.discard)
        if on_abandon is None:
            return

        def _close_late_result(done) -> None:
            if done.cancelled():
                return
            try:
                value = done.result()
            except BaseException:
                return
            if value is None:
                return
            try:
                self._track_background_task(asyncio.create_task(on_abandon(value)))
            except RuntimeError:
                # No running loop: the interpreter is shutting down and the
                # process is about to take the page with it.
                pass

        task.add_done_callback(_close_late_result)

    async def _bounded_resource_close(self, resource, reason) -> None:
        task = asyncio.create_task(resource.close())
        try:
            done, _ = await asyncio.wait({task}, timeout=PAGE_CLOSE_SECONDS)
            if not done:
                self.request_pool_recycle(reason + "_timeout")
                task.cancel()
                self._abandon_hung_task(task, None)
                task.add_done_callback(self._consume_recycle_result)
                return
            task.result()
        except asyncio.CancelledError:
            task.cancel()
            self._abandon_hung_task(task, None)
            task.add_done_callback(self._consume_recycle_result)
            self.request_pool_recycle(reason + "_cancelled")
            raise
        except Exception:
            self.request_pool_recycle(reason + "_failed")

    async def _close_page_quietly(self, page) -> None:
        is_closed = getattr(page, "is_closed", None)
        if callable(is_closed) and is_closed():
            return
        await self._bounded_resource_close(page, "page_close")

    async def _close_context_quietly(self, context) -> None:
        try:
            await self._bounded_resource_close(context, "context_close")
        finally:
            self._remove_page_guard(context)

    def _remove_page_guard(self, context) -> None:
        handler = self._page_guard_handlers.pop(context, None)
        if handler is not None:
            context.remove_listener("page", handler)
        self._explicit_pages.pop(context, None)
        self._pending_page_creations.pop(context, None)

    def _install_page_guard(self, context) -> None:
        if context in self._explicit_pages:
            return
        self._explicit_pages[context] = set()
        self._pending_page_creations[context] = set()

        def on_page(page):
            # A Playwright page event precedes new_page's return. Compare the
            # exact returned Page objects, never a shared "creating" boolean:
            # a popup can arrive while another crawl allocates its own page.
            pending = tuple(self._pending_page_creations.get(context, ()))
            self._track_background_task(asyncio.create_task(
                self._discard_unexpected_page(context, page, pending)
            ))

        context.on("page", on_page)
        self._page_guard_handlers[context] = on_page

    async def _discard_unexpected_page(self, context, page, pending) -> None:
        if page in self._explicit_pages.get(context, ()):
            return
        if pending:
            done, _ = await asyncio.wait(pending, timeout=PAGE_CLOSE_SECONDS)
            for task in done:
                if not task.cancelled() and task.exception() is None:
                    if task.result() is page:
                        return
        if page not in self._explicit_pages.get(context, ()):
            await self._close_page_quietly(page)

    async def _run_cleanup(self, coroutine) -> bool:
        """Keep cleanup alive if its caller receives another cancellation."""
        task = self._track_background_task(asyncio.create_task(coroutine))
        try:
            _, cancelled = await self._await_task_despite_cancellation(task)
            return cancelled
        except BaseException:
            return False

    async def _new_page(self, context, guard=True):
        """Create a page without letting cancellation orphan Playwright's result."""
        if guard:
            self._install_page_guard(context)
        task = asyncio.create_task(context.new_page())
        pending = self._pending_page_creations.get(context, set())
        pending.add(task)
        try:
            page, cancelled = await self._await_task_despite_cancellation(
                task, self._close_page_quietly
            )
            self._explicit_pages.get(context, set()).add(page)
            return page, cancelled
        finally:
            pending.discard(task)

    async def _new_context(
        self,
        crawlerRunConfig,
        user_agent: Optional[str] = None,
        browser_hint: Optional[str] = None,
    ):
        """Create an isolated context and close it before re-raising cancellation."""
        task = asyncio.create_task(
            self.create_browser_context(crawlerRunConfig, user_agent=user_agent)
        )
        context, cancelled = await self._await_task_despite_cancellation(
            task, self._close_context_quietly
        )
        if cancelled:
            await self._run_cleanup(self._close_context_quietly(context))
            raise asyncio.CancelledError
        return context

    async def _decrement_context_refcount(self, signature) -> None:
        if signature is None:
            return
        async with self._contexts_lock:
            context = self.contexts_by_config.pop(signature, None)
            self._context_refcounts.pop(signature, None)
            self._context_last_used.pop(signature, None)
        if context is not None:
            await self._close_context_quietly(context)

    async def _acquire_context(
        self,
        crawlerRunConfig,
        user_agent: Optional[str] = None,
        browser_hint: Optional[str] = None,
    ):
        """Each allocation owns its context; only session_id retains it."""
        context = await self._new_context(
            crawlerRunConfig, user_agent=user_agent, browser_hint=browser_hint
        )
        signature = object()
        try:
            await self.setup_context(
                context, crawlerRunConfig,
                user_agent=user_agent, browser_hint=browser_hint,
            )
            async with self._contexts_lock:
                if self._closing or self.pool_recycle_requested:
                    raise RuntimeError("Browser manager is unavailable")
                self.contexts_by_config[signature] = context
                self._context_refcounts[signature] = 1
            return context, signature
        except BaseException:
            await self._run_cleanup(self._close_context_quietly(context))
            raise

    async def _admit_page_acquisition(self, page_timeout_ms=PAGE_TIMEOUT, *, session_id=None):
        """Issue a drain token only while the browser admits new pages."""
        self._drain_seconds = max(
            self._drain_seconds,
            min(page_timeout_ms / 1000, RECYCLE_DRAIN_MAX_SECONDS),
        )
        loop = asyncio.get_running_loop()
        wait_seconds = self._drain_seconds + RECYCLE_WAIT_SECONDS
        deadline = loop.time() + wait_seconds
        while True:
            try:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise asyncio.TimeoutError
                await asyncio.wait_for(self._recycle_done.wait(), remaining)
            except asyncio.TimeoutError:
                # Fail the request rather than hold it: a caller that returns
                # gives its pool permit back, and an unbounded wait here would
                # block every request on this browser with nothing to reclaim
                # it - PERMANENT has no janitor backstop.
                raise RuntimeError(
                    "Browser recycle did not finish within "
                    f"{wait_seconds:.0f}s"
                ) from None
            async with self._recycle_lock:
                if self._closing or self.pool_recycle_requested:
                    raise RuntimeError("Browser manager is unavailable")
                if self._recycle_done.is_set():
                    if session_id and session_id in self.sessions:
                        # This session already owns a token, but its next crawl
                        # must still wait for an unhealthy browser to restart.
                        return None
                    token = object()
                    self._active_acquisitions.add(token)
                    return token

    def _close_admission_if_recycle_due_locked(self) -> None:
        """Close admission before a due recycle can observe an empty drain set."""
        if (
            not self._recycle_due
            or (self.sessions and not self._pool_recycle_pending)
            or self._closing
            or self.pool_recycle_requested
            or (not self._owns_browser_process() and not self._pool_recycle_pending)
        ):
            return
        self._recycle_done.clear()
        if self._recycling:
            return
        if self._active_acquisitions:
            if self._drain_deadline is None:
                self._drain_deadline = asyncio.create_task(self._end_drain_at_deadline())
            return
        if self._drain_deadline is not None:
            self._drain_deadline.cancel()
            self._drain_deadline = None
        if not self._owns_browser_process():
            # Only its owner may restart an external CDP process. Once this
            # client's pages drain, let the pool replace its connection.
            self.pool_recycle_requested = True
            self._recycle_due = False
            self._pool_recycle_pending = False
            self._recycle_done.set()
            return
        self._recycling = True
        self._recycle_task = asyncio.create_task(self._recycle_browser())
        self._recycle_task.add_done_callback(self._consume_recycle_result)

    async def _end_drain_at_deadline(self) -> None:
        """Restart without the pages that did not release within the drain bound.

        Their crawls fail when the browser closes under them; their late
        releases find no token and only re-check admission.
        """
        await asyncio.sleep(self._drain_seconds)
        async with self._recycle_lock:
            self._drain_deadline = None
            if (
                not self._recycle_due
                or self._recycling
                or self._closing
                or (self.sessions and not self._pool_recycle_pending)
            ):
                return
            self._active_acquisitions.clear()
            self._close_admission_if_recycle_due_locked()

    def _consume_recycle_result(self, task) -> None:
        try:
            task.result()
        except BaseException:
            pass

    async def _finish_admission(self, token) -> None:
        async with self._recycle_lock:
            if token is not None:
                self._active_acquisitions.discard(token)
            self._close_admission_if_recycle_due_locked()

    async def _note_page_served(self, session_id=None) -> None:
        async with self._recycle_lock:
            if self._closing or self.pool_recycle_requested:
                raise RuntimeError("Browser manager is closed")
            self._pages_served += 1
            if not self._should_recycle():
                return
            self._recycle_due = True
            if (self.sessions or session_id) and not self._pool_recycle_pending:
                # Sessions deliberately retain their browser. Keep admission open
                # until the last one is killed or expires.
                self._recycle_done.set()
                return
            self._close_admission_if_recycle_due_locked()

    async def _restart_browser(self) -> bool:
        try:
            await asyncio.wait_for(
                self.close(_for_recycle=True), RECYCLE_CLOSE_SECONDS
            )
        except asyncio.TimeoutError:
            # The last resort crawler_pool already uses: stopping the driver
            # transport makes its exit handler SIGKILL the whole Chromium
            # group, so a wedged close neither holds the barrier nor leaves
            # its process charged to the container.
            try:
                await asyncio.wait_for(
                    self._stop_playwright(), DRIVER_STOP_SECONDS
                )
            except Exception:
                pass
            self.browser = None
            self.managed_browser = None
            self.default_context = None
            self._default_context_owned = False
            # Dropped even when stop() hung: start() calls close() whenever
            # playwright is still set, and that close awaits this very recycle
            # task - the restart would deadlock against itself.
            self.playwright = None
        async with self._recycle_lock:
            if self._closing:
                return False
        await asyncio.wait_for(self.start(), RECYCLE_START_SECONDS)
        return True

    async def _recycle_browser(self) -> None:
        """Run the full close/start cycle outside request cancellation scopes."""
        restarted = False
        cancelled = False
        restart = asyncio.create_task(self._restart_browser())
        try:
            restarted, cancelled = await self._await_task_despite_cancellation(restart)
        except Exception as error:
            if self.logger:
                self.logger.error(
                    message="Browser recycle failed: {error}",
                    tag="BROWSER",
                    params={"error": str(error)},
                )
        finally:
            async with self._recycle_lock:
                self._recycling = False
                if restarted:
                    self._pages_served = 0
                else:
                    self._closing = True
                self._recycle_due = False
                self._pool_recycle_pending = False
                self._recycle_done.set()
        if cancelled:
            raise asyncio.CancelledError

    async def _rollback_page_acquisition(
        self, token, page=None, signature=None, page_marked=False, close_page=False,
    ) -> None:
        async def cleanup():
            try:
                if page is not None:
                    self._page_to_sig.pop(page, None)
                    self._page_to_admission.pop(page, None)
                if page_marked and page is not None:
                    await self._release_page_from_use(page)
                try:
                    if close_page and page is not None:
                        await self._close_page_quietly(page)
                finally:
                    if signature is not None:
                        await self._decrement_context_refcount(signature)
            finally:
                await self._finish_admission(token)

        await self._run_cleanup(cleanup())

    async def get_page(
        self,
        crawlerRunConfig: CrawlerRunConfig,
        user_agent: Optional[str] = None,
        browser_hint: Optional[str] = None,
    ):
        """Allocate independently, serializing first creation of the same session."""
        if crawlerRunConfig.session_id:
            lock = self._session_locks.setdefault(
                crawlerRunConfig.session_id, asyncio.Lock()
            )
            async with lock:
                return await self._get_page_impl(
                    crawlerRunConfig, user_agent=user_agent, browser_hint=browser_hint
                )
        return await self._get_page_impl(
            crawlerRunConfig, user_agent=user_agent, browser_hint=browser_hint
        )

    async def _get_page_impl(
        self,
        crawlerRunConfig: CrawlerRunConfig,
        user_agent: Optional[str] = None,
        browser_hint: Optional[str] = None,
    ):
        """Retain each allocation until release; reuse only an explicit session.

        Per-crawl UA and client hints are applied to this allocation's context.
        """
        self._cleanup_expired_sessions()

        session_id = crawlerRunConfig.session_id
        token = await self._admit_page_acquisition(
            crawlerRunConfig.page_timeout or PAGE_TIMEOUT, session_id=session_id
        )
        if session_id and session_id in self.sessions:
            async with self._recycle_lock:
                if self._closing or self.pool_recycle_requested:
                    raise RuntimeError("Browser manager is unavailable")
            context, page, _ = self.sessions[session_id]
            self.sessions[session_id] = (context, page, time.time())
            await self._note_page_served(session_id=session_id)
            try:
                await page.evaluate("window.stop()")
            except asyncio.CancelledError:
                # A client disconnect says nothing about the browser.
                raise
            except (asyncio.TimeoutError, PlaywrightTimeoutError):
                # The caller has not received this retained page yet, so its
                # timeout cleanup cannot interrupt a busy session renderer.
                self.request_pool_recycle("session acquisition interrupted")
                raise
            except Exception:
                pass
            async with self._recycle_lock:
                if self._closing:
                    raise RuntimeError("Browser manager closed during session acquisition")
                if self.sessions.get(session_id, (None, None, None))[1] is not page:
                    raise RuntimeError("Browser manager restarted during session acquisition")
                if self.pool_recycle_requested:
                    raise RuntimeError("Browser manager is unavailable")
            return page, context

        context = None
        page = None
        signature = None
        page_marked = False
        close_page = False
        stored_session = False
        try:
            await self._note_page_served(session_id=session_id)
            use_session_context = (
                session_id
                and self.config.use_managed_browser
                and not self.config.create_isolated_context
                and user_agent is None
            )
            if use_session_context:
                # Explicit sessions retain the configured profile / CDP target.
                # Non-session requests never enter this shared-context path.
                context = self.default_context
                guard = self._owns_browser_process()
                if guard:
                    self._install_page_guard(context)
                async with BrowserManager._get_global_lock():
                    cancelled = False
                    if self.config.browser_context_id and self.config.target_id:
                        page = await self._get_page_by_target_id(
                            context, self.config.target_id
                        )
                    else:
                        pages_in_use = self._get_pages_in_use()
                        page = next(
                            (candidate for candidate in context.pages
                             if candidate not in pages_in_use),
                            None,
                        )
                    if page is None:
                        page, cancelled = await self._new_page(context, guard=guard)
                        close_page = True
                    self._explicit_pages.get(context, set()).add(page)
                    self._mark_page_in_use_locked(page)
                    page_marked = True
                self._page_to_admission[page] = token
                if cancelled:
                    raise asyncio.CancelledError
                if self.config.storage_state:
                    temporary = await self._new_context(
                        crawlerRunConfig, user_agent=user_agent,
                        browser_hint=browser_hint,
                    )
                    try:
                        await clone_runtime_state(
                            temporary, context, crawlerRunConfig,
                            self.config, page=page,
                        )
                    finally:
                        await self._run_cleanup(self._close_context_quietly(temporary))
            else:
                context, signature = await self._acquire_context(
                    crawlerRunConfig,
                    user_agent=user_agent,
                    browser_hint=browser_hint,
                )
                page, cancelled = await self._new_page(context)
                close_page = True
                self._page_to_sig[page] = signature
                self._page_to_admission[page] = token
                if cancelled:
                    raise asyncio.CancelledError
            await self._apply_stealth_to_page(page)

            if session_id:
                self.sessions[session_id] = (context, page, time.time())
                stored_session = True
                async with self._recycle_lock:
                    if self._recycle_due and not self._pool_recycle_pending:
                        self._recycle_done.set()
                        if self._drain_deadline is not None:
                            self._drain_deadline.cancel()
                            self._drain_deadline = None
                try:
                    await page.evaluate("window.stop()")
                except Exception:
                    pass

            async with self._recycle_lock:
                if self._closing or token not in self._active_acquisitions:
                    raise RuntimeError("Browser manager closed during page acquisition")
                if self.pool_recycle_requested:
                    raise RuntimeError("Browser manager is unavailable")
            return page, context
        except BaseException:
            if (
                stored_session
                and self.sessions.get(session_id, (None, None, None))[1] is page
            ):
                self.sessions.pop(session_id, None)
            await self._rollback_page_acquisition(
                token,
                page=page,
                signature=signature,
                page_marked=page_marked,
                close_page=close_page or stored_session,
            )
            raise

    async def _kill_session(self, session_id: str) -> None:
        entry = self.sessions.pop(session_id, None)
        if entry is None:
            return
        _, page, _ = entry
        await self._release_page_with_context(page)

    async def kill_session(self, session_id: str):
        """Kill a session without letting a cancelled caller strand its page."""
        task = self._track_background_task(
            asyncio.create_task(self._kill_session(session_id))
        )
        _, cancelled = await self._await_task_despite_cancellation(task)
        if cancelled:
            raise asyncio.CancelledError

    def release_page(self, page):
        """Release only global page ownership; use the async variant for refcounts."""
        # Keep the historical synchronous API immediately observable.  The
        # async path remains available to callers that need the lock.
        self._release_page_from_use_nowait(page)

    async def _release_page_with_context(self, page) -> None:
        # A session owns its page until kill_session or TTL expiry.
        if any(entry[1] is page for entry in self.sessions.values()):
            return
        signature = self._page_to_sig.pop(page, None)
        token = self._page_to_admission.pop(page, None)
        try:
            await self._release_page_from_use(page)
            if signature is not None or token is not None:
                try:
                    await self._close_page_quietly(page)
                finally:
                    await self._decrement_context_refcount(signature)
                    self._explicit_pages.get(page.context, set()).discard(page)
        finally:
            await self._finish_admission(token)

    async def release_page_with_context(self, page):
        """Release a page and its drain token exactly once."""
        task = self._track_background_task(
            asyncio.create_task(self._release_page_with_context(page))
        )
        _, cancelled = await self._await_task_despite_cancellation(task)
        if cancelled:
            raise asyncio.CancelledError

    async def request_recycle(self) -> bool:
        """Recycle the browser process once in-flight pages drain.

        Runs the same drain-then-restart cycle as an exhausted
        ``max_pages_before_recycle`` budget, for callers that see memory
        pressure before the page budget runs out. Returns whether a recycle
        was scheduled: a browser that served no page since its last start has
        nothing to give back, and sessions keep their browser until they end.
        """
        async with self._recycle_lock:
            if (
                self._closing
                or self._recycling
                or self._recycle_due
                or self._pages_served == 0
                or not self._owns_browser_process()
            ):
                return False
            self._recycle_due = True
            self._close_admission_if_recycle_due_locked()
            return not self.sessions

    def _should_recycle(self) -> bool:
        """Only an owned browser process can honor process recycling."""
        limit = self.config.max_pages_before_recycle
        return (
            self._owns_browser_process()
            and limit > 0
            and self._pages_served >= limit
        )

    def _cleanup_expired_sessions(self):
        """Clean up expired sessions based on TTL."""
        current_time = time.time()
        expired_sessions = [
            sid
            for sid, (_, _, last_used) in self.sessions.items()
            if current_time - last_used > self.session_ttl
        ]
        for sid in expired_sessions:
            self._track_background_task(asyncio.create_task(self._kill_session(sid)))

    async def _close_contexts(self) -> None:
        # Under the lock, so a context _acquire_context is creating is either
        # in this snapshot or created after it, never dropped from the registry
        # while it lives on in the restarted browser.
        async with self._contexts_lock:
            contexts = list(self.contexts_by_config.values())
            self.contexts_by_config.clear()
            self._context_refcounts.clear()
            self._context_last_used.clear()
            self._page_to_sig.clear()
        for context in contexts:
            await self._close_context_quietly(context)

    async def _close_sessions(self) -> None:
        for session_id in list(self.sessions):
            await self.kill_session(session_id)

    async def _stop_playwright(self) -> None:
        if self.playwright:
            await self.playwright.stop()
        self.playwright = None

    async def _drain_background_tasks(self) -> None:
        current = asyncio.current_task()
        tasks = [
            task
            for task in self._background_tasks
            if task is not current and not task.done()
        ]
        if tasks:
            await self._await_task_despite_cancellation(
                asyncio.gather(*tasks, return_exceptions=True)
            )

    async def _close_browser_quietly(self, browser) -> None:
        try:
            await browser.close()
        except Exception:
            pass

    async def close(self, _for_recycle=False):
        """Close resources, prune this manager's page marks, and settle waiters."""
        if not _for_recycle:
            async with self._recycle_lock:
                self._closing = True
                # Wake admission waiters so they fail instead of hanging after close.
                self._recycle_done.set()
                recycle_task = self._recycle_task
            if recycle_task and recycle_task is not asyncio.current_task():
                try:
                    await asyncio.wait_for(
                        asyncio.shield(recycle_task), RECYCLE_WAIT_SECONDS
                    )
                except asyncio.CancelledError:
                    # crawler_pool's 60s close cap cancels here. Swallowing it
                    # would let close() return normally, so the cap never
                    # raises TimeoutError and never stops the driver whose exit
                    # handler is what ends an abandoned Chromium group.
                    raise
                except BaseException:
                    pass

        try:
            await self._detach_target_crash_session()
            if self._using_cached_cdp:
                await self._close_sessions()
                await self._close_contexts()
                if self._default_context_owned and self.default_context is not None:
                    await self._close_context_quietly(self.default_context)
                await self._release_cached_cdp()
                self.browser = None
                self.playwright = None
                self.default_context = None
                self._default_context_owned = False
                return

            if self.config.cdp_url:
                await self._close_sessions()
                await self._close_contexts()
                # An explicit CDP URL is externally owned. Do not recycle or
                # terminate it; optional cleanup only disconnects this client.
                if self.config.cdp_cleanup_on_close:
                    await self._close_sessions()
                    await self._close_contexts()
                    if self._default_context_owned and self.default_context is not None:
                        await self._close_context_quietly(self.default_context)
                    if self.browser:
                        await self._close_browser_quietly(self.browser)
                    if self.config.cdp_close_delay > 0:
                        await asyncio.sleep(self.config.cdp_close_delay)
                    await self._stop_playwright()
                    self.browser = None
                    self.default_context = None
                    self._default_context_owned = False
                return

            if self._launched_persistent:
                await self._close_sessions()
                await self._close_contexts()
                if self.default_context:
                    await self._close_context_quietly(self.default_context)
                await self._stop_playwright()
                self.default_context = None
                self._default_context_owned = False
                self._launched_persistent = False
                return

            if self.config.sleep_on_close:
                await asyncio.sleep(0.5)

            await self._close_sessions()
            await self._close_contexts()

            if self._default_context_owned and self.default_context is not None:
                await self._close_context_quietly(self.default_context)

            if self.browser:
                # Quietly: a concurrent close can already have torn down the
                # connection, and raising here would skip managed_browser
                # cleanup and playwright.stop() - the two steps that actually
                # end the Chromium process group.
                await self._close_browser_quietly(self.browser)
            self.browser = None
            self.default_context = None
            self._default_context_owned = False

            if self.managed_browser:
                await asyncio.sleep(0.5)
                await self.managed_browser.cleanup()
            self.managed_browser = None

            await self._stop_playwright()
        finally:
            self._target_crash_session = None
            self._target_crash_listener = None
            for context in list(self._page_guard_handlers):
                self._remove_page_guard(context)
            await self._release_all_pages_from_use()
            self._page_to_sig.clear()
            self._page_to_admission.clear()
            if not _for_recycle:
                self.sessions.clear()
                async with self._recycle_lock:
                    if self._drain_deadline is not None:
                        self._drain_deadline.cancel()
                        self._drain_deadline = None
                    self._active_acquisitions.clear()
                    self._recycle_due = False
                    self._pool_recycle_pending = False
                    self._recycling = False
                    self._recycle_done.set()
                await self._drain_background_tasks()
