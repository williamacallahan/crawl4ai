"""Watchdog CPU evaluation stride stays decoupled from the 1 s RSS poll."""

import sys
import unittest
from collections import deque
from collections.abc import Callable
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol, cast
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class _WatchdogSettings(Protocol):
    interval_seconds: float
    renderer_cpu_sample_seconds: float
    renderer_cpu_seconds: float
    renderer_rss_mb: int


class _WatchdogSettingsClass(Protocol):
    def from_config(self, config: dict[str, object]) -> _WatchdogSettings: ...


class _RendererSample(Protocol):
    sampled_at: float
    over_cpu_since: float | None


class _RendererKill(Protocol):
    reason: str


class _PsutilModule(Protocol):
    def Process(self, pid: int) -> object: ...


class _CrawlerPool(Protocol):
    WATCHDOG: _WatchdogSettings
    RENDERER_KILLS: dict[str, int]
    psutil: _PsutilModule


class _UtilsModule(Protocol):
    BrowserWatchdogSettings: _WatchdogSettingsClass

    def load_config(self) -> dict[str, object]: ...


# deploy/docker modules lack strict type stubs; narrow once at the import boundary.
_POOL = cast(_CrawlerPool, import_module("crawler_pool"))
_WATCH_RENDERERS = cast(
    Callable[[object, float], set[tuple[int, float]]],
    vars(_POOL)["_watch_renderers"],
)
_UTILS = cast(_UtilsModule, import_module("utils"))


class _Renderer:
    pid = 77

    def __init__(self) -> None:
        self.cpu = 0.0
        self.rss = 10 * 1024 * 1024
        self.killed = 0

    def create_time(self) -> float:
        return 456.0

    def cmdline(self) -> list[str]:
        return ["chromium", "--type=renderer"]

    def cpu_times(self) -> SimpleNamespace:
        return SimpleNamespace(user=self.cpu, system=0.0)

    def memory_info(self) -> SimpleNamespace:
        return SimpleNamespace(rss=self.rss)

    def kill(self) -> None:
        self.killed += 1


def _enter_watchdog_target(
    stack: ExitStack,
) -> tuple[
    object,
    _Renderer,
    deque[_RendererKill],
    dict[tuple[int, float], _RendererSample],
]:
    renderer = _Renderer()
    kills: deque[_RendererKill] = deque(maxlen=12)
    samples: dict[tuple[int, float], _RendererSample] = {}
    manager = SimpleNamespace(browser_pid=1234, renderer_kills=kills)
    target = SimpleNamespace(crawler_strategy=SimpleNamespace(browser_manager=manager))

    def fake_process(_pid: int) -> SimpleNamespace:
        return SimpleNamespace(
            children=lambda recursive=True: [renderer],
            memory_info=lambda: SimpleNamespace(rss=0),
        )

    def fake_runnable(_pid: int) -> dict[int, int]:
        return {}

    stack.enter_context(patch.object(_POOL, "_RENDERER_SAMPLES", samples))
    stack.enter_context(patch.object(_POOL, "RENDERER_KILLS", {"cpu": 0, "rss": 0}))
    stack.enter_context(patch.object(_POOL.psutil, "Process", fake_process))
    stack.enter_context(patch.object(_POOL, "_runnable_ns_by_tid", fake_runnable))
    return target, renderer, kills, samples


class WatchdogCpuStrideTests(unittest.TestCase):
    def test_cpu_sample_seconds_default_and_validation(self) -> None:
        settings_cls = _UTILS.BrowserWatchdogSettings
        defaults = settings_cls.from_config({})
        self.assertEqual(defaults.interval_seconds, 1.0)
        self.assertEqual(defaults.renderer_cpu_sample_seconds, 5.0)

        loaded = _UTILS.load_config()
        crawler = cast(dict[str, object], loaded["crawler"])
        pool = cast(dict[str, object], crawler["pool"])
        watchdog = cast(dict[str, object], pool["watchdog"])
        self.assertEqual(watchdog["interval_seconds"], 1.0)
        self.assertEqual(watchdog["renderer_cpu_sample_seconds"], 5.0)

        for bad in (0, -1, True, float("inf"), "5"):
            with self.assertRaisesRegex(ValueError, "renderer_cpu_sample_seconds"):
                settings_cls.from_config(
                    {"crawler": {"pool": {"watchdog": {"renderer_cpu_sample_seconds": bad}}}}
                )

    def test_brief_cpu_dip_inside_stride_does_not_reset_sustained_window(self) -> None:
        with ExitStack() as stack:
            target, renderer, kills, samples = _enter_watchdog_target(stack)
            patched_watchdog = _UTILS.BrowserWatchdogSettings.from_config(
                {
                    "crawler": {
                        "pool": {
                            "watchdog": {
                                "interval_seconds": 1.0,
                                "renderer_cpu_sample_seconds": 5.0,
                                "renderer_cpu_seconds": 20.0,
                            }
                        }
                    }
                }
            )
            stack.enter_context(patch.object(_POOL, "WATCHDOG", patched_watchdog))
            identity = (renderer.pid, renderer.create_time())

            _WATCH_RENDERERS(target, 0.0)
            renderer.cpu = 5.0
            _WATCH_RENDERERS(target, 5.0)
            self.assertEqual(samples[identity].over_cpu_since, 0.0)

            # A 0.4 s lull (0.6 cores over [5, 6]) would reset over_cpu_since on a 1 s stride.
            renderer.cpu = 5.6
            _WATCH_RENDERERS(target, 6.0)
            sample = samples[identity]
            self.assertEqual(sample.sampled_at, 5.0)
            self.assertEqual(sample.over_cpu_since, 0.0)
            self.assertEqual(renderer.killed, 0)

            for now, cpu in ((10.0, 9.6), (15.0, 14.6)):
                renderer.cpu = cpu
                _WATCH_RENDERERS(target, now)
                self.assertEqual(samples[identity].over_cpu_since, 0.0)
                self.assertEqual(renderer.killed, 0)

            renderer.cpu = 19.6
            _WATCH_RENDERERS(target, 20.0)
            self.assertEqual(renderer.killed, 1)
            self.assertEqual(_POOL.RENDERER_KILLS, {"cpu": 1, "rss": 0})
            self.assertEqual(len(kills), 1)
            self.assertEqual(kills[0].reason, "cpu")

    def test_rss_limit_still_kills_on_one_second_tick_inside_cpu_stride(self) -> None:
        with ExitStack() as stack:
            target, renderer, kills, samples = _enter_watchdog_target(stack)
            patched_watchdog = _UTILS.BrowserWatchdogSettings.from_config(
                {
                    "crawler": {
                        "pool": {
                            "watchdog": {
                                "interval_seconds": 1.0,
                                "renderer_cpu_sample_seconds": 5.0,
                            }
                        }
                    }
                }
            )
            stack.enter_context(patch.object(_POOL, "WATCHDOG", patched_watchdog))
            identity = (renderer.pid, renderer.create_time())

            _WATCH_RENDERERS(target, 0.0)
            self.assertEqual(renderer.killed, 0)

            renderer.rss = (_POOL.WATCHDOG.renderer_rss_mb + 1) * 1024 * 1024
            _WATCH_RENDERERS(target, 1.0)
            self.assertEqual(renderer.killed, 1)
            self.assertNotIn(identity, samples)
            self.assertEqual(_POOL.RENDERER_KILLS, {"cpu": 0, "rss": 1})
            self.assertEqual(len(kills), 1)
            self.assertEqual(kills[0].reason, "rss")
