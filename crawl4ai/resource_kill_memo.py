"""Remember which URLs the resource watchdog just killed a renderer for.

A page that exhausts renderer memory does so on every render, so a client or
lease retry minutes later only SIGKILLs another renderer. The memo lets a
repeat inside the window fail with the original outcome without rendering.
It is per process and bounded. Only network pages are remembered: ``raw:`` and
``file:`` URLs carry the caller's own content rather than naming a site, so a
repeat is not evidence that the next one exhausts a renderer, and a raw payload
is not a key (two payloads sharing a prefix before their first ``#`` would
collide).
"""

import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar
from urllib.parse import urldefrag

from .browser_manager import RendererCrashTelemetry, RendererKill

T = TypeVar("T")

DEFAULT_WINDOW_SECONDS = 300.0
MAX_ENTRIES = 512
_NETWORK_PREFIXES = ("http://", "https://", "view-source:")


@dataclass(frozen=True)
class KilledRender:
    """What a replay reads from a kill; never the exception, whose traceback holds page state."""

    kill: RendererKill
    telemetry: RendererCrashTelemetry | None
    failure_telemetry: dict[str, object] | None


class ResourceKillMemo(Generic[T]):
    def __init__(
        self,
        window_seconds: float = DEFAULT_WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.window_seconds = window_seconds
        self._clock = clock
        self._entries: OrderedDict[str, tuple[float, T]] = OrderedDict()

    @staticmethod
    def _key(url: str) -> str:
        return urldefrag(url)[0]

    def lookup(self, url: str) -> T | None:
        if not url.startswith(_NETWORK_PREFIXES):
            return None
        key = self._key(url)
        entry = self._entries.get(key)
        if entry is None:
            return None
        if self._clock() - entry[0] >= self.window_seconds:
            del self._entries[key]
            return None
        return entry[1]

    def record(self, url: str, outcome: T) -> None:
        """Remember a kill; a repeat inside the window keeps the first one's expiry."""
        if not url.startswith(_NETWORK_PREFIXES):
            return
        now = self._clock()
        # Entries are appended in expiry order, so the expired ones are the oldest.
        while self._entries and now - next(iter(self._entries.values()))[0] >= self.window_seconds:
            self._entries.popitem(last=False)
        key = self._key(url)
        if key in self._entries:
            return
        self._entries[key] = (now, outcome)
        while len(self._entries) > MAX_ENTRIES:
            self._entries.popitem(last=False)

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
