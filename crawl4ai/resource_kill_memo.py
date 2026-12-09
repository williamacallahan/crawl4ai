"""Remember which URLs the resource watchdog just killed a renderer for.

A page that exhausts renderer memory does so on every render, so a client or
lease retry minutes later only SIGKILLs another renderer. The memo lets a
repeat inside the window fail with the original outcome without rendering.
It is per process and bounded.
"""

import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Generic, TypeVar
from urllib.parse import urldefrag

T = TypeVar("T")

DEFAULT_WINDOW_SECONDS = 300.0
MAX_ENTRIES = 512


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
        if self.lookup(url) is not None:
            return
        self._entries[self._key(url)] = (self._clock(), outcome)
        while len(self._entries) > MAX_ENTRIES:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        self._entries.clear()
