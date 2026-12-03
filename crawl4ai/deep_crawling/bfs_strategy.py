# bfs_deep_crawl_strategy.py
import asyncio
import logging
from collections import deque
from datetime import datetime
from itertools import chain
from typing import AsyncGenerator, Optional, Set, Dict, List, Tuple, Any, Callable, Awaitable, Union
from urllib.parse import urlparse, urljoin, urldefrag

from ..models import TraversalStats
from .filters import FilterChain
from .scorers import URLScorer
from . import DeepCrawlStrategy  
from ..types import AsyncWebCrawler, CrawlerRunConfig, CrawlResult, RunManyReturn
from ..utils import normalize_url_for_deep_crawl, efficient_normalize_url_for_deep_crawl
from math import inf as infinity

class BFSDeepCrawlStrategy(DeepCrawlStrategy):
    """
    Breadth-First Search deep crawling strategy.
    
    Core functions:
      - arun: Main entry point; splits execution into batch or stream modes.
      - link_discovery: Extracts, filters, and (if needed) scores the outgoing URLs.
      - can_process_url: Validates URL format and applies the filter chain.
    """
    def __init__(
        self,
        max_depth: int,
        filter_chain: FilterChain = FilterChain(),
        url_scorer: Optional[URLScorer] = None,
        include_external: bool = False,
        score_threshold: float = -infinity,
        max_pages: int = infinity,
        logger: Optional[logging.Logger] = None,
        # Optional resume/callback parameters for crash recovery
        resume_state: Optional[Dict[str, Any]] = None,
        on_state_change: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
        # Optional cancellation callback - checked before each URL is processed
        should_cancel: Optional[Callable[[], Union[bool, Awaitable[bool]]]] = None,
    ):
        self.max_depth = max_depth
        self.filter_chain = filter_chain
        self.url_scorer = url_scorer
        self.include_external = include_external
        self.score_threshold = score_threshold
        self.max_pages = max_pages
        # self.logger = logger or logging.getLogger(__name__)
        # Ensure logger is always a Logger instance, not a dict from serialization
        if isinstance(logger, logging.Logger):
            self.logger = logger
        else:
            # Create a new logger if logger is None, dict, or any other non-Logger type
            self.logger = logging.getLogger(__name__)
        self.stats = TraversalStats(start_time=datetime.now())
        self._cancel_event = asyncio.Event()
        self._pages_crawled = 0
        # Store for use in arun methods
        self._resume_state = resume_state
        self._on_state_change = on_state_change
        self._should_cancel = should_cancel
        self._last_state: Optional[Dict[str, Any]] = None

    async def can_process_url(self, url: str, depth: int) -> bool:
        """
        Validates the URL and applies the filter chain.
        For the start URL (depth 0) filtering is bypassed.
        """
        try:
            parsed = urlparse(url)
            if not parsed.scheme or not parsed.netloc:
                raise ValueError("Missing scheme or netloc")
            if parsed.scheme not in ("http", "https"):
                raise ValueError("Invalid scheme")
            if "." not in parsed.netloc:
                raise ValueError("Invalid domain")
        except Exception as e:
            self.logger.warning(f"Invalid URL: {url}, error: {e}")
            return False

        if depth != 0 and not await self.filter_chain.apply(url):
            return False

        return True

    def cancel(self) -> None:
        """
        Cancel the crawl. Thread-safe, can be called from any context.

        The crawl will stop before processing the next URL. The current URL
        being processed (if any) will complete before the crawl stops.
        """
        self._cancel_event.set()

    @property
    def cancelled(self) -> bool:
        """
        Check if the crawl was/is cancelled. Thread-safe.

        Returns:
            True if the crawl has been cancelled, False otherwise.
        """
        return self._cancel_event.is_set()

    async def _check_cancellation(self) -> bool:
        """
        Check if crawl should be cancelled.

        Handles both internal cancel flag and external should_cancel callback.
        Supports both sync and async callbacks.

        Returns:
            True if crawl should be cancelled, False otherwise.
        """
        if self._cancel_event.is_set():
            return True

        if self._should_cancel:
            try:
                # Handle both sync and async callbacks
                result = self._should_cancel()
                if asyncio.iscoroutine(result):
                    result = await result

                if result:
                    self._cancel_event.set()
                    self.stats.end_time = datetime.now()
                    return True
            except Exception as e:
                # Fail-open: log warning and continue crawling
                self.logger.warning(f"should_cancel callback error: {e}")

        return False

    async def link_discovery(
        self,
        result: CrawlResult,
        source_url: str,
        current_depth: int,
        visited: Set[str],
        next_level: List[Tuple[str, Optional[str]]],
        depths: Dict[str, int],
    ) -> None:
        """
        Extracts links from the crawl result, validates and scores them, and
        prepares the next level of URLs.
        Each valid URL is appended to next_level as a tuple (url, parent_url)
        and its depth is tracked.
        """            
        next_depth = current_depth + 1
        if next_depth > self.max_depth:
            return

        # If we've reached the max pages limit, don't discover new links
        remaining_capacity = self.max_pages - self._pages_crawled
        if remaining_capacity <= 0:
            self.logger.info(f"Max pages limit ({self.max_pages}) reached, stopping link discovery")
            return

        # Get internal links and, if enabled, external links.
        links = result.links.get("internal", [])
        if self.include_external:
            links += result.links.get("external", [])

        valid_links = []
        
        # First collect all valid links
        for link in links:
            url = link.get("href")
            # Strip URL fragments to avoid duplicate crawling
            # base_url = url.split('#')[0] if url else url
            url_key = normalize_url_for_deep_crawl(url, source_url)
            if not url_key or url_key in visited:
                continue
            base_url = urldefrag(urljoin(source_url, url.strip()))[0]
            if not await self.can_process_url(url_key, next_depth):
                self.stats.urls_skipped += 1
                continue

            # Score the URL if a scorer is provided
            score = self.url_scorer.score(url_key) if self.url_scorer else 0
            
            # Skip URLs with scores below the threshold
            if score < self.score_threshold:
                self.logger.debug(f"URL {url} skipped: score {score} below threshold {self.score_threshold}")
                self.stats.urls_skipped += 1
                continue

            visited.add(url_key)
            valid_links.append((base_url, score))
        
        # If we have more valid links than capacity, sort by score and take the top ones
        if len(valid_links) > remaining_capacity:
            if self.url_scorer:
                # Sort by score in descending order
                valid_links.sort(key=lambda x: x[1], reverse=True)
            
        # Process the final selected links. Child scores are used only for
        # filtering/sorting above; each page's own score is attached to its own
        # CrawlResult in _arun_batch/_arun_stream, never onto the parent here.
        for url, _score in valid_links:
            next_level.append((url, source_url))
            depths[url] = next_depth

    def _start_traversal(
        self, start_url: str,
    ) -> Tuple[deque[Tuple[str, Optional[str]]], Set[str], Dict[str, int]]:
        self._cancel_event = asyncio.Event()
        if not self._resume_state:
            self._pages_crawled = 0
            start_key = normalize_url_for_deep_crawl(start_url, start_url)
            return deque([(start_url, None)]), {start_key} if start_key else set(), {start_url: 0}

        pending = deque(
            (entry["url"], entry["parent_url"])
            for entry in self._resume_state.get("pending", [])
        )
        # BFS uses visited to deduplicate scheduled links, including the restored frontier.
        visited = {
            key
            for url in chain(self._resume_state.get("visited", []), (url for url, _ in pending))
            if (key := normalize_url_for_deep_crawl(url, url))
        }
        self._pages_crawled = self._resume_state.get("pages_crawled", 0)
        return pending, visited, dict(self._resume_state.get("depths", {}))

    def _take_level_batch(
        self, pending: deque[Tuple[str, Optional[str]]], depths: Dict[str, int],
    ) -> Dict[str, Optional[str]]:
        remaining = self.max_pages - self._pages_crawled
        depth = depths.get(pending[0][0], 0)
        batch: Dict[str, Optional[str]] = {}
        # Checkpoints can contain deferred siblings followed by newly discovered children.
        while pending and len(batch) < remaining and depths.get(pending[0][0], 0) == depth:
            url, parent = pending.popleft()
            batch[url] = parent
        return batch

    async def _save_checkpoint(
        self, pending: deque[Tuple[str, Optional[str]]], visited: Set[str],
        depths: Dict[str, int], *, dispatched: Optional[Dict[str, Optional[str]]] = None,
    ) -> None:
        if self._on_state_change:
            # A dispatched page with no recorded result still belongs to the frontier.
            frontier = chain(dispatched.items(), pending) if dispatched else pending
            state = {
                "strategy_type": "bfs",
                "visited": list(visited),
                "pending": [{"url": url, "parent_url": parent} for url, parent in frontier],
                "depths": depths.copy(),
                "pages_crawled": self._pages_crawled,
                "cancelled": self._cancel_event.is_set(),
            }
            self._last_state = state
            await self._on_state_change(state)

    async def _run_level_slices(
        self, pending: deque[Tuple[str, Optional[str]]], depths: Dict[str, int],
        crawler: AsyncWebCrawler, config: CrawlerRunConfig, *, stream: bool,
    ) -> AsyncGenerator[Tuple[Dict[str, Optional[str]], RunManyReturn], None]:
        from ..async_webcrawler import _default_dispatcher

        dispatcher = None
        while pending and not self._cancel_event.is_set():
            if self._pages_crawled >= self.max_pages:
                self.logger.info(f"Max pages limit ({self.max_pages}) reached, stopping crawl")
                break

            if await self._check_cancellation():
                self.logger.info("Crawl cancelled by user")
                break

            depth = depths.get(pending[0][0], 0)
            batch = self._take_level_batch(pending, depths)
            batch_config = config.clone(deep_crawl_strategy=None, stream=stream)
            # A failed slice can leave capacity for same-depth siblings. Keep its backoff.
            if dispatcher is None and pending and depths.get(pending[0][0], 0) == depth:
                dispatcher = _default_dispatcher(batch_config)
            dispatch_options = {"dispatcher": dispatcher} if dispatcher is not None else {}
            yield batch, await crawler.arun_many(
                urls=list(batch), config=batch_config, **dispatch_options,
            )
            if pending and depths.get(pending[0][0], 0) != depth:
                dispatcher = None

    async def _arun_batch(
        self,
        start_url: str,
        crawler: AsyncWebCrawler,
        config: CrawlerRunConfig,
    ) -> List[CrawlResult]:
        """
        Batch (non-streaming) mode:
        Processes one BFS level at a time, then yields all the results.
        """
        pending, visited, depths = self._start_traversal(start_url)

        results: List[CrawlResult] = []

        async for batch, batch_results in self._run_level_slices(pending, depths, crawler, config, stream=False):
            for result in batch_results:
                url = result.url
                depth = depths.get(url, 0)
                result.metadata = result.metadata or {}
                result.metadata["depth"] = depth
                result.metadata["parent_url"] = batch.pop(url, None)
                if self.url_scorer:
                    result.metadata["score"] = self.url_scorer.score(url)
                results.append(result)

                # Only discover links from successful crawls
                if result.success:
                    # Increment pages crawled per URL for accurate state tracking
                    self._pages_crawled += 1

                    next_level: List[Tuple[str, Optional[str]]] = []
                    await self.link_discovery(result, url, depth, visited, next_level, depths)
                    pending.extend(next_level)
                await self._save_checkpoint(pending, visited, depths, dispatched=batch)

        if self._cancel_event.is_set():
            await self._save_checkpoint(pending, visited, depths)

        return results

    async def _arun_stream(
        self,
        start_url: str,
        crawler: AsyncWebCrawler,
        config: CrawlerRunConfig,
    ) -> AsyncGenerator[CrawlResult, None]:
        """
        Streaming mode:
        Processes one BFS level at a time and yields results immediately as they arrive.
        """
        pending, visited, depths = self._start_traversal(start_url)

        async for batch, stream_gen in self._run_level_slices(pending, depths, crawler, config, stream=True):
            # Keep track of processed results for this batch
            results_count = 0
            try:
                async for result in stream_gen:
                    url = result.url
                    depth = depths.get(url, 0)
                    result.metadata = result.metadata or {}
                    result.metadata["depth"] = depth
                    result.metadata["parent_url"] = batch.pop(url, None)
                    if self.url_scorer:
                        result.metadata["score"] = self.url_scorer.score(url)

                    results_count += 1
                    if result.success:
                        self._pages_crawled += 1
                        next_level: List[Tuple[str, Optional[str]]] = []
                        await self.link_discovery(result, url, depth, visited, next_level, depths)
                        pending.extend(next_level)
                    await self._save_checkpoint(pending, visited, depths, dispatched=batch)
                    yield result
            finally:
                close = getattr(stream_gen, "aclose", None)
                if close is not None:
                    await close()

            # If we didn't get results back (e.g. due to errors), avoid getting stuck in an infinite loop
            # by considering these URLs as visited but not counting them toward the max_pages limit
            if results_count == 0 and batch:
                self.logger.warning(f"No results returned for {len(batch)} URLs, marking as visited")

        if self._cancel_event.is_set():
            await self._save_checkpoint(pending, visited, depths)

    async def shutdown(self) -> None:
        """Signal cancellation and record the end of the crawl."""
        self.cancel()
        self.stats.end_time = datetime.now()

    def export_state(self) -> Optional[Dict[str, Any]]:
        """
        Export current crawl state for external persistence.

        Note: This returns the last captured state. For real-time state,
        use the on_state_change callback.

        Returns:
            Dict with strategy state, or None if no state captured yet.
        """
        return self._last_state
