"""A late release by a replaced CDP connection's user must not close its replacement.

acquire() drops a dead cached connection and caches a new one at the same
address with one reference. The old user's later release() used to decrement
and close that new entry (upstream unclecode/crawl4ai fe9669fa).
"""
import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from crawl4ai import BrowserConfig
from crawl4ai.browser_manager import BrowserManager, _CDPConnectionCache

ENDPOINT = "http://cdp-owner.invalid:9222"


def _fake_driver(browser):
    driver = MagicMock(stop=AsyncMock())
    driver.chromium.connect_over_cdp = AsyncMock(return_value=browser)
    return driver


def _fake_browser(connected=True):
    return MagicMock(close=AsyncMock(), is_connected=MagicMock(return_value=connected))


@pytest.fixture(autouse=True)
def _empty_cache():
    _CDPConnectionCache._states.clear()
    yield
    _CDPConnectionCache._states.clear()


async def _acquire(browser):
    driver = _fake_driver(browser)
    with patch("playwright.async_api.async_playwright") as factory:
        factory.return_value.start = AsyncMock(return_value=driver)
        _, acquired = await _CDPConnectionCache.acquire(ENDPOINT)
    assert acquired is browser
    return driver


@pytest.mark.asyncio
async def test_late_release_of_replaced_connection_leaves_replacement_usable():
    old_browser, new_browser = _fake_browser(), _fake_browser()
    old_driver = await _acquire(old_browser)
    old_browser.is_connected.return_value = False
    new_driver = await _acquire(new_browser)

    await _CDPConnectionCache.release(ENDPOINT, old_browser)

    assert _CDPConnectionCache._cache[ENDPOINT] == (new_driver, new_browser, 1)
    new_browser.close.assert_not_awaited()
    new_driver.stop.assert_not_awaited()
    old_driver.stop.assert_awaited_once()  # stopped by acquire(), not by release()


@pytest.mark.asyncio
async def test_closing_last_current_borrower_still_cleans_up():
    old_browser, new_browser = _fake_browser(), _fake_browser()
    await _acquire(old_browser)
    old_browser.is_connected.return_value = False
    new_driver = await _acquire(new_browser)
    await _CDPConnectionCache.release(ENDPOINT, old_browser)

    await _CDPConnectionCache.release(ENDPOINT, new_browser)

    assert ENDPOINT not in _CDPConnectionCache._cache
    new_browser.close.assert_awaited_once()
    new_driver.stop.assert_awaited_once()


def _cached_manager():
    return BrowserManager(
        BrowserConfig(cdp_url=ENDPOINT, cache_cdp_connection=True), logger=None
    )


@pytest.mark.asyncio
async def test_cancelled_start_never_releases_a_connection_it_did_not_acquire():
    """A start cancelled while waiting for the cache lock holds no reference."""
    replacement, driver = _fake_browser(), MagicMock(stop=AsyncMock())
    _CDPConnectionCache._cache[ENDPOINT] = (driver, replacement, 1)
    starting = _cached_manager()

    async with _CDPConnectionCache._get_lock():
        task = asyncio.create_task(starting.start())
        await asyncio.sleep(0.05)  # parked on the cache lock inside acquire()
        task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert _CDPConnectionCache._cache[ENDPOINT] == (driver, replacement, 1)
    replacement.close.assert_not_awaited()
    driver.stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_overlapping_closes_of_one_manager_release_one_reference():
    """Two closes of A queued together must not consume B's reference."""
    shared, driver = _fake_browser(), MagicMock(stop=AsyncMock())
    _CDPConnectionCache._cache[ENDPOINT] = (driver, shared, 2)
    closing = _cached_manager()
    closing.browser, closing._using_cached_cdp = shared, True

    async with _CDPConnectionCache._get_lock():
        first = asyncio.create_task(closing.close())
        second = asyncio.create_task(closing.close())
        await asyncio.sleep(0.05)
    await asyncio.gather(first, second)

    assert _CDPConnectionCache._cache[ENDPOINT] == (driver, shared, 1)
    shared.close.assert_not_awaited()
    driver.stop.assert_not_awaited()


def test_callers_on_different_event_loops_each_stop_their_own_driver():
    """Entries are per event loop: a second loop never overwrites the first's."""
    both_connecting = threading.Barrier(2)
    both_acquired = threading.Barrier(2)
    stops = []

    def caller():
        async def run():
            browser = _fake_browser()
            driver = MagicMock(stop=AsyncMock())

            async def connect(_url):
                await asyncio.to_thread(both_connecting.wait, 10)
                return browser

            driver.chromium.connect_over_cdp = connect
            with patch("playwright.async_api.async_playwright") as factory:
                factory.return_value.start = AsyncMock(return_value=driver)
                await _CDPConnectionCache.acquire(ENDPOINT)
            await asyncio.to_thread(both_acquired.wait, 10)
            await _CDPConnectionCache.release(ENDPOINT, browser)
            stops.append(driver.stop.await_count)

        asyncio.run(run())

    threads = [threading.Thread(target=caller) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert stops == [1, 1]
