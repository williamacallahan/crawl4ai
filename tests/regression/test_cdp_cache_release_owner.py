"""A late release by a replaced CDP connection's user must not close its replacement.

acquire() drops a dead cached connection and caches a new one at the same
address with one reference. The old user's later release() used to decrement
and close that new entry (upstream unclecode/crawl4ai fe9669fa).
"""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from crawl4ai.browser_manager import _CDPConnectionCache

ENDPOINT = "http://cdp-owner.invalid:9222"


def _fake_driver(browser):
    driver = MagicMock(stop=AsyncMock())
    driver.chromium.connect_over_cdp = AsyncMock(return_value=browser)
    return driver


def _fake_browser(connected=True):
    return MagicMock(close=AsyncMock(), is_connected=MagicMock(return_value=connected))


@pytest.fixture(autouse=True)
def _empty_cache():
    _CDPConnectionCache._cache.pop(ENDPOINT, None)
    yield
    _CDPConnectionCache._cache.pop(ENDPOINT, None)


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
