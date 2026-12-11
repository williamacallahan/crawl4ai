"""Page content must not break the body-visibility wait.

`<iframe name="body">` (doc.froglogic.com) replaces `document.body` with that
element, so the wait threw "parameter 1 is not of type 'Element'" and every
crawl of such a page failed as an unexplained server fault. A later version read
the element through `Object.getOwnPropertyDescriptor(Document.prototype,
'body').get`, which throws when a page script shadows the `Document` global or
removes that descriptor; those crawls failed with "Cannot read properties of
undefined (reading 'get')". The wait now reads the native accessor through the
document's prototype chain, so neither a named element nor a shadowed global can
change what it measures.
"""

import pytest
from playwright.async_api import async_playwright

from crawl4ai.async_crawler_strategy import BODY_VISIBLE_JS


async def _visible(html: str):
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        try:
            page = await browser.new_page()
            await page.set_content(html)
            return await page.evaluate(f"({BODY_VISIBLE_JS})()")
        finally:
            await browser.close()


@pytest.mark.browser
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "html",
    [
        "<html><body>hi</body></html>",
        '<html><body><iframe name="body" src="about:blank"></iframe></body></html>',
        '<html><body><img name="body"></body></html>',
        '<html><body><iframe name="querySelector"></iframe></body></html>',
        "<html><frameset><frame src=\"about:blank\"></frameset></html>",
    ],
)
async def test_visible_body_is_detected_despite_named_element(html):
    assert await _visible(html) is True


@pytest.mark.browser
@pytest.mark.asyncio
async def test_hidden_body_is_still_reported_hidden():
    assert await _visible('<html><body style="display:none"><img name="body"></body></html>') is False


@pytest.mark.browser
@pytest.mark.asyncio
async def test_visible_body_survives_a_shadowed_document_global():
    assert await _visible(
        "<html><body><script>window.Document = {prototype: {}};</script>hi</body></html>"
    ) is True


@pytest.mark.browser
@pytest.mark.asyncio
async def test_missing_body_accessor_reports_not_visible():
    assert await _visible(
        "<html><body><script>delete Document.prototype.body;</script>hi</body></html>"
    ) is False


@pytest.mark.browser
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "html",
    [
        "<html><body><script>Object.defineProperty(Document.prototype, 'body', "
        "{get() { throw new Error('page'); }});</script>hi</body></html>",
        "<html><body><script>Object.getPrototypeOf = () => { throw new Error('page'); };"
        "</script>hi</body></html>",
    ],
)
async def test_page_replaced_intrinsics_report_not_visible(html):
    assert await _visible(html) is False
