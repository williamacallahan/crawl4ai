"""Only publish geometry measured across the same, unchanged viewport capture."""

import asyncio
from base64 import b64decode
from io import BytesIO
import json
import logging
from PIL import Image
from playwright.async_api import CDPSession, Page

from .models import CrawlResult, QuoteLocation
from .picture_measurement import evaluate, isolated_world, picture_script


class QuoteCapture:
    def __init__(self, session: CDPSession, quotes: list[str]):
        self.session = session
        self.quotes = quotes
        self.locations: list[QuoteLocation] | None = None

    async def screenshot(self, page: Page) -> bytes:
        try:
            async with asyncio.timeout(.3):
                world = await isolated_world(self.session)
                locate = f'''[location.href, scrollX, scrollY, innerWidth, innerHeight, devicePixelRatio,
                              ({picture_script('picture_quotes')})({json.dumps(self.quotes)})]'''
                before = await evaluate(self.session, world, f'''
                    globalThis.stable = true;
                    globalThis.changes = new MutationObserver(() => stable = false);
                    changes.observe(document, {{attributes:true, childList:true, characterData:true, subtree:true}});
                    addEventListener('scroll', () => stable = false, {{once:true, capture:true}});
                    {locate}''')
        except Exception as error:
            logging.getLogger(__name__).warning('Quote measurement unavailable: %s', type(error).__name__)
            before = None

        screenshot = await page.screenshot(full_page=False)
        if before and before[-1]:
            try:
                async with asyncio.timeout(.3):
                    after = await evaluate(self.session, world, f'changes.disconnect(); stable && {locate}')
                width, height, scale, matches = before[3:]
                with Image.open(BytesIO(screenshot)) as image:
                    if before == after and [width * scale, height * scale] == list(image.size):
                        self.locations = [QuoteLocation.model_validate(match) for match in matches]
            except Exception as error:
                logging.getLogger(__name__).warning('Quote layout unconfirmed: %s', type(error).__name__)
        return screenshot


def attach_quotes(result: CrawlResult, quotes: list[str], locations: list[QuoteLocation] | None = None):
    # Cached and stitched full-page images have no single verifiable viewport.
    if quotes and result.screenshot:
        with Image.open(BytesIO(b64decode(result.screenshot))) as image:
            result.pixel_width = image.width
        result.quotes = locations if locations and result.success else [QuoteLocation(status='unavailable') for _ in quotes]
