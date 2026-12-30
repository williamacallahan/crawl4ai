"""Takes a picture without the room left by blocked ads, and leaves the page as it was."""

import asyncio
from contextlib import asynccontextmanager, suppress
import json
import logging
from uuid import uuid4

from playwright.async_api import CDPSession, Page

from .js_snippet import load_js_script
from .picture_measurement import evaluate, isolated_world


# The browser itself stops a page too large to judge; its picture then keeps its slots.
_BUDGET_MS = 400


@asynccontextmanager
async def ad_slots_hidden(session: CDPSession, world: int, *, consent: bool):
    """Yields whether a notice the page insists on still covers it, with everything else out of the way.

    None means the page could not be judged, and stands as it was.
    """
    token = uuid4().hex
    script = f"({load_js_script('hide_ad_slots')})"
    try:
        covered = None
        try:
            async with asyncio.timeout(1):
                options = json.dumps({'token': token, 'consent': consent})
                covered = await evaluate(session, world, f'{script}({options})', timeout_ms=_BUDGET_MS)
        except Exception as error:
            logging.getLogger(__name__).warning('Picture keeps its ad slots: %s', type(error).__name__)
        yield covered
    finally:
        with suppress(Exception):
            async with asyncio.timeout(.3):
                options = json.dumps({'token': token, 'restore': True})
                await evaluate(session, world, f'{script}({options})', timeout_ms=_BUDGET_MS)


@asynccontextmanager
async def page_without_ad_slots(page: Page, *, consent: bool):
    """The same for a page whose browser session the caller does not hold."""
    session = world = None
    try:
        with suppress(Exception):
            async with asyncio.timeout(1):
                session = await page.context.new_cdp_session(page)
                world = await isolated_world(session)
        if world is None:
            yield None
        else:
            async with ad_slots_hidden(session, world, consent=consent) as covered:
                yield covered
    finally:
        if session is not None:
            with suppress(Exception):
                async with asyncio.timeout(.2):
                    await session.detach()
