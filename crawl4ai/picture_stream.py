"""One best-effort observation of the ordinary crawl's main document."""

import asyncio
import logging
from base64 import b64decode, b64encode
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, nullcontext
from contextvars import ContextVar
from io import BytesIO
from urllib.parse import urlsplit
from uuid import uuid4

from PIL import Image
from playwright.async_api import CDPSession, Response

from .browser_budget import page_deadline
from .picture_measurement import evaluate, isolated_world, picture_script
from .picture_slots import ad_slots_hidden


_OBSERVATION_ATTEMPTS = 24
_BUDGET_MISSES = 2
# A picture takes about a tenth of a second. The crawl gives one this long to finish before it is given up.
_CAPTURE_S = 1.5
_TURN_S = .5
# Verdicts that hiding an ad or a notice cannot change.
_NOT_YET = {'no_frame', 'scrolled', 'viewport_too_small', 'limit'}
# Looks to let pass after hiding them was not enough: doing it on each one would slow the page.
_LOOKS_BETWEEN = 3


def _thumbnail(encoded: str, ink: list[float]) -> str | None:
    # CDP clip temporarily resizes a live page. Crop the captured pixels instead.
    with Image.open(BytesIO(b64decode(encoded))) as image:
        if image.width < 1280 or image.height < 900 or image.width * image.height > 4_000_000:
            return None
        frame = image.crop((0, 0, 1280, 900))
        # Whatever paints over the page, readable text leaves contrast where it was measured.
        left, top, right, bottom = (
            min(limit, max(0, int(position * size)))
            for position, size, limit in zip(ink, image.size * 2, frame.size * 2)
        )
        if left >= right or top >= bottom:
            return None
        low, high = frame.crop((left, top, right, bottom)).convert('L').getextrema()
        if high - low < 32:
            return None
        if image.size != frame.size:
            output = BytesIO()
            frame.save(output, 'WEBP', quality=55, method=1)
            encoded = b64encode(output.getvalue()).decode('ascii')
        return encoded if len(encoded) <= 4 * (128 * 1024 // 3) else None


class Preview:
    def __init__(self, write: Callable[[str], Awaitable[None]], request_id: str):
        self.request_id = request_id
        self.host = None
        self.write: Callable[[str], Awaitable[None]] | None = write
        self.task: asyncio.Task | None = None
        self.reason = 'no_document'
        self._layout = asyncio.Lock()

    def navigate(self, session: CDPSession, response: Response, *, hide_ads: bool = False, hide_consent: bool = False) -> None:
        if self.task is not None:
            self.invalidate()  # The dispatcher retried with another page.
        elif self.write is not None and response.ok and (
            response.headers.get('content-type', '').partition(';')[0].lower() == 'text/html'
        ):
            self.host = urlsplit(response.url).hostname
            self.task = asyncio.create_task(self._capture(session, hide_ads, hide_consent), name='crawl-preview')

    def invalidate(self) -> None:
        self.stop()
        if self.reason == 'sent':
            self.reason = 'replaced'

    @asynccontextmanager
    async def undisturbed(self):
        """The page as it is, for what reads its layout: nothing is out of the way for a picture meanwhile."""
        deadline = page_deadline.get()
        left = _TURN_S if deadline is None else (deadline - asyncio.get_running_loop().time()) / 10
        try:
            async with asyncio.timeout(max(0, min(_TURN_S, left))):
                await self._layout.acquire()
        except TimeoutError:
            await self.finish()
            await self._layout.acquire()
        try:
            yield
        finally:
            self._layout.release()

    async def finish(self) -> None:
        # Once the document check passes, let restoration and delivery finish.
        if self.reason == 'captured' and self.task is not None:
            await asyncio.wait((self.task,))
        self.stop()

    def stop(self) -> None:
        self.write = None
        if self.task is not None and not self.task.done():
            self.task.cancel()

    async def _capture(self, session: CDPSession, hide_ads: bool, hide_consent: bool) -> None:
        try:
            def document_changed(event):
                if 'parentId' not in event['frame']:
                    self.invalidate()

            # Real document replacement, including document.open(), but not history.replaceState.
            await session.send('Page.enable')
            session.on('Page.frameNavigated', document_changed)
            session.on('Page.documentOpened', document_changed)
            # Let the initial navigation burst run first. Only this side task waits.
            await asyncio.sleep(.15)
            world = await isolated_world(session)
            # A context number can be reused across a renderer swap. Verify a
            # document-local marker on both sides of the compositor read.
            marker = uuid4().hex
            await evaluate(session, world, f'globalThis.previewId = "{marker}"')
            candidate = f'({picture_script("picture_preview")})()'
            limits = hide_from = 0
            for look in range(_OBSERVATION_ATTEMPTS):
                verdict = await evaluate(session, world, candidate)
                self.reason, *ink = verdict if isinstance(verdict, list) else [verdict]
                if self.reason == 'eligible' or (hide_ads and look >= hide_from and self.reason not in _NOT_YET):
                    hide_from = look + _LOOKS_BETWEEN
                    hiding = ad_slots_hidden(session, world, consent=hide_consent) if hide_ads else nullcontext(False)
                    async with self._layout, asyncio.timeout(_CAPTURE_S), hiding as covered:
                        if covered is not False:
                            self.reason = 'covered' if covered else 'not_judged'
                        elif hide_ads:
                            verdict = await evaluate(session, world, candidate)
                            self.reason, *ink = verdict if isinstance(verdict, list) else [verdict]
                        if self.reason == 'eligible':
                            self.reason = 'capture_interrupted'
                            image = (await session.send('Page.captureScreenshot', {
                                'format': 'webp', 'quality': 55, 'captureBeyondViewport': False,
                            }))['data']
                            verdict = await evaluate(session, world,
                                f'globalThis.previewId === "{marker}" ? {candidate} : "changed_during_capture"')
                            reason = verdict[0] if isinstance(verdict, list) else verdict
                            self.reason = 'captured' if reason == 'eligible' else reason
                            break
                if self.reason == 'viewport_too_small':
                    return
                if self.reason == 'limit':
                    limits += 1
                    if limits == _BUDGET_MISSES:
                        return
                await asyncio.sleep(.075)
            else:
                return
            if self.reason != 'captured':
                return
            image = await asyncio.to_thread(_thumbnail, image, ink)
            if image is None:
                self.reason = 'unusable_image'
                return
            if self.write is not None:
                self.reason = 'backpressure'
                async with asyncio.timeout(0):  # Never wait for a slow reader.
                    await self.write(image)
                self.reason = 'sent'
        except TimeoutError:
            return  # The reason says which wait it was.
        except Exception as error:
            # A browser, encoder or transport failure must not change the crawl.
            self.reason = 'failed'
            logging.getLogger(__name__).warning(
                'Preview failed request_id=%s host=%s error=%s', self.request_id, self.host, type(error).__name__)


active_preview: ContextVar[Preview | None] = ContextVar('active_preview', default=None)
