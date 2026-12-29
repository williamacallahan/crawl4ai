"""One best-effort observation of the ordinary crawl's main document."""

import asyncio
import logging
from base64 import b64decode, b64encode
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from io import BytesIO
from urllib.parse import urlsplit
from uuid import uuid4

from PIL import Image
from playwright.async_api import CDPSession, Response

from .picture_measurement import evaluate, isolated_world, picture_script


_OBSERVATION_ATTEMPTS = 24
_BUDGET_MISSES = 2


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

    def navigate(self, session: CDPSession, response: Response) -> None:
        if self.task is not None:
            self.invalidate()  # The dispatcher retried with another page.
        elif self.write is not None and response.ok and (
            response.headers.get('content-type', '').partition(';')[0].lower() == 'text/html'
        ):
            self.host = urlsplit(response.url).hostname
            self.task = asyncio.create_task(self._capture(session), name='crawl-preview')

    def invalidate(self) -> None:
        self.stop()
        if self.reason == 'sent':
            self.reason = 'replaced'

    def stop(self) -> None:
        self.write = None
        if self.task is not None and not self.task.done():
            self.task.cancel()

    async def _capture(self, session: CDPSession) -> None:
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
            limits = 0
            for _ in range(_OBSERVATION_ATTEMPTS):
                verdict = await evaluate(session, world, candidate)
                self.reason, *ink = verdict if isinstance(verdict, list) else [verdict]
                if self.reason == 'eligible':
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
            self.reason = 'capture_interrupted'
            image = (await session.send('Page.captureScreenshot', {
                'format': 'webp', 'quality': 55, 'captureBeyondViewport': False,
            }))['data']
            image = await asyncio.to_thread(_thumbnail, image, ink)
            if image is None:
                self.reason = 'unusable_image'
                return
            verdict = await evaluate(session, world,
                f'globalThis.previewId === "{marker}" ? {candidate} : "changed_during_capture"')
            self.reason = verdict[0] if isinstance(verdict, list) else verdict
            if self.reason == 'eligible' and self.write is not None:
                async with asyncio.timeout(0):  # Never wait for a slow reader.
                    await self.write(image)
                self.reason = 'sent'
        except TimeoutError:
            self.reason = 'backpressure'
        except Exception as error:
            # A browser, encoder or transport failure must not change the crawl.
            self.reason = 'failed'
            logging.getLogger(__name__).warning(
                'Preview failed request_id=%s host=%s error=%s', self.request_id, self.host, type(error).__name__)


active_preview: ContextVar[Preview | None] = ContextVar('active_preview', default=None)
