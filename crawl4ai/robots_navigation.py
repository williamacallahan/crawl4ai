"""Enforce publisher policy before Chromium sends a main-document request."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import NotRequired, TypedDict
from urllib.parse import urlsplit

from playwright.async_api import CDPSession, Error

from .utils import RobotsPolicyRefusal


class _DocumentRequest(TypedDict):
    url: str
    headers: dict[str, str]


class _PausedRequest(TypedDict):
    requestId: str
    request: _DocumentRequest
    frameId: NotRequired[str]


class RobotsNavigation:
    """Keep the browser's navigation and credentials; authorize only the paused URL."""

    def __init__(
        self,
        session: CDPSession,
        can_fetch: Callable[[str, str], Awaitable[bool]],
        user_agent: str,
    ):
        self._session = session
        self._can_fetch = can_fetch
        self._user_agent = user_agent
        self._paused: dict[str, asyncio.Task[None]] = {}
        self._refusal: RobotsPolicyRefusal | None = None
        self._frame_id: str | None = None
        self._closing = False

    async def start(self):
        tree = await self._session.send("Page.getFrameTree")
        self._frame_id = tree["frameTree"]["frame"]["id"]
        await self._session.send("Network.setBypassServiceWorker", {"bypass": True})
        self._session.on("Fetch.requestPaused", self._pause)
        await self._session.send(
            "Fetch.enable", {"patterns": [{"resourceType": "Document", "requestStage": "Request"}]}
        )

    def _pause(self, event: _PausedRequest):
        self._paused[event["requestId"]] = asyncio.create_task(self._settle(event))

    async def _settle(self, event: _PausedRequest):
        request_id = event["requestId"]
        try:
            request = event["request"]
            url = request["url"]
            if (
                not self._closing
                and self._refusal is None
                and event.get("frameId") in (self._frame_id, None)
                and urlsplit(url).scheme in ("http", "https")
            ):
                user_agent = next(
                    (value for key, value in request["headers"].items() if key.lower() == "user-agent"),
                    self._user_agent,
                )
                try:
                    if not await self._can_fetch(url, user_agent):
                        self._record_refusal(RobotsPolicyRefusal.denied())
                except RobotsPolicyRefusal as refusal:
                    self._record_refusal(refusal)
                except Exception:
                    logging.getLogger(__name__).exception("Could not evaluate publisher policy")
                    self._record_refusal(RobotsPolicyRefusal.unavailable())
            if self._closing or self._refusal is not None:
                await self._fail(request_id)
            else:
                await self._session.send("Fetch.continueRequest", {"requestId": request_id})
        except Error:
            # Chromium can retire a pause while the crawl is being torn down.
            self._record_refusal(RobotsPolicyRefusal.unavailable())
        finally:
            self._paused.pop(request_id, None)

    def _record_refusal(self, refusal: RobotsPolicyRefusal):
        if not self._closing and self._refusal is None:
            self._refusal = refusal

    def close_admission(self):
        self._closing = True

    async def _fail(self, request_id: str):
        await self._session.send(
            "Fetch.failRequest", {"requestId": request_id, "errorReason": "BlockedByClient"}
        )

    def raise_if_refused(self):
        if self._refusal is not None:
            raise self._refusal

    async def stop(self):
        # `Fetch.disable` would resume pending requests. Stop the policy reads
        # and fail their request IDs while interception is still enabled.
        self.close_admission()
        pending = tuple(self._paused.items())
        for _, task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*(task for _, task in pending), return_exceptions=True)
        for request_id, _ in pending:
            try:
                await self._fail(request_id)
            except Error:
                # Already continued, failed, or discarded by the closing page.
                continue
            finally:
                self._paused.pop(request_id, None)
        # Leave the closing listener in place until the browser releases this
        # target. A navigation can race the last snapshot of paused requests.
