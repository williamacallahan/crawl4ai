"""Read the renderer's own DOM APIs, not replacements installed by page scripts."""

from functools import lru_cache
from playwright.async_api import CDPSession

from .js_snippet import load_js_script


@lru_cache(maxsize=2)
def picture_script(name: str) -> str:
    return f'({load_js_script(name)})({load_js_script("picture_visibility")})'


async def isolated_world(session: CDPSession) -> int:
    frame = (await session.send('Page.getFrameTree'))['frameTree']['frame']
    world = await session.send('Page.createIsolatedWorld', {'frameId': frame['id']})
    return world['executionContextId']


async def evaluate(session: CDPSession, world: int, expression: str, *, timeout_ms: int | None = None):
    reply = await session.send('Runtime.evaluate', {
        'expression': expression, 'contextId': world, 'returnByValue': True,
        **({'timeout': timeout_ms} if timeout_ms else {}),
    })
    if 'exceptionDetails' in reply:
        raise RuntimeError('Document measurement failed')
    return reply['result']['value']
