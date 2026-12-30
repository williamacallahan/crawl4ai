"""The preview may be lost, but must never replace or delay the result."""

import asyncio
from base64 import b64decode
from dataclasses import replace
from io import BytesIO
import json

from aiohttp import web
from PIL import Image
from playwright.async_api import CDPSession, Page
import pytest
import pytest_asyncio
from prometheus_client import REGISTRY

from auth import create_access_token
import crawler_pool
import utils
from crawl4ai import picture_stream
from crawl4ai.async_crawler_strategy import AsyncPlaywrightCrawlerStrategy

pytestmark = [pytest.mark.asyncio, pytest.mark.browser]
PAGE = '<main><h1>Field notes from the coast</h1><p>Observations from a long winter.</p></main>'


@pytest_asyncio.fixture
async def site(monkeypatch, server_module, page_budget):
    monkeypatch.setattr(utils, 'ALLOW_INTERNAL_URLS', True)
    monkeypatch.setattr(server_module, 'redis', None)
    # These tests assert transport and geometry, not the renderer's CPU time on shared CI.
    load_preview = picture_stream.picture_script
    monkeypatch.setattr(picture_stream, 'picture_script', lambda name: f'() => ({load_preview(name)})(250)')
    monkeypatch.setattr(picture_stream, '_OBSERVATION_ATTEMPTS', 36)
    monkeypatch.setattr(picture_stream, '_BUDGET_MISSES', 4)
    arrivals = asyncio.Event()
    preview_seen = asyncio.Event()

    async def document(request):
        arrivals.set()
        if request.path == '/wait':
            await asyncio.Event().wait()  # Disconnect while navigation is still waiting for its first response.
        if request.path == '/next':
            await asyncio.wait_for(preview_seen.wait(), 5)
            return web.Response(text='ready')
        if request.path == '/pdf':
            pdf = BytesIO()
            Image.new('RGB', (10, 10)).save(pdf, format='PDF')
            return web.Response(body=pdf.getvalue(), content_type='application/pdf')
        if request.path == '/failed':
            return web.Response(status=403, text='Access denied', content_type='text/html')
        if request.path in ('/large', '/oversize'):
            size = 8 if request.path == '/oversize' else 4
            return web.Response(text=PAGE + '<!--' + 'x' * (size * 1024 * 1024) + '-->', content_type='text/html')
        pages = {
            '/blank': '<main></main>',
            '/late': PAGE + '<script>setTimeout(()=>document.body.style.background="green",2200)</script>',
            '/splash': PAGE + '<div style="position:fixed;inset:0;background:black;pointer-events:none"></div>',
            '/filter': '<main style="filter:opacity(0)">' + PAGE + '</main>',
            '/white': '<main style="color:white">' + PAGE + '</main>',
            '/modern': '<main style="color:oklch(.5 .1 200 / 0)">' + PAGE + '</main>',
            '/mask': '<main style="mask-image:linear-gradient(transparent,transparent)">' + PAGE + '</main>',
            '/clip': '<main style="clip-path:inset(100%)">' + PAGE + '</main>',
            '/replace': PAGE + '<script>fetch("/next").then(() => location.replace("/landing"))</script>',
            '/reopen': PAGE + '''<script>fetch('/next').then(() => {
                document.open();
                document.write(`<!doctype html><main>
                    <h1 id="landed">The new document is ready.</h1>
                    <p>The field team returned to the coast in June to record changes in the salt marsh.</p>
                    <p>They found new beds of cordgrass and fewer patches of standing water.</p>
                </main>`);
                document.close();
            })</script>''',
            '/landing': PAGE + '<p id="landed">The new document is ready.</p>',
            '/scrolled': '<div style="height:1000px"></div>' + PAGE + '<div style="height:1000px"></div>'
                '<script>scrollTo(0, 1000)</script>',
            '/consent': PAGE + '<dialog open style="position:fixed;inset:0;width:100%;height:100%;margin:0">'
                '<button onclick="this.remove()">Accept cookies</button></dialog>',
            '/endless': PAGE + '<img src="/wait">',
            '/slot': '<div class="ad-slot" style="height:1000px"></div>' + PAGE,
            '/insists': PAGE + '''<script>fetch('/next').then(() => document.body.insertAdjacentHTML('beforeend',
                '<div id="landed" style="position:fixed;inset:0;background:white">Please allow ads. <a>Contact support</a></div>'))</script>''',
            '/partly': PAGE + '<div style="position:fixed;inset:150px 0 0;background:white">Please allow ads.</div>',
            '/loading': '<main><h1>Loading</h1></main>',
            '/override': '<script>window.getComputedStyle=()=>({opacity:1});'
                'Document.prototype.elementFromPoint=()=>document.body</script>'
                '<main style="opacity:0"><h1>Invisible title</h1></main>',
            '/history': PAGE + '<script>history.replaceState(null, "", "#same");document.documentElement.className="show--consent"</script>',
        }
        return web.Response(text='<!doctype html><body>' + pages.get(request.path, PAGE), content_type='text/html')

    app = web.Application()
    app.router.add_get('/{path}', document)
    runner = web.AppRunner(app, shutdown_timeout=.1)
    await runner.setup()
    await web.TCPSite(runner, '127.0.0.1', 0).start()
    try:
        yield f'http://127.0.0.1:{runner.addresses[0][1]}', arrivals, preview_seen
    finally:
        await crawler_pool.close_all()
        await runner.cleanup()


async def stream(app, url, *, preview=True, config=None, stall=False, fields=None,
                 preview_seen=None, disconnect_after=None, response_headers=None,
                 browser_config=None, spec_version='2.3', on_end=None, before_result_write=None):
    body = {'urls': [url], 'crawler_config': config or {}, 'result_fields': fields,
            'browser_config': browser_config or {}}
    if preview:
        body['picture_stream'] = {}
    pending = True
    disconnected = disconnect_after if disconnect_after is not None else asyncio.Event()
    chunks = []

    async def receive():
        nonlocal pending
        if pending:
            pending = False
            return {'type': 'http.request', 'body': json.dumps(body).encode()}
        await disconnected.wait()
        return {'type': 'http.disconnect'}

    async def send(message):
        if message['type'] == 'http.response.start':
            assert message['status'] == 200
            if response_headers is not None:
                response_headers.update(message['headers'])
        elif chunk := message.get('body'):
            record = json.loads(chunk)
            kind = record.get('type', record.get('status', 'result'))
            if kind == 'result' and before_result_write is not None:
                await before_result_write()
            if stall == 'slow' and not chunks:
                await asyncio.sleep(5.2)
            elif stall == 'drain' and kind == 'result':
                # Model one large ASGI write whose transport drains continuously.
                drained = bytearray()
                segment_size = (len(chunk) + 7) // 8
                for offset in range(0, len(chunk), segment_size):
                    await asyncio.sleep(.8)
                    drained.extend(chunk[offset:offset + segment_size])
                chunk = bytes(drained)
            elif stall == 'slow-preview' and kind == 'preview':
                await asyncio.sleep(.25)
            elif stall == 'error' and kind == 'preview':
                raise OSError('preview write failed')
            elif stall == kind:
                await asyncio.Event().wait()
            chunks.append(chunk)
            if preview_seen and kind == 'preview':
                preview_seen.set()
        elif not message.get('more_body', False) and on_end is not None:
            on_end()

    token = create_access_token({'sub': 'picture-stream-test'})
    async with asyncio.timeout(18):
        await app({
            'type': 'http', 'asgi': {'version': '3.0', 'spec_version': spec_version},
            'http_version': '1.1', 'method': 'POST', 'scheme': 'http',
            'path': '/crawl/stream', 'raw_path': b'/crawl/stream', 'query_string': b'',
            'root_path': '', 'server': ('localhost', 80), 'client': ('127.0.0.1', 80),
            'headers': [(b'content-type', b'application/json'), (b'authorization', f'Bearer {token}'.encode())],
        }, receive, send)
    return chunks


@pytest.mark.parametrize('path', ['/normal', '/failed', '/pdf', '/archive', '/blank'])
async def test_same_result_bytes(server_module, site, monkeypatch, path):
    import api
    import archive_transport

    url = site[0] + path
    if path == '/archive':
        url = 'https://web.archive.org/web/example'

        async def archived_page(redis, config, address, *, include_headers):
            return {'url': address, 'initialStatus': 200, 'status': 200, 'responseHeaders': {}, 'body': PAGE}

        monkeypatch.setattr(archive_transport, 'fetch', archived_page)
    # Compare the bytes clients receive, holding volatile process telemetry fixed
    # and projecting out per-run timestamps, dispatch UUIDs and response dates.
    monkeypatch.setattr(api, '_get_memory_mb', lambda: 12.5)
    options = dict(fields=['url', 'success', 'status_code', 'redirected_url', 'markdown', 'error_message'],
                   config={'screenshot': True, 'max_retries': 0})
    ordinary_headers, preview_headers = {}, {}
    ordinary = await stream(server_module.app, url, preview=False, response_headers=ordinary_headers, **options)
    observed = await stream(server_module.app, url, response_headers=preview_headers, **options)
    assert ordinary_headers[b'content-type'] == b'application/x-ndjson'
    assert b'x-accel-buffering' not in ordinary_headers
    assert preview_headers.pop(b'x-accel-buffering') == b'no'
    assert preview_headers == ordinary_headers
    assert len(ordinary) == 2 and ordinary[-1] == b'{"status": "completed"}'
    if path == '/normal':
        first = json.loads(observed.pop(0))
        assert list(first) == ['type', 'mime_type', 'image_base64']
        assert first['type'] == 'preview' and first['mime_type'] == 'image/webp'
        raw = b64decode(first['image_base64'])
        assert len(raw) <= 128 * 1024
        with Image.open(BytesIO(raw)) as image:
            assert (image.format, image.size) == ('WEBP', (1280, 900))
    assert observed == ordinary


@pytest.mark.parametrize('path', ['/replace', '/reopen', '/oversize'])
async def test_result_invalidates_preview(server_module, site, path):
    config = {'max_retries': 0}
    if path != '/oversize':
        config.update(wait_for='css:#landed', wait_for_timeout=6000)
    first, result, end = map(json.loads, await stream(
        server_module.app, site[0] + path, config=config, preview_seen=site[2],
    ))
    assert first['type'] == 'preview'
    assert result['success'] is (path != '/oversize'), result.get('error_message')
    if path == '/replace':
        assert result['redirected_url'] == site[0] + '/landing'
    if path == '/reopen':
        assert result['status_code'] == 200, result.get('error_message')
        assert 'The new document is ready.' in result['html']
        assert result['redirected_url'] == site[0] + '/reopen'
    assert end == {'status': 'completed'}
    assert result.get('preview_void') is True


async def test_ad_slots_leave_both_pictures_but_not_the_page_text(server_module, site):
    first, result, _ = map(json.loads, await stream(server_module.app, site[0] + '/slot', config={
        'screenshot': True, 'force_viewport_screenshot': True, 'screenshot_format': 'webp',
    }))
    assert first['type'] == 'preview' and result['html'].count('style=') == 1
    for picture in (first['image_base64'], result['screenshot']):
        with Image.open(BytesIO(b64decode(picture))) as image:
            # The heading stands where the slot was.
            assert min(image.convert('L').crop((0, 0, 640, 120)).tobytes()) < 100


@pytest.mark.parametrize('stalls', ['load', 'screenshot'])
async def test_a_slow_finished_picture_does_not_cost_the_early_one(server_module, site, monkeypatch, stalls):
    if stalls == 'screenshot':
        async def never(*_args, **_kwargs):
            await asyncio.Event().wait()
        monkeypatch.setattr(AsyncPlaywrightCrawlerStrategy, 'take_screenshot_naive', never)
    first, result, end = map(json.loads, await stream(server_module.app, site[0] + '/endless', config={
        'wait_until': 'domcontentloaded', 'page_timeout': 5000, 'max_retries': 0,
        'screenshot': True, 'force_viewport_screenshot': True, 'screenshot_only_payload': True,
    }))
    assert first['type'] == 'preview' and end == {'status': 'completed'}
    assert result['success'], result.get('error_message')
    assert 'preview_void' not in result and (result['screenshot'] is None) is (stalls == 'screenshot')


async def test_a_preview_survives_slow_ad_restore_and_stalled_final_picture(server_module, site, monkeypatch):
    measuring, restoring, final_started = asyncio.Event(), asyncio.Event(), asyncio.Event()
    send, wait_for_load = CDPSession.send, Page.wait_for_load_state

    async def slow_restore(session: CDPSession, method: str, params: dict[str, object] | None = None):
        reply = await send(session, method, params)
        expression = params.get('expression') if params else None
        if method == 'Runtime.evaluate' and isinstance(expression, str) and '"restore": true' in expression:
            await measuring.wait()
            restoring.set()
            await asyncio.sleep(.25)
        return reply

    async def wait_during_restore(page, state=None, *, timeout=None):
        await wait_for_load(page, state, timeout=timeout)
        if state == 'domcontentloaded' and timeout == 5:
            measuring.set()
            await restoring.wait()

    async def stalled_screenshot(*_args, **_kwargs):
        final_started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(CDPSession, 'send', slow_restore)
    monkeypatch.setattr(Page, 'wait_for_load_state', wait_during_restore)
    monkeypatch.setattr(AsyncPlaywrightCrawlerStrategy, 'take_screenshot_naive', stalled_screenshot)
    records = list(map(json.loads, await stream(server_module.app, site[0] + '/slot', config={
        'page_timeout': 2000, 'max_retries': 0, 'delay_before_return_html': 0,
        'screenshot': True, 'force_viewport_screenshot': True, 'screenshot_wait_for': .2,
    })))
    assert restoring.is_set() and final_started.is_set(), records[0].get('error_message')
    assert records[0].get('type') == 'preview', records[0].get('error_message')
    _, result, end = records
    assert result['success'] and 'Field notes from the coast' in result['html']
    assert result['screenshot'] is None and end == {'status': 'completed'}


@pytest.mark.parametrize('page_timeout', [1500, 5000])
async def test_an_early_picture_that_hangs_does_not_hold_up_the_crawl(server_module, site, monkeypatch, page_timeout):
    from contextlib import asynccontextmanager
    from crawl4ai import picture_stream

    @asynccontextmanager
    async def never(*_args, **_kwargs):
        await asyncio.Event().wait()
        yield False
    monkeypatch.setattr(picture_stream, 'ad_slots_hidden', never)
    monkeypatch.setattr(picture_stream, '_CAPTURE_S', 60)
    result, end = map(json.loads, await stream(server_module.app, site[0] + '/plain', config={
        'wait_until': 'domcontentloaded', 'page_timeout': page_timeout, 'max_retries': 0, 'delay_before_return_html': .3,
        'screenshot': True, 'force_viewport_screenshot': True,
    }))
    assert end == {'status': 'completed'} and result['success'] and result['screenshot']


async def test_a_notice_the_page_insists_on_is_not_sent_as_its_picture(server_module, site):
    first, result, _ = map(json.loads, await stream(server_module.app, site[0] + '/insists', preview_seen=site[2], config={
        'screenshot': True, 'force_viewport_screenshot': True, 'wait_for': 'css:#landed', 'wait_for_timeout': 6000,
    }))
    assert first['type'] == 'preview' and 'preview_void' not in result
    assert result['success'] and result['screenshot'] is None


@pytest.mark.parametrize('path', ['/consent', '/partly', '/loading', '/override', '/splash', '/filter', '/white', '/modern', '/mask', '/clip'])
async def test_no_preview_for_unpainted_or_covered_text(server_module, site, path):
    result, end = map(json.loads, await stream(server_module.app, site[0] + path))
    assert end == {'status': 'completed'}
    if path == '/consent':
        assert '<button' in result['html']


@pytest.mark.parametrize('path,viewport', [
    ('/scrolled', {}),
    ('/normal', {'viewport_width': 1200, 'viewport_height': 900}),
    ('/normal', {'viewport_width': 1280, 'viewport_height': 800}),
])
async def test_no_preview_outside_top_viewport(server_module, site, path, viewport):
    result, end = map(json.loads, await stream(server_module.app, site[0] + path, browser_config=viewport))
    assert result['success'] and end == {'status': 'completed'}


@pytest.mark.parametrize('stall', ['preview', 'slow-preview'])
async def test_slow_reader_loses_only_preview(server_module, site, stall):
    def drops():
        return REGISTRY.get_sample_value('crawl4ai_previews_total', {'reason': 'backpressure'}) or 0

    before = drops()
    result, end = map(json.loads, await stream(server_module.app, site[0] + '/history', stall=stall))
    assert result['success'] and end == {'status': 'completed'}
    assert drops() == before + 1


async def test_progressively_drained_result_reaches_completion(server_module, site, monkeypatch):
    monkeypatch.setitem(server_module.config['limits'], 'wall_clock_s', 16)
    chunks = await stream(server_module.app, site[0] + '/large', stall='drain')
    assert chunks and json.loads(chunks[-1]) == {'status': 'completed'}
    result = json.loads(chunks[-2])
    assert result['success'] and 'x' * (4 * 1024 * 1024) in result['html']


async def test_pipelined_ordinary_result_cannot_inherit_preview(server_module, site):
    async with asyncio.TaskGroup() as tasks:
        ordinary = None

        def start_next_request():
            nonlocal ordinary
            # Uvicorn schedules the next pipelined request from the final send.
            ordinary = tasks.create_task(stream(server_module.app, site[0] + '/failed', preview=False))

        first, result, end = map(json.loads, await stream(
            server_module.app, site[0] + '/normal', on_end=start_next_request,
        ))
        assert first['type'] == 'preview' and result['success'] and end == {'status': 'completed'}
        assert ordinary is not None
    result, end = map(json.loads, ordinary.result())
    assert result['status_code'] == 403 and 'preview_void' not in result
    assert end == {'status': 'completed'}


async def test_stalled_preview_result_does_not_block_another_crawl(server_module, site, monkeypatch, page_budget):
    monkeypatch.setattr(crawler_pool, 'ADMISSION', replace(crawler_pool.ADMISSION, admission_wait_seconds=.5))
    monkeypatch.setattr(crawler_pool, 'ADMISSION_SEM', asyncio.BoundedSemaphore(1))
    monkeypatch.setattr(crawler_pool, 'MAX_BROWSER_INSTANCES', 1)
    writing, resume = asyncio.Event(), asyncio.Event()

    async def pause_result():
        writing.set()
        await resume.wait()

    # Occupy the other replica slot. The next crawl also needs a different
    # browser config, so it can only replace an idle browser in the one-entry pool.
    with await page_budget.acquire(0):
        async with asyncio.TaskGroup() as requests:
            stalled = requests.create_task(stream(server_module.app, site[0] + '/normal',
                                                   before_result_write=pause_result))
            try:
                async with asyncio.timeout(10):
                    await writing.wait()
                    second = await stream(server_module.app, site[0] + '/other', preview=False,
                                          browser_config={'viewport_width': 1500})
                records = list(map(json.loads, second))
                assert len(records) == 2 and records[0]['success'], records
                assert records[0]['url'] == site[0] + '/other'
                assert records[1] == {'status': 'completed'}
                assert not stalled.done()
            finally:
                resume.set()
    picture, result, end = map(json.loads, stalled.result())
    assert picture['type'] == 'preview' and result['success'] and 'preview_void' not in result
    assert end == {'status': 'completed'}


async def test_stalled_result_cannot_extend_crawl_deadline(server_module, site, monkeypatch, page_budget):
    monkeypatch.setitem(server_module.config['limits'], 'wall_clock_s', 2)
    async with asyncio.timeout(3):
        chunks = await stream(server_module.app, site[0] + '/normal', stall='result',
                              config={'delay_before_return_html': .5})
    assert len(chunks) == 1 and json.loads(chunks[0])['type'] == 'preview'
    leases = [await page_budget.acquire(0) for _ in range(page_budget.max_pages)]
    for lease in leases:
        lease.close()


async def test_memory_pressure_times_out_before_navigation(server_module, site, monkeypatch, page_budget):
    from crawl4ai import async_dispatcher

    monkeypatch.setattr(async_dispatcher, 'get_true_memory_usage_percent', lambda: 99)
    monkeypatch.setitem(server_module.config['limits'], 'wall_clock_s', 1)
    chunks = await stream(server_module.app, site[0] + '/normal')
    assert not site[1].is_set()
    assert len(chunks) == 1 and json.loads(chunks[0])['status_code'] == 504
    leases = [await page_budget.acquire(0) for _ in range(page_budget.max_pages)]
    for lease in leases:
        lease.close()


async def test_preview_error_identifies_the_request_without_losing_the_result(server_module, site, caplog):
    result, end = map(json.loads, await stream(server_module.app, site[0] + '/normal', stall='error'))
    assert result['success'] and end == {'status': 'completed'}
    assert 'Preview failed request_id=req_' in caplog.text and 'host=127.0.0.1 error=OSError' in caplog.text


@pytest.mark.parametrize('preview,spec_version', [(True, '2.4'), (True, '2.3'), (False, '2.3')])
async def test_disconnect_before_first_body_releases_page(server_module, site, page_budget, preview, spec_version):
    chunks = await stream(server_module.app, site[0] + '/wait', disconnect_after=site[1],
                          preview=preview, spec_version=spec_version)
    assert chunks == []
    leases = [await page_budget.acquire(0) for _ in range(page_budget.max_pages)]
    for lease in leases:
        lease.close()


async def test_ordinary_stream_waits_for_a_slow_reader(server_module, site):
    result, end = map(json.loads, await stream(server_module.app, site[0] + '/normal', preview=False, stall='slow'))
    assert result['success'] and end == {'status': 'completed'}


@pytest.mark.parametrize('preview', [False, True])
async def test_screenshot_wait_is_additional(server_module, site, preview):
    chunks = await stream(server_module.app, site[0] + '/late', preview=preview,
                          config={'screenshot': True, 'screenshot_wait_for': 2})
    with Image.open(BytesIO(b64decode(json.loads(chunks[-2])['screenshot']))) as image:
        assert image.getpixel((600, 800)) == (0, 128, 0)


async def test_server_can_disable_previews(server_module, site, monkeypatch):
    monkeypatch.setitem(server_module.config['crawler'], 'previews_enabled', False)
    result, end = map(json.loads, await stream(server_module.app, site[0] + '/normal'))
    assert result['success'] and end == {'status': 'completed'}
