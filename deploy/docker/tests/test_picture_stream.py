"""The preview may be lost, but must never replace or delay the result."""

import asyncio
from base64 import b64decode
from io import BytesIO
import json

from aiohttp import web
from PIL import Image
import pytest
import pytest_asyncio
from prometheus_client import REGISTRY

from auth import create_access_token
import crawler_pool
import utils

pytestmark = [pytest.mark.asyncio, pytest.mark.browser]
PAGE = '<main><h1>Field notes from the coast</h1><p>Observations from a long winter.</p></main>'


@pytest_asyncio.fixture
async def site(monkeypatch, server_module, page_budget):
    monkeypatch.setattr(utils, 'ALLOW_INTERNAL_URLS', True)
    monkeypatch.setattr(server_module, 'redis', None)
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
        if request.path == '/oversize':
            return web.Response(text=PAGE + '<!--' + 'x' * (8 * 1024 * 1024) + '-->', content_type='text/html')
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
            '/landing': PAGE + '<p id="landed">The new document is ready.</p>',
            '/consent': PAGE + '<dialog open style="position:fixed;inset:0;width:100%;height:100%;margin:0">'
                '<button onclick="this.remove()">Accept cookies</button></dialog>',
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
                 preview_seen=None, disconnect_after=None, response_headers=None):
    body = {'urls': [url], 'crawler_config': config or {}, 'result_fields': fields}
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
            if stall == 'slow' and not chunks:
                await asyncio.sleep(5.2)
            elif stall == 'error' and json.loads(chunk).get('type') == 'preview':
                raise OSError('preview write failed')
            elif stall and json.loads(chunk).get('type', 'result') == stall:
                await asyncio.Event().wait()
            chunks.append(chunk)
            if preview_seen and json.loads(chunk).get('type') == 'preview':
                preview_seen.set()

    token = create_access_token({'sub': 'picture-stream-test'})
    async with asyncio.timeout(12):
        await app({
            'type': 'http', 'asgi': {'version': '3.0', 'spec_version': '2.4'},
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


@pytest.mark.parametrize('path', ['/replace', '/oversize'])
async def test_result_invalidates_preview(server_module, site, path):
    config = {'max_retries': 0}
    if path == '/replace':
        config.update(wait_for='css:#landed', wait_for_timeout=6000)
    first, result, end = map(json.loads, await stream(
        server_module.app, site[0] + path, config=config, preview_seen=site[2],
    ))
    assert first['type'] == 'preview' and result['preview_void'] is True
    assert result['success'] is (path == '/replace')
    if path == '/replace':
        assert result['redirected_url'] == site[0] + '/landing'
    assert end == {'status': 'completed'}


@pytest.mark.parametrize('path', ['/consent', '/override', '/splash', '/filter', '/white', '/modern', '/mask', '/clip'])
async def test_no_preview_for_unpainted_or_covered_text(server_module, site, path):
    result, end = map(json.loads, await stream(server_module.app, site[0] + path))
    assert end == {'status': 'completed'}
    if path == '/consent':
        assert '<button' in result['html']


async def test_slow_reader_loses_only_preview(server_module, site):
    def drops():
        return REGISTRY.get_sample_value('crawl4ai_previews_total', {'reason': 'backpressure'}) or 0

    before = drops()
    result, end = map(json.loads, await stream(server_module.app, site[0] + '/history', stall='preview'))
    assert result['success'] and end == {'status': 'completed'}
    assert drops() == before + 1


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


async def test_disconnect_before_first_picture_releases_page(server_module, site, page_budget):
    chunks = await stream(server_module.app, site[0] + '/wait', disconnect_after=site[1])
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
