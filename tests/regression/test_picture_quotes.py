import pytest
from playwright.async_api import async_playwright

from crawl4ai.picture_measurement import picture_script


@pytest.mark.browser
@pytest.mark.asyncio
async def test_quote_rectangles_use_viewport_pixels_and_exclude_covered_words():
    async with async_playwright() as driver, await driver.chromium.launch(args=['--no-sandbox']) as browser:
        page = await browser.new_page(viewport={'width': 320, 'height': 240})
        await page.set_content('''<style>
          body { margin: 0; height: 1300px; font: 18px monospace; }
          main { position: absolute; top: 500px; left: 6px; }
          aside { position: fixed; pointer-events: none; background: white; left: 0; top: 70px; height: 34px; width: 150px; }
          p { margin: 0; }
        </style><main><p>First<span>second</span><br>third</p><p style="margin-top:40px">Covered words</p></main><aside></aside>''')
        await page.evaluate('scrollTo(0, 514)')
        geometry = await page.evaluate(picture_script('picture_quotes'), ['First\nsecond third', 'Covered words'])
        assert geometry[0]['status'] == 'found'
        assert all(0 <= y < 240 and y + height <= 240 for _, y, _, height in geometry[0]['rects'])
        assert geometry[1]['status'] == 'outside'


@pytest.mark.browser
@pytest.mark.asyncio
async def test_normal_screenshot_reports_only_stable_geometry():
    from base64 import b64decode
    from io import BytesIO
    from PIL import Image
    from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig
    from crawl4ai.async_configs import Provenance

    config = CrawlerRunConfig.load({
        'screenshot': True, 'screenshot_only_payload': True,
        'screenshot_quotes': ['Precise words across lines', 'Covered words', 'echo', 'absent'],
    }, provenance=Provenance.UNTRUSTED)
    browser = BrowserConfig(viewport_width=400, viewport_height=300, device_scale_factor=2,
                            headless=True, extra_args=['--no-sandbox'])
    markup = '''raw:<!doctype html><style>
        p {width:150px;margin:0;font:18px monospace} aside {position:fixed;top:66px;left:0;
        background:white;width:220px;height:38px;pointer-events:none}
        </style><p>Precise words across lines</p><p style="margin-top:16px">Covered words</p>
        <aside></aside><div>echo echo</div><script>Range.prototype.getClientRects=()=>[]</script>'''
    async with AsyncWebCrawler(config=browser) as crawler:
        result = (await crawler.arun(markup, config=config))[0].model_dump()
        with Image.open(BytesIO(b64decode(result['screenshot']))) as picture:
            assert result['pixel_width'] == picture.width == 800
            hit, covered, repeated, missing = result['quotes']
            assert [q['status'] for q in result['quotes']] == ['found', 'outside', 'ambiguous', 'missing']
            assert len(hit['rects']) >= 2
            for x, y, w, h in hit['rects']:
                assert x >= 16 and x + w <= 300 and y + h <= 120
                assert picture.crop((x, y, x + w, y + h)).convert('L').getextrema()[0] < 40
        moving = markup + '<style>@keyframes shift {to{margin-left:20px}} p{animation:shift .4s infinite}</style>'
        result = (await crawler.arun(moving, config=config))[0].model_dump()
        assert result['pixel_width'] == 800 and not any(q.get('rects') for q in result['quotes'])


@pytest.mark.browser
@pytest.mark.asyncio
async def test_uncertain_appearance_or_document_coverage_is_unavailable():
    async with async_playwright() as driver, await driver.chromium.launch(args=['--no-sandbox']) as browser:
        page = await browser.new_page()
        cases = [
            '<p style="color:oklch(.5 .1 200)">Quoted sentence</p>',
            '<p style="color:lab(30 10 10)">Quoted sentence</p>',
            '<p style="color:white">Quoted sentence</p>',
            '<div style="transform:translateX(0)"><p>Quoted sentence</p></div>',
            '<a href="#">Quoted <b>sentence</b></a>',
            '<iframe srcdoc="Quoted sentence"></iframe>',
            '<p>Quoted sentence</p><iframe srcdoc="Quoted sentence"></iframe>',
            '<div id=h></div><script>h.attachShadow({mode:"open"}).innerHTML="Quoted sentence"</script>',
        ]
        for html in cases:
            await page.set_content('<!doctype html><body>' + html)
            [match] = await page.evaluate(picture_script('picture_quotes'), ['Quoted sentence'])
            assert match == {'status': 'unavailable'}, html


@pytest.mark.browser
@pytest.mark.asyncio
async def test_refused_screenshot_never_matches_a_quote():
    from aiohttp import web
    from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig

    async def denied(request):
        return web.Response(status=403, text='<h1>Access denied by policy</h1>', content_type='text/html')

    app = web.Application()
    app.router.add_get('/', denied)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, '127.0.0.1', 0).start()
    try:
        async with AsyncWebCrawler(config=BrowserConfig(extra_args=['--no-sandbox'])) as crawler:
            config = CrawlerRunConfig(screenshot=True, screenshot_quotes=['Access denied by policy'])
            result = (await crawler.arun(f'http://127.0.0.1:{runner.addresses[0][1]}/', config=config))[0]
            assert not result.success and result.screenshot
            assert result.quotes[0].status == 'unavailable' and not result.quotes[0].rects
    finally:
        await runner.cleanup()
