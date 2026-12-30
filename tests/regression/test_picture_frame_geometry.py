import pytest
from playwright.async_api import async_playwright

from crawl4ai.picture_measurement import evaluate, isolated_world, picture_script


@pytest.mark.browser
@pytest.mark.asyncio
async def test_preview_waits_for_heading_and_ancestor_opacity():
    async with async_playwright() as driver, await driver.chromium.launch(args=['--no-sandbox']) as browser:
        page = await browser.new_page(viewport={'width': 1280, 'height': 900})
        await page.route('https://picture.test/', lambda route: route.fulfill(
            content_type='text/html',
            body='<main><h1>A readable <span>title</span></h1><p>Content is already painted.</p></main>',
        ))
        await page.goto('https://picture.test/')
        await page.screenshot()
        await page.wait_for_function("performance.getEntriesByName('first-contentful-paint').length > 0", timeout=5000)
        await page.evaluate("""() => {
            document.querySelector('main').style.opacity = .8;
            document.querySelector('h1').style.opacity = .9;
        }""")
        qualifies = picture_script('picture_preview')
        assert await page.evaluate(qualifies, 250) == 'heading_fade'
        await page.evaluate("document.querySelector('main').style.opacity = 1")
        assert await page.evaluate(qualifies, 250) == 'heading_fade'
        await page.evaluate("""() => {
            document.querySelector('h1').style.opacity = 1;
            document.querySelector('h1 span').style.opacity = .7;
        }""")
        assert await page.evaluate(qualifies, 250) == 'heading_fade'
        await page.evaluate("document.querySelector('h1 span').style.opacity = 1")
        verdict = await page.evaluate(qualifies, 250)
        assert isinstance(verdict, list) and verdict[0] == 'eligible' and len(verdict) == 5
        _, left, top, right, bottom = verdict
        assert 0 <= left < right <= 1 and 0 <= top < bottom <= 1
        await page.set_content('<h1 style="margin:0">Heading halfway through an opening animation</h1>'
                               '<div style="position:fixed;inset:0 auto 0 0;width:150px;background:black"></div>')
        assert isinstance(await page.evaluate(qualifies, 250), str)
        await page.set_content('<h1 style="margin-top:300px">Clear heading behind an opening animation</h1>'
                               '<div style="position:fixed;inset:0;z-index:10;clip-path:inset(0 0 85% 0);background:black"></div>')
        assert isinstance(await page.evaluate(qualifies, 250), str)
        for style in ['color:transparent', 'position:absolute;top:1000px', '-webkit-text-fill-color:transparent']:
            await page.set_content(f'<body><p style="{style}">Long but not painted</p></body>')
            assert isinstance(await page.evaluate(qualifies, 250), str)
        await page.set_content('<body>' + '<i></i>' * 5000 + '<p>Beyond the sample</p></body>')
        assert isinstance(await page.evaluate(qualifies, 250), str)


@pytest.mark.browser
@pytest.mark.asyncio
async def test_preview_distinguishes_splashes_from_backgrounds():
    title = '<h1>Visible heading text</h1>'
    main = f'<main>{title}</main>'
    fixed = 'position:fixed;inset:0;pointer-events:none;'
    dark = f'<div style="{fixed}background:#000">Logo</div>'
    background = '<div style="position:absolute;inset:0;pointer-events:none;background:url(data:,x) #abc"></div>'
    covered = {
        'splash': main + dark,
        'before static': dark + main,
        'raised': f'<div style="{fixed}z-index:9;background:black"></div><main style="position:relative">{title}</main>',
        'modern splash': main + f'<div style="{fixed}background:oklch(.1 0 0);color:white">Logo</div>',
        'near opaque': main + f'<div style="{fixed}background:rgba(0,0,0,.98);color:white">Logo</div>',
        'late sibling': main + '<i></i>' * 500 + dark,
        'negative layer': background + f'<main style="position:relative;z-index:-1">{title}</main>',
        **{pseudo: f'<style>.s::{pseudo}{{content:"";position:absolute;inset:0;background:black}}</style>'
                   f'{main}<div class=s style="{fixed}">.</div>' for pseudo in ('before', 'after')},
        **{style: f'<main style="{style}">{title}</main>' for style in (
            'filter:opacity(0)', 'color:oklch(.1 0 0 / 0)', 'color:oklch(1 0 0)', 'color:white',
            'clip-path:inset(100%)', 'mask-image:linear-gradient(transparent,transparent)',
            'opacity:.5', 'color:transparent',
        )},
    }
    painted = {
        'background behind': background + f'<main style="position:relative">{title}</main>',
        'hidden menu': '<nav style="opacity:0;pointer-events:none;position:absolute;inset:0">'
                       '<div style="background:white;height:500px">Menu</div></nav>' + main,
        'modern text': f'<main style="color:oklch(.1 0 337)">{title}</main>',
        'dark': f'<main style="background:oklch(.2 .05 250);color:oklch(.98 0 0)">{title}</main>',
    }
    async with async_playwright() as driver, await driver.chromium.launch(args=['--no-sandbox']) as browser:
        page = await browser.new_page(viewport={'width': 1440, 'height': 900})
        await page.route('https://picture.test/', lambda route: route.fulfill(content_type='text/html', body=main))
        await page.goto('https://picture.test/')
        await page.wait_for_function("performance.getEntriesByName('first-contentful-paint').length > 0", timeout=5000)
        session = await page.context.new_cdp_session(page)
        world = await isolated_world(session)
        check = f"({picture_script('picture_preview')})(250)"
        failures = {}
        for name, html in {**covered, **painted}.items():
            await page.evaluate('html => document.body.innerHTML = html', html)
            verdict = await evaluate(session, world, check)
            if (isinstance(verdict, list) and verdict[0] == 'eligible') != (name in painted):
                failures[name] = verdict
        assert not failures
        # A site's menu can hold more nodes than are read for words; the headline after it is still found.
        menu = '<nav>' + '<div><a>Reviews</a></div>' * 1500 + '</nav>'
        await page.evaluate('html => document.body.innerHTML = html', f'<div style="height:60px;overflow:hidden">{menu}</div>{main}')
        verdict = await evaluate(session, world, check)
        assert isinstance(verdict, list) and verdict[0] == 'eligible' and verdict[2] * 900 > 40
        await page.evaluate("document.querySelector('h1').style.opacity = .5")
        assert await evaluate(session, world, check) == 'heading_fade'
        await page.evaluate('''() => {
            performance.now = () => 0;
            document.body.innerHTML = '<h1>Visible words</h1>' + '<i></i>'.repeat(20000);
        }''')
        assert await evaluate(session, world, check) == 'limit'


@pytest.mark.browser
@pytest.mark.asyncio
@pytest.mark.parametrize('width,height,scale,eligible', [
    (1279, 900, 1, False), (1280, 899, 1, False), (720, 500, 2, True),
])
async def test_preview_checks_device_pixel_viewport_before_capture(width, height, scale, eligible):
    async with async_playwright() as driver, await driver.chromium.launch(args=['--no-sandbox']) as browser:
        page = await browser.new_page(viewport={'width': width, 'height': height}, device_scale_factor=scale)
        await page.route('https://picture.test/', lambda route: route.fulfill(
            content_type='text/html',
            body='<main><h1>Readable title at the top of the page</h1></main><div style="height:2000px"></div>',
        ))
        await page.goto('https://picture.test/')
        await page.wait_for_function("performance.getEntriesByName('first-contentful-paint').length > 0", timeout=5000)
        qualifies = picture_script('picture_preview')
        verdict = await page.evaluate(qualifies, 250)
        if eligible:
            assert isinstance(verdict, list) and verdict[0] == 'eligible'
            assert await page.evaluate('() => { scrollTo(0, 1000); return scrollY }') == 1000
            assert await page.evaluate(qualifies, 250) == 'scrolled'
        else:
            assert verdict == 'viewport_too_small'
