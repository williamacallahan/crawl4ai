"""A picture leaves out the room kept for blocked ads, never a part of the page itself, and leaves the page as it was."""

import asyncio

import pytest
import pytest_asyncio
from playwright.async_api import async_playwright

from crawl4ai.picture_measurement import isolated_world
from crawl4ai.picture_slots import ad_slots_hidden

pytestmark = [pytest.mark.asyncio, pytest.mark.browser]
STORY = '<main><h1>The story</h1><p>What happened on the day.</p></main>'
OVER = 'position:fixed;inset:0;background:white'


class Shown:
    """A page, and what is left of it while its picture is taken."""

    def __init__(self, page, session):
        self.page, self.session = page, session

    async def set(self, body):
        await self.page.evaluate('html => { scrollTo(0, 0); document.body.style.margin = 0; document.body.innerHTML = html }', body)

    async def during(self, look, *, consent=False):
        """Reads the page as its picture shows it: (what `look` returns, whether it is covered)."""
        async with ad_slots_hidden(self.session, await isolated_world(self.session), consent=consent) as covered:
            return await self.page.evaluate(look), covered

    async def text(self, body, **options):
        await self.set(body)
        return await self.during('document.body.innerText', **options)

    async def story_top(self, body):
        await self.set(body)
        return (await self.during("document.querySelector('h1').getBoundingClientRect().top"))[0]


@pytest_asyncio.fixture
async def shown():
    async with async_playwright() as driver, await driver.chromium.launch(args=['--no-sandbox']) as browser:
        page = await browser.new_page(viewport={'width': 1280, 'height': 900})
        await page.route('https://picture.test/**', lambda route: route.fulfill(content_type='text/html', body='<body>'))
        await page.goto('https://picture.test/')
        yield Shown(page, await page.context.new_cdp_session(page))


@pytest.mark.parametrize('slot', [
    '<div class="hero-ad-container" style="height:250px"><div class="ad-unit"></div></div>',
    '<div style="min-height:250px"><div class="AdSlot-styles__Container-sc-1"></div></div>',
    '<div style="height:250px"><div data-ad-type="leaderboard_atf" class="e_Me"></div></div>',
    '<div style="height:250px"><div id="div-gpt-ad-1"><iframe style="width:728px;height:90px"></iframe></div></div>',
    '<div class="ad-slot" style="height:1000px"><iframe name="google_ads_iframe_1" '
    'style="display:block;width:728px;height:90px;border:0;background:linear-gradient(white,white)"></iframe></div>',
    '<style>.x::before{content:"ADVERTISEMENT"}</style><aside style="height:130px"><div class="x"></div></aside>',
    '<div style="height:250px"><span>Advertisement - scroll to continue</span></div>',
    '<div style="height:25px"><span>Advertisement</span></div><div class="ad-slot" style="height:250px"></div>',
    '<div class="ad" style="height:250px"><a href="https://sponsor.test/"><img style="width:970px;height:250px"></a></div>',
    '<div class="ad-container" style="height:250px;background:url(data:,x)"><div id="div-gpt-ad-1"></div></div>',
], ids=['named', 'hashed name', 'attribute', 'network frame', 'network frame with background', 'label drawn by style', 'label', 'label over a slot', 'banner to another site', 'backdrop'])
async def test_an_empty_slot_gives_its_room_to_the_page(shown, slot):
    assert await shown.story_top(slot + STORY) < 60


HEADER = '<header style="position:{}"><nav style="height:50px">News</nav>{}</header>'
AD_ROW = '<div class="ad-slot" style="height:250px"></div>'


@pytest.mark.parametrize('header, below, top', [
    (HEADER.format('fixed;top:0;width:100%', AD_ROW), '<div style="height:300px"></div>', 50),
    (HEADER.format('absolute;top:0;width:100%', AD_ROW), '<div style="min-height:300px"></div>', 50),
    (HEADER.format('fixed;top:0;width:100%', AD_ROW), '<div style="height:200px"></div>', 200),
    (HEADER.format('fixed;top:0;width:100%', AD_ROW), '<div style="height:300px;background:url(data:,x)"></div>', 300),
    (HEADER.format('fixed;top:0;width:100%', AD_ROW), '<div style="height:300px;width:80px"></div>', 300),
    (HEADER.format('fixed;top:0;width:100%', '<div style="height:250px"></div>'), '<div style="height:300px"></div>', 300),
], ids=['height', 'least height', 'another height', 'picture', 'narrow', 'no ad'])
async def test_the_box_that_stands_in_for_a_floating_header_shrinks_with_it(shown, header, below, top):
    body = header + below + STORY.replace('<h1>', '<h1 style="margin:0">')
    assert await shown.story_top(body) == top
    before = "document.querySelector('h1').getBoundingClientRect().top"
    assert await shown.page.evaluate(before) in (200, 300)


@pytest.mark.parametrize('content', [
    '<div class="ad" style="height:100px">Oak desk</div>',
    '<div class="leaderboard-row" style="height:60px">Oak desk</div>',
    '<article><p class="adsninja-injected-repeatable">Oak desk</p></article>',
    '<section class="article-body adsninja-injected-repeatable" style="height:300px">Oak desk</section>',
    '<div><div style="height:55px"><span class="ad">Ad</span></div><b>Oak desk</b></div>',
    '<div class="ads-section" style="height:200px"><h1></h1></div><b>Oak desk</b>',
    '<h2 style="height:120px">Ads</h2><b>Oak desk</b>',
    '<div style="height:120px">Ad revenue rose in June</div><b>Oak desk</b>',
    '<table><tr><td class="leaderboard-rank" style="width:60px;height:60px"></td><td>Oak desk</td></tr></table>',
    '<p style="height:120px">広告収入が増加しました。</p><b>Oak desk</b>',
    '<div style="height:120px">广告收入增长了。</div><b>Oak desk</b>',
    '<div class="leaderboard"><iframe style="width:600px;height:300px" srcdoc="<p>Live scores</p>"></iframe></div><b>Oak desk</b>',
    '<iframe class="leaderboard" style="width:600px;height:300px" src="https://scores.test/"></iframe><b>Oak desk</b>',
    '<div class="leaderboard" style="height:96px"><iframe style="width:600px;height:32px" srcdoc="<p>Live scores</p>"></iframe></div><b>Oak desk</b>',
    '<div><iframe style="width:600px;height:32px" srcdoc="<p>Live scores</p>"></iframe><div class="ad-slot"></div></div><b>Oak desk</b>',
], ids=['classified', 'scores', 'paragraph a network tagged', 'article a network tagged', 'paid story', 'section with its heading still to come', 'heading', 'sentence', 'table cell',
        'Japanese sentence', 'Chinese sentence', 'live scores in a frame', 'frame from another site', 'ticker in a frame', 'ticker beside a slot'])
async def test_words_and_layout_of_the_page_stay(shown, content):
    await shown.set(content + '<hr>')
    look = "[document.body.innerText, document.querySelector('hr').getBoundingClientRect().top]"
    assert (await shown.during(look))[0] == await shown.page.evaluate(look)


@pytest.mark.parametrize('media', [
    '<div class="hero"><img class="block-image-ads" style="width:600px;height:300px"></div>',
    '<div class="ad-gallery"><img style="width:600px;height:300px"></div>',
    '<div class="ad-gallery" style="height:300px;background:url(data:,x)"></div>',
    '<div class="leaderboard"><canvas style="width:600px;height:300px"></canvas></div>',
    '<div class="player" style="height:300px"><video style="width:0;height:0"></video><div class="ad-container"></div></div>',
    '<div class="ad-player" style="height:300px"><video style="width:0;height:0"></video></div>',
    '<div class="lead" style="height:300px;background:url(data:,x)"><div class="ad-slot"></div></div>',
], ids=['lead picture', 'listing pictures', 'listing picture drawn by style', 'chart', 'player with an ad slot', 'player before it starts', 'lead picture drawn by style'])
async def test_pictures_of_the_page_stay(shown, media):
    assert await shown.story_top(media + STORY) >= 300


async def test_a_page_that_arrives_where_only_an_ad_was_is_shown(shown):
    await shown.text('<div id="app"><div class="ad-slot" style="height:250px"></div></div>')
    await shown.page.evaluate('html => document.querySelector("#app").insertAdjacentHTML("beforeend", html)', STORY)
    text, _ = await shown.during('document.body.innerText')
    assert 'The story' in text


@pytest.mark.parametrize('way,goes', [
    ('<button>Continue without supporting</button>', True),
    ('<button class="adblock-close" style="width:20px;height:20px"></button>', True),
    ('<a>Contact support</a>', False),
    ('<a href="/subscribe">Subscribe to continue</a>', False),
    ('<button disabled>Close</button>', False),
    ('<fieldset disabled><button>Close</button></fieldset>', False),
    ('<div inert><button>Close</button></div>', False),
    ('<svg role="button" class="help" width="40" height="40"></svg>', False),
    ('<svg role="button" aria-label="Close" width="40" height="40"><path d="M0 0h40v40H0z"/></svg>', True),
    ('<button style="position:absolute;top:-400px">Close</button>', False),
    ('<button style="display:none">Close</button>', False),
    ('', False),
])
@pytest.mark.parametrize('heading', ['p', 'h1'])
async def test_a_notice_about_blocked_ads_goes_only_if_a_visitor_may_close_it(shown, way, goes, heading):
    text, covered = await shown.text(f'{STORY}<div style="{OVER}"><{heading}>Please disable your ad blocker.</{heading}>{way}</div>')
    assert ('ad blocker' not in text) is goes and covered is not goes


async def test_cookie_notices_go_only_when_asked_and_from_under_an_open_dialog(shown):
    cookies = ('<div class="adthrive-ccpa-modal" style="position:fixed;inset:auto 0 0;height:120px;background:black">'
               'We use cookies.<button>Accept</button></div>')
    assert 'We use cookies.' in (await shown.text(STORY + cookies))[0]
    await shown.set(STORY + cookies + '<dialog>We noticed that ads aren\'t being displayed.<button>Close</button></dialog>')
    await shown.page.evaluate("document.querySelector('dialog').showModal()")
    text, _ = await shown.during('document.body.innerText', consent=True)
    assert 'The story' in text and 'cookies' not in text and 'noticed' not in text


@pytest.mark.parametrize('window', [
    f'<nav style="{OVER}">Privacy choices</nav>',
    '<div style="position:fixed;inset:300px;background:white">Get the best deals in your inbox</div>',
], ids=['menu', 'offer'])
async def test_other_windows_over_the_page_stay(shown, window):
    await shown.set(STORY + window)
    assert (await shown.during('document.body.innerText', consent=True))[0] == await shown.page.evaluate('document.body.innerText')


@pytest.mark.parametrize('anchoring', ['none', 'auto'])
async def test_what_is_being_read_stays_in_place(shown, anchoring):
    ad = '<div class="ad-slot" style="height:800px"></div>'
    article = '<div style="height:1500px">Before</div><b id="quote">Quoted words</b><div style="height:3000px">After</div>'
    # An ad over the article moves it. One in a taller column beside it does not, though the page gets shorter.
    for body, moved in [(ad + article, 800), (f'<div style="display:grid;grid-template-columns:3fr 1fr"><div>{article}</div><div>{ad}<div style="height:5000px">Beside</div></div></div>', 0)]:
        await shown.set(f'<div style="overflow-anchor:{anchoring}">{body}</div>')
        await shown.page.evaluate("document.querySelector('#quote').scrollIntoView({block: 'center'})")
        look = "[Math.round(document.querySelector('#quote').getBoundingClientRect().top), Math.round(scrollY)]"
        before = await shown.page.evaluate(look)
        await shown.page.evaluate('() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))')
        (top, scrolled), _ = await shown.during(look)
        assert abs(top - before[0]) <= 1 and abs(scrolled - before[1] + moved) <= 1
        await shown.page.evaluate('() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))')
        assert await shown.page.evaluate(look) == before


@pytest.mark.parametrize('slot', ['<div class="ad-slot" style="height:1000px"></div>', '<iframe class="ad-slot" style="display:block;border:0;width:900px;height:1000px"></iframe>'], ids=['box', 'frame'])
@pytest.mark.parametrize('below,moved', [('<svg id="seen" width="800" height="900" style="display:block"></svg>', 1000), ('<div id="seen" style="height:900px;background:tan"></div>', 0)], ids=['picture', 'nothing to hold on to'])
async def test_a_scrolled_page_without_words_stays_in_place(shown, slot, below, moved):
    await shown.set(f'<div style="overflow-anchor:none">{slot}{below}<div style="height:3000px"></div></div>')
    for at in (1000, 450):
        await shown.page.evaluate(f'scrollTo(0, {at})')
        look = "[document.querySelector('#seen').getBoundingClientRect().top, scrollY]"
        top, scrolled = await shown.page.evaluate(look)
        now, _ = await shown.during(look)
        # Above the slot's own room there is nothing left to scroll back to.
        assert now == ([top, scrolled - moved] if at == 1000 or not moved else [0, 0])


async def test_the_page_is_not_changed_even_when_the_picture_is_abandoned(shown):
    await shown.set('<div class="ad-slot" style="height:250px"></div>' + STORY)
    await shown.page.evaluate("""() => {
        window.changes = 0;
        new MutationObserver(found => window.changes += found.length).observe(document, {attributes: true, childList: true, subtree: true});
    }""")
    look = "[document.documentElement.outerHTML, document.querySelector('h1').getBoundingClientRect().top, document.getAnimations().length]"
    before = await shown.page.evaluate(look)
    hidden = asyncio.Event()

    async def take():
        async with ad_slots_hidden(shown.session, await isolated_world(shown.session), consent=False):
            html, top, _ = await shown.page.evaluate(look)
            assert html == before[0] and top < 60
            hidden.set()
            await asyncio.Event().wait()

    picture = asyncio.create_task(take())
    await asyncio.wait([picture, asyncio.create_task(hidden.wait())], timeout=5, return_when=asyncio.FIRST_COMPLETED)
    assert hidden.is_set()
    picture.cancel()
    await asyncio.wait([picture])
    assert await shown.page.evaluate(look) == before and await shown.page.evaluate('window.changes') == 0


async def test_a_page_too_large_to_judge_keeps_its_slots_and_its_crawl(shown):
    await shown.set('<div class="ad-slot" style="height:250px"></div>' + STORY)
    await shown.page.evaluate("document.body.insertAdjacentHTML('beforeend', '<div><span>Ad</span></div>'.repeat(20000) + '<p>End</p>')")
    started = asyncio.get_running_loop().time()
    top, _ = await shown.during("document.querySelector('h1').getBoundingClientRect().top")
    assert top < 60 or top >= 250
    assert asyncio.get_running_loop().time() - started < 2.5
    assert await shown.page.evaluate('1 + 1') == 2
