/* Ad requests are blocked, which leaves a page with the room kept for them and
   often a notice about the blocking. This hides both while a picture is taken,
   and with `consent` the cookie notices that opened after they were dismissed.
   It hides by a paused animation, so the page's own HTML and what watches it
   see no change, and `restore` ends the ones started under the same `token`.
   Every run judges the page afresh: one that is still loading can put its own
   content where only an ad was. Returns whether a notice still covers the page. */
({token, consent = false, restore = false}) => {
    const OURS = 'crawl4ai-ad-';
    const earlier = document.getAnimations().filter(({id}) => id.startsWith(OURS));
    if (restore) {
        const mine = earlier.filter(({id}) => id === OURS + token);
        for (const animation of mine) animation.cancel();
        if (mine.length && globalThis.scrolledTo) scrollTo({top: globalThis.scrolledTo, behavior: 'instant'});
        return false;
    }
    for (const animation of earlier) animation.cancel();
    if (!document.body) return false;

    const hidden = new Set();
    const hide = el => {
        if (hidden.has(el)) return;
        hidden.add(el);
        el.animate({display: ['none', 'none']}, {duration: 1, fill: 'both', id: OURS + token}).pause();
    };
    globalThis.scrolledTo = scrollY;

    const words = name => name.replace(/([a-z0-9])([A-Z])/g, '$1-$2').replace(/[^a-zA-Z0-9]+/g, '-').toLowerCase();
    // Classified sites, score tables and articles carry these names too, so only a box with nothing of the page's own in it is a slot.
    const SLOT = /(?:^|-)(?:ads?|adverts?|advertisements?|ad(?:slot|unit|zone|box|wrap|wrapper|container|space|sense)s?|adsbygoogle|google-ads-iframe|div-gpt|gpt-ad|dfp|adthrive|adsninja|admz|taboola|outbrain|billboard|leaderboard|mpu|skyscraper)(?:-|$)/;
    const SLOT_DATA = '[data-ad], [data-ad-type], [data-ad-slot], [data-ad-unit], [data-ad-name], [data-ad-format], [data-google-query-id], [data-optidigital-slot]';
    const BOX = 'div, section, aside, ins, iframe, ad-slot, amp-ad';
    // "has-ads" describes the page around a slot, not the slot.
    const DESCRIBES = /^(?:has|no|with|without|is|hide|show|enable|disable)-/;
    // A label standing alone, or one that says where the story goes on.
    const LABEL = /^[\s\p{P}\p{S}]*(?:ads?|adverts?|advertising|sponsored|anzeige|werbung|publicit[ée]|publicidad|pubblicit[àa]|advertentie|reklama?|annons|広告|广告|廣告|광고|(?:(?:story|article) continues below )?advertisements?(?:\W+(?:scroll|continue|skip|story|article|content)\b.{0,40})?)[\s\p{P}\p{S}]*$/iu;
    const NETWORK = /(?:^|-)(?:adsbygoogle|google-ads-iframe|div-gpt|gpt-ad|dfp|adthrive|adsninja|admz|taboola|outbrain)(?:-|$)/;
    const NETWORK_HOST = /^https?:\/\/[^/]*(?:doubleclick|googlesyndication|amazon-adsystem|adnxs|criteo|taboola|outbrain|teads|pubmatic|rubiconproject|(?:\/\/|\.)ad(?:s|server|service)?\d*\.)/;
    const PAGE = 'h1, main, article, [role=main]';
    const SMALL = 48, ROOM = {width: 120, height: 90};

    const gone = new Set();
    const isAtLeast = (el, width, height = width) => { const r = el.getBoundingClientRect(); return r.width >= width && r.height >= height; };
    const isSeen = el => el.checkVisibility({opacityProperty: true, visibilityProperty: true});
    const isFixed = el => getComputedStyle(el).position === 'fixed';
    const hasPicture = el => getComputedStyle(el).backgroundImage !== 'none';
    const isPlayer = el => el.matches('video, audio');  // It has no size or picture until it starts.
    const isOffsite = img => { const link = img.closest('a[href]'); return !!link?.hostname && link.hostname !== location.hostname; };
    /** Whether a frame shows something. One still to load or from another site cannot be looked into, so it does unless it is an ad network's. */
    const isFilledFrame = el => {
        if (!el.matches('iframe') || [el.id, el.name].map(words).some(name => NETWORK.test(name)) || NETWORK_HOST.test(el.src)) return false;
        const inside = el.contentDocument;
        const isComing = inside?.URL === 'about:blank' && !!el.src && !el.src.startsWith('about:');
        return !inside || isComing || !!inside.body?.innerText.trim() || !!inside.querySelector('img, svg, canvas, video, audio, object, embed, iframe');
    };
    let wasLabelled = false;
    /** Whether anything of the page's own shows here, beyond an ad's label and what is already gone. */
    const holds = (root, isContent) => {
        wasLabelled = false;
        const walk = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, node =>
            gone.has(node) || (node.nodeType === Node.ELEMENT_NODE && node.matches('script, style, noscript, template'))
                ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT);
        while (walk.nextNode()) {
            const node = walk.currentNode;
            if (node.nodeType === Node.ELEMENT_NODE) {
                if (isContent(node)) return true;
                continue;
            }
            const text = node.data.trim();
            if (!/[\p{L}\p{N}]/u.test(text) || !node.parentElement.checkVisibility({visibilityProperty: true})) continue;
            if (!LABEL.test(text)) return true;
            wasLabelled = true;
        }
        return false;
    };
    /** A ticker is a frame too, and a low one. */
    const isShownFrame = el => el.matches('iframe') && isAtLeast(el, SMALL, 16) && isSeen(el) && isFilledFrame(el);
    const isMedia = el => isPlayer(el) || isShownFrame(el) || (isAtLeast(el, SMALL) && isSeen(el) &&
        (el.matches('img, canvas, svg, iframe, embed, object, input, textarea, select, button') || hasPicture(el)));
    const full = new Set();
    /** The outermost box with nothing in it but this ad, so the room kept around it goes too. */
    const widest = el => {
        for (let up = el.parentElement; up && up !== document.body && !up.matches(PAGE); up = up.parentElement) {
            if (full.has(up) || hasPicture(up) || holds(up, isMedia)) {
                full.add(up);
                break;
            }
            gone.add(el = up);
        }
        return el;
    };
    const isInside = (el, boxes) => { while (el && !boxes.has(el)) el = el.parentElement; return !!el; };

    const isNamed = el => [el.localName, el.id, el.getAttribute('data-testid') ?? '', ...el.classList].map(words)
        .some(name => SLOT.test(name) && !DESCRIBES.test(name));
    const slots = [];
    for (const el of document.body.querySelectorAll(BOX)) {
        if (slots.at(-1)?.contains(el)) continue;
        const isMarked = el.matches(SLOT_DATA);
        if (!isMarked && !isNamed(el)) continue;
        if (el.querySelector(PAGE)) continue;
        // The word "Ad" on a paid story stays as long as the story does.
        if (!isAtLeast(el, SMALL) && el.innerText?.trim()) continue;
        const isOwn = node => isPlayer(node) ? !isFixed(el) :
            // A styled ad frame is still an ad, not a picture of the page's own.
            node.matches('iframe') ? isShownFrame(node) : isAtLeast(node, SMALL) && isSeen(node) && (
            // A picture that leads to another site is a banner sold without a network.
            node.matches('img') ? !isOffsite(node) :
            node.matches('canvas, svg, embed, object, input, textarea, select') || (!isMarked && hasPicture(node)));
        if (isFilledFrame(el) || holds(el, isOwn)) continue;
        // A backdrop is a site's own mark for the ad to come if it is labelled as one or has a slot on it. Otherwise it is a picture.
        if (!isMarked && !wasLabelled && hasPicture(el) && ![...el.querySelectorAll(BOX)].some(isNamed)) continue;
        gone.add(el);
        slots.push(el);
    }
    /** What the page keeps out of sight takes no room and is left alone. */
    const rooms = slots.map(el => [widest(el), el].find(box => box.getBoundingClientRect().height > 0)).filter(Boolean);

    // A slot with no telling name still says "Advertisement" in the room it keeps, or beside it.
    const labelled = [];
    const texts = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    while (texts.nextNode()) {
        const {data, parentElement} = texts.currentNode;
        if (data.length < 80 && LABEL.test(data) && !parentElement.closest('a, nav, button, table, dialog, h1, h2, h3, h4, h5, h6, script, style')) labelled.push(parentElement);
    }
    for (const el of document.body.querySelectorAll('div, section, aside'))
        if (el.childElementCount < 4 && ['::before', '::after'].some(part => LABEL.test(getComputedStyle(el, part).content.replace(/^"|"$/g, '')))) labelled.push(el);
    for (const el of labelled) {
        if (isInside(el, gone) || holds(el, isMedia)) continue;
        gone.add(el);
        const box = widest(el);
        if (isAtLeast(box, ROOM.width, ROOM.height) || gone.has(box.nextElementSibling) || gone.has(box.previousElementSibling)) rooms.push(box);
    }
    /** The words or picture nearest the middle of the screen. */
    const readNow = () => {
        const leaving = new Set(rooms);
        const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
        let nearest = null, least = Infinity;
        while (walk.nextNode()) {
            const node = walk.currentNode;
            let place = node;
            if (node.nodeType === Node.TEXT_NODE) {
                if (!node.data.trim()) continue;
                place = document.createRange();
                place.selectNodeContents(node);
            } else if (!node.matches('img, svg, canvas, video, iframe, object, embed')) continue;
            const r = place.getBoundingClientRect();
            if (!r.height || r.bottom < 0 || r.top > innerHeight) continue;
            const away = Math.hypot(Math.max(r.left - innerWidth / 2, innerWidth / 2 - r.right, 0), Math.max(r.top - innerHeight / 2, innerHeight / 2 - r.bottom, 0));
            if (away >= least) continue;
            let el = place === node ? node : node.parentElement;
            if (isInside(el, leaving)) continue;
            while (el && !/fixed|sticky/.test(getComputedStyle(el).position)) el = el.parentElement;
            if (!el) [nearest, least] = [place, away];
        }
        return nearest;
    };
    // It stays where it stands when something above it goes. Without anything to hold on to, a scrolled page keeps its slots.
    const reading = rooms.length && scrollY > 0 ? readNow() : null;
    const readingTop = reading?.getBoundingClientRect().top;
    if (reading || scrollY === 0) {
        const headers = new Map();
        for (const room of rooms) {
            let header = null;
            for (let el = room.parentElement; el && el !== document.body; el = el.parentElement)
                if (/fixed|absolute/.test(getComputedStyle(el).position)) header = el;
            if (header) headers.set(header, header.getBoundingClientRect());
        }
        rooms.forEach(hide);
        // A floating header takes no room itself. An empty box as large as it was holds its place, and shrinks with it.
        for (const [header, was] of headers) {
            const {height} = header.getBoundingClientRect();
            if (was.height - height < 1) continue;
            for (const el of document.body.querySelectorAll('div, section, aside')) {
                if (el.childElementCount || el.textContent.trim() || header.contains(el)) continue;
                const r = el.getBoundingClientRect();
                if (Math.abs(r.height - was.height) > 1 || r.width < was.width * .9 || hasPicture(el)) continue;
                el.animate({height: [`${height}px`, `${height}px`], minHeight: ['0px', '0px']}, {duration: 1, fill: 'both', id: OURS + token}).pause();
            }
        }
    }
    if (reading) scrollBy({top: reading.getBoundingClientRect().top - readingTop, behavior: 'instant'});

    // Notices over the page, where they stand on the screen. A dark sheet under one goes with it.
    const ADS = /ad[\s-]?block|allow(?:ing)?\s+ads|ads\s+(?:aren|are\s+not)|(?:consider|support\w*)\b[^.]*\bads\b/i;
    const CONSENT = /\bcookies?\b|\b(?:your|respect|value)\s+privacy\b|\bprivacy\s+(?:choices|rights|notice|settings|preferences)\b/i;
    const LEAVES = /^(?:continue\s+(?:without|to\s+(?:the\s+)?(?:site|article|page|reading))\b.*|close|dismiss|skip|no,?\s*thanks|not\s+now|(?:maybe\s+)?later|(?:i\s+)?(?:do\s+not|don.t)\s+support\b.*|[×✕✖x])$/i;
    /** A control a visitor can reach and press, and that says it leaves the notice. */
    const isWayOut = way => {
        const text = (way.innerText ?? '').trim();
        const r = way.getBoundingClientRect();
        return isSeen(way) && !way.matches(':disabled, [aria-disabled=true]') && way.contains(document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)) &&
            (LEAVES.test(text) || LEAVES.test(way.ariaLabel ?? '') || (!text && /(?:^|-)close(?:-|$)/.test(words(way.getAttribute('class') ?? ''))));
    };
    let covered = false, wasNotice = false;
    const isToHide = notice => {
        const text = (notice.innerText ?? '').trim();
        if (notice.matches('nav, header') || notice.querySelector('main, article, [role=main], nav')) return false;
        if (text.length < 1500 && ADS.test(text)) {
            // A page may insist that its visitors allow ads. That is its choice, and its notice stays.
            const isOptional = [...notice.querySelectorAll('a, button, [role=button]')].some(isWayOut);
            covered ||= !isOptional && isAtLeast(notice, innerWidth * .3, innerHeight * .3);
            return isOptional;
        }
        const isConsent = CONSENT.test(text) || (!text && [...notice.querySelectorAll('iframe')].some(frame => /consent|privacy|cookie|sp_message/i.test(`${frame.id} ${frame.title} ${frame.src}`)));
        if (text.length < 2500 && isConsent) return consent;
        return wasNotice && !text && !notice.querySelector('img, video, canvas, iframe, input, button');
    };
    for (let round = 0; round < 3; round++) {
        covered = false;
        // An open dialog keeps the rest of the page from being found by its place, even once it is hidden.
        const over = new Set([...document.body.children].filter(el => {
            const r = el.getBoundingClientRect();
            return !hidden.has(el) && r.width >= SMALL && r.height >= SMALL && r.top < innerHeight && r.bottom > 0 && isFixed(el) && isSeen(el);
        }));
        for (const y of [.15, .5, .7, .95]) for (const x of [.1, .5, .9]) {
            let notice = null;
            for (let el = document.elementFromPoint(innerWidth * x, innerHeight * y); el && el !== document.body; el = el.parentElement)
                if (el.localName === 'dialog' || isFixed(el)) notice = el;
            if (notice) over.add(notice);
        }
        const found = [...over].filter(isToHide);
        if (!found.length) break;
        wasNotice = true;
        found.forEach(hide);
    }
    return covered;
}
