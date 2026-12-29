visibility => (budgetMs = 25) => {
    // The crop is in compositor pixels; layout and hit testing use CSS pixels.
    const width = 1280 / devicePixelRatio, height = 900 / devicePixelRatio;
    if (innerWidth < width || innerHeight < height) return 'viewport_too_small';
    if (scrollY > 0) return 'scrolled';
    if (!document.body || !performance.getEntriesByName('first-contentful-paint').length) return 'no_frame';
    // The CDP isolated world owns this clock, even when the page replaces performance.now.
    const now = Performance.prototype.now.bind(performance);
    document.body.getBoundingClientRect();  // Layout the page already owes is not this check's cost.
    const deadline = now() + budgetMs;
    const expired = () => now() >= deadline;
    const inView = r => r.width > 0 && r.height > 0 && r.right > 0 && r.bottom > 0 &&
        r.left < width && r.top < height;
    const wall = ':not(html,body):is(dialog[open], [role=dialog], [aria-modal=true], [id*=consent i], [class*=consent i], [id*=cookie i], [class*=cookie i])';
    for (const y of [.2, .5, .8]) {
        const cover = document.elementFromPoint(width / 2, height * y)?.closest(wall);
        if (cover && cover.offsetWidth * cover.offsetHeight > width * height * .3) return 'consent';
    }
    const covers = [];
    const overlays = document.createTreeWalker(document.body, NodeFilter.SHOW_ELEMENT);
    for (let i = 0; ; ++i) {
        const node = overlays.nextNode();
        if (!node) break;
        if (i >= 20000 || expired()) return 'limit';
        const box = node.getBoundingClientRect();
        if (inView(box) && getComputedStyle(node).pointerEvents === 'none') covers.push({node, box});
    }
    const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_ALL);
    const range = document.createRange();
    let letters = 0, heading = null, examined = 0, ink = null;
    for (let i = 0; i < 1536; i++) {
        if (expired()) return 'limit';
        const node = walk.nextNode();
        if (!node || (heading && !heading.contains(node))) break;
        if (node.nodeType === Node.ELEMENT_NODE && !heading &&
            node.matches('h1, [role=heading][aria-level="1"]') &&
            !node.closest('nav, footer, [role=navigation]') && inView(node.getBoundingClientRect())) {
            heading = node;
        }
        if (node.nodeType !== Node.TEXT_NODE || (!heading && letters >= 8)) continue;
        const el = node.parentElement;
        if (!el || el.closest('script, style, noscript, template, svg, nav, footer, button, [role=navigation], [role=button]')) continue;
        if (!heading && (el.closest(wall) || (!el.closest('main, [role=main]') && el.closest('header, a, [role=banner]')))) continue;
        const text = node.data.slice(0, 256);
        if (!/\p{L}/u.test(text)) continue;
        if (++examined > 96) return 'limit';
        range.setStart(node, 0);
        range.setEnd(node, text.length);
        const lines = Array.from(range.getClientRects()).filter(inView);
        if (!lines.length) continue;
        let painted = false;
        for (const rect of lines) {
            const state = visibility(el, rect, covers, false, expired);
            if (expired() || state === 'limit') return 'limit';
            if (state !== 'painted') {
                if (heading) return 'heading_fade';
                continue;
            }
            const left = Math.max(0, rect.left), right = Math.min(width, rect.right);
            const y = (Math.max(0, rect.top) + Math.min(height, rect.bottom)) / 2;
            const samples = heading ? Math.min(3, Math.ceil((right - left) / 36)) : 1;
            for (let i = 0; i < samples; i++) {
                if (++examined > 192 || expired()) return 'limit';
                const hit = document.elementFromPoint(left + (i + .5) * (right - left) / samples, y);
                if (hit && (hit === el || heading?.contains(hit))) {
                    painted = true;
                    ink = [rect.left / innerWidth, rect.top / innerHeight, rect.right / innerWidth, rect.bottom / innerHeight];
                }
                else if (heading) return 'heading_covered';
            }
        }
        if (painted) letters += text.trim().length;
    }
    if (letters < 8) return 'too_little_visible_text';
    // A full-window transition can uncover the title before it clears the page.
    for (let x = 32; x < width; x += 400) {
        if (expired()) return 'limit';
        let el = document.elementFromPoint(x, 8);
        for (let i = 0; el && i < 8; i++, el = el.parentElement) {
            if (getComputedStyle(el).position !== 'fixed' || (heading && el.contains(heading))) continue;
            const r = el.getBoundingClientRect();
            if (r.width >= width && r.height >= height) return 'transition';
        }
    }
    return expired() ? 'limit' : ['eligible', ...ink];
}
