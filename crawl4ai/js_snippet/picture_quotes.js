visibility => quotes => {
    const unavailable = {status: 'unavailable'};
    if (!document.body || document.body.shadowRoot || document.getAnimations().some(a => a.playState === 'running')) return null;
    const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_ALL);
    const words = [], covers = [];
    let length = 0, count = 0, budget = 512;
    // Stop rather than guessing uniqueness or visibility in an unscanned tail.
    for (let node; node = walk.nextNode();) {
        if (++count > 12000) return null;
        if (node.nodeType === Node.ELEMENT_NODE) {
            if (node.shadowRoot || node.matches('iframe, frame, object, embed')) return quotes.map(() => unavailable);
            const box = node.getBoundingClientRect();
            if (box.width && box.height && box.right > 0 && box.bottom > 0 &&
                box.left < innerWidth && box.top < innerHeight) covers.push({node, box});
            if (covers.length > 2048) return null;
        } else if (node.nodeType === Node.TEXT_NODE && !node.parentElement.closest('script,style,noscript,template')) {
            if (length + node.length > 500000) return null;
            for (const token of node.data.matchAll(/\S+/gu)) {
                if (words.length >= 50000) return null;
                words.push({node, offset: token.index, start: length, text: token[0]});
                length += token[0].length + 1;
            }
        }
    }
    const text = words.map(word => word.text).join(' ');
    const range = document.createRange();
    const outside = {status: 'outside'};
    return quotes.map(quote => {
        const literal = quote.trim().replace(/\s+/gu, ' ');
        const start = text.indexOf(literal), end = start + literal.length;
        if (!literal || start < 0) return {status: 'missing'};
        if (text.indexOf(literal, start + 1) >= 0) return {status: 'ambiguous'};
        const rects = [];
        for (const word of words) {
            if (word.start >= end) break;
            if (word.start + word.text.length <= start) continue;
            if (--budget < 0) return unavailable;
            range.setStart(word.node, word.offset + Math.max(0, start - word.start));
            range.setEnd(word.node, word.offset + Math.min(word.text.length, end - word.start));
            const fragments = range.getClientRects();
            if (!fragments.length || rects.length + fragments.length > 64) return unavailable;
            for (const r of fragments) {
                const el = word.node.parentElement;
                if (getComputedStyle(el).display === 'inline' &&
                    (el.childElementCount || getComputedStyle(el.parentElement).display === 'inline')) return unavailable;
                const state = visibility(el, r, covers, true);
                if (state !== 'painted') return {status: state};
                if (r.top < 0 || r.bottom > innerHeight || r.left < 0 || r.right > innerWidth) continue;
                if (r.width < 1 || r.height < 1 || ![r.left + .5, r.right - .5, r.left + r.width/2].every(x =>
                    [r.top + .5, r.bottom - .5, r.top + r.height/2].every(y => document.elementFromPoint(x, y) === el)))
                    return unavailable;
                const x = Math.floor(r.x * devicePixelRatio), y = Math.floor(r.y * devicePixelRatio);
                rects.push([x, y, Math.ceil(r.right * devicePixelRatio) - x, Math.ceil(r.bottom * devicePixelRatio) - y]);
            }
        }
        return rects.length ? {status: 'found', rects} : outside;
    });
}
