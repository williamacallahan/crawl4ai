(el, rect, covers, exact, expired) => {
    if (!el.checkVisibility({opacityProperty:true, visibilityProperty:true})) return 'outside';
    const ink = getComputedStyle(el).webkitTextFillColor;
    if (exact && !/^rgba?\(/.test(ink)) return 'unavailable';
    // Every computed color form: rgb(a) with commas, or oklch/oklab/lab/lch/color() with a slash alpha.
    const alpha = c => c.startsWith('rgb(') ? 1 : c.startsWith('rgba(') ? Number(c.split(',')[3].slice(0, -1)) :
        c.includes('/') ? Number(c.split('/')[1].slice(0, -1)) : 1;
    const light = c => {
        const n = c.slice(c.startsWith('color(') ? c.indexOf(' ') : c.indexOf('(') + 1).match(/-?[\d.]+(?:e-?\d+)?/g)?.map(Number) || [];
        return c.startsWith('rgb') ? (.3*n[0] + .6*n[1] + .1*n[2])/255 : c.startsWith('color(') ? .3*n[0] + .6*n[1] + .1*n[2] :
            /^ok/.test(c) ? n[0] : n[0]/100;
    };
    let opacity = alpha(ink);
    let background;
    for (let p = el, depth = 0; p; p = p.parentElement) {
        if (expired?.()) return 'limit';
        const css = getComputedStyle(p);
        if (++depth > 64 || css.clip !== 'auto' || css.maskImage !== 'none' || css.filter !== 'none')
            return 'unavailable';
        // Inset clips participate in the browser's hit test. Only the preview
        // samples every line across the heading; exact rectangles need more.
        if (css.clipPath !== 'none' && (exact || !css.clipPath.startsWith('inset('))) return 'unavailable';
        opacity *= Number(css.opacity);
        if (!background && (exact ? css.backgroundColor !== 'rgba(0, 0, 0, 0)' : alpha(css.backgroundColor))) background = css.backgroundColor;
        if (exact) {
            if (css.transform !== 'none' || css.translate !== 'none' || css.scale !== 'none' ||
                css.rotate !== 'none' || css.opacity !== '1') return 'unavailable';
            for (const pseudo of ['::before', '::after']) {
                const style = getComputedStyle(p, pseudo);
                if (style.content !== 'none' && style.position !== 'static') return 'unavailable';
            }
        }
    }
    background ||= 'rgb(255, 255, 255)';
    if (!(opacity >= .95) || (exact ? ink === background : !(Math.abs(light(ink) - light(background)) >= .15)))
        return 'unavailable';
    const behind = node => {
        if (!(node.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING)) return false;
        for (let p = node; !p.contains(el); p = p.parentElement) {
            if (expired() || Number(getComputedStyle(p).zIndex) > 0) return false;
        }
        let raised = false;
        for (let p = el; !p.contains(node); p = p.parentElement) {
            if (expired()) return false;
            const css = getComputedStyle(p);
            if (Number(css.zIndex) < 0) return false;
            raised ||= css.position !== 'static';
        }
        return raised;
    };
    // Hit testing skips pointer-events:none. Include boxes above the text even
    // when a pointer would go straight through them to the text underneath.
    for (const {node, box} of covers) {
        if (expired?.()) return 'limit';
        if (box.left >= rect.right || box.right <= rect.left || box.top >= rect.bottom ||
            box.bottom <= rect.top || node.contains(el)) continue;
        const css = getComputedStyle(node);
        if (exact) {
            if (css.visibility !== 'visible' || css.opacity === '0') continue;
            return 'outside';
        }
        if (!node.checkVisibility({opacityProperty:true, visibilityProperty:true}) || behind(node)) continue;
        const pseudoCover = ['::before', '::after'].some(pseudo => {
            const style = getComputedStyle(node, pseudo);
            return style.content !== 'none' && style.position !== 'static' &&
                (alpha(style.backgroundColor) > .05 || style.backgroundImage !== 'none');
        });
        if (pseudoCover || alpha(css.backgroundColor) > .05 || css.backgroundImage !== 'none' ||
            node.matches('canvas, img, video, iframe')) return 'outside';
    }
    return 'painted';
}
