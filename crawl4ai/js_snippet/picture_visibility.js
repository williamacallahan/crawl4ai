(el, rect, covers, exact) => {
    if (!el.checkVisibility({opacityProperty:true, visibilityProperty:true})) return 'outside';
    const ink = getComputedStyle(el).webkitTextFillColor;
    if (!/^rgba?\(/.test(ink)) return 'unavailable';
    let opacity = ink.startsWith('rgba(') ? Number(ink.split(',')[3].slice(0, -1)) : 1;
    let background;
    for (let p = el, depth = 0; p; p = p.parentElement) {
        const css = getComputedStyle(p);
        if (++depth > 64 || css.clip !== 'auto' || css.maskImage !== 'none' || css.filter !== 'none')
            return 'unavailable';
        // Inset clips participate in the browser's hit test. Only the preview
        // samples every line across the heading; exact rectangles need more.
        if (css.clipPath !== 'none' && (exact || !css.clipPath.startsWith('inset('))) return 'unavailable';
        opacity *= Number(css.opacity);
        if (!background && css.backgroundColor !== 'rgba(0, 0, 0, 0)') background = css.backgroundColor;
        if (exact) {
            if (css.transform !== 'none' || css.translate !== 'none' || css.scale !== 'none' ||
                css.rotate !== 'none' || css.opacity !== '1') return 'unavailable';
            for (const pseudo of ['::before', '::after']) {
                const style = getComputedStyle(p, pseudo);
                if (style.content !== 'none' && style.position !== 'static') return 'unavailable';
            }
        }
    }
    if (!(opacity >= .95) || ink === (background || 'rgb(255, 255, 255)')) return 'unavailable';
    // Hit testing skips pointer-events:none. Include boxes above the text even
    // when a pointer would go straight through them to the text underneath.
    for (const {node, box} of covers) {
        if (box.left >= rect.right || box.right <= rect.left || box.top >= rect.bottom ||
            box.bottom <= rect.top || node.contains(el)) continue;
        const css = getComputedStyle(node);
        if (css.visibility !== 'visible' || css.opacity === '0') continue;
        if (exact || (css.pointerEvents === 'none' && (css.backgroundColor.startsWith('rgb(') ||
            css.backgroundImage !== 'none' || node.matches('canvas, img, video, iframe')))) return 'outside';
    }
    return 'painted';
}
