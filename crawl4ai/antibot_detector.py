"""
Anti-bot detection heuristics for crawl results.

Examines HTTP status codes and HTML content patterns to determine
if a crawl was blocked by anti-bot protection.

Detection philosophy: false positives are cheap (the fallback mechanism
rescues them), false negatives are catastrophic (user gets garbage).
Err on the side of detection.

Detection is layered:
- HTTP 403/503 with HTML content → always blocked (these are never desired content)
- Tier 1 patterns (structural markers) trigger on any page size
- Tier 2 patterns (generic terms) trigger on short pages or any error status
- Tier 3 structural integrity catches silent blocks and empty shells
"""

import re
from html.parser import HTMLParser
from typing import Optional, Tuple

from lxml import etree, html as lxml_html

from .html_prefix import raw_element_end
from .utils import unwrap_orphaned_noscript


BLOCK_EVIDENCE_CHARS = 500_000
_UNSET = object()

_CF_CHALLENGE_OPTIONS_RE = re.compile(r"window\._cf_chl_opt\s*=", re.IGNORECASE)
_CF_INTERSTITIAL_TITLE_RE = re.compile(r"<title>\s*Just\s+a\s+moment", re.IGNORECASE)
_FASTLY_CHALLENGE_SCRIPT_RE = re.compile(
    r"/_fs-ch-[^/\s]+/(?:script|errors)\.js(?=[?#\"'\s>]|$)", re.IGNORECASE
)


# ---------------------------------------------------------------------------
# Tier 1: High-confidence structural markers (single signal sufficient)
# These are unique to block pages and virtually never appear in real content.
# ---------------------------------------------------------------------------
_TIER1_PATTERNS = [
    # Akamai — full reference pattern: Reference #18.2d351ab8.1557333295.a4e16ab
    (re.compile(r"Reference\s*#\s*[\d]+\.[0-9a-f]+\.\d+\.[0-9a-f]+", re.IGNORECASE),
     "Akamai block (Reference #)"),
    # Akamai — "Pardon Our Interruption" challenge page
    (re.compile(r"Pardon\s+Our\s+Interruption", re.IGNORECASE),
     "Akamai challenge (Pardon Our Interruption)"),
    # Cloudflare — challenge form with anti-bot token
    (re.compile(r'challenge-form.*?__cf_chl_f_tk=', re.IGNORECASE | re.DOTALL),
     "Cloudflare challenge form"),
    # Cloudflare — error code spans (1020 Access Denied, 1010, 1012, 1015)
    (re.compile(r'<span\s+class="cf-error-code">\d{4}</span>', re.IGNORECASE),
     "Cloudflare firewall block"),
    # Cloudflare — IUAM challenge script
    (re.compile(r'/cdn-cgi/challenge-platform/\S+orchestrate', re.IGNORECASE),
     "Cloudflare JS challenge"),
    # PerimeterX / HUMAN — block page with app ID assignment (not prose mentions)
    (re.compile(r"window\._pxAppId\s*=", re.IGNORECASE),
     "PerimeterX block"),
    # PerimeterX — captcha CDN
    (re.compile(r"captcha\.px-cdn\.net", re.IGNORECASE),
     "PerimeterX captcha"),
    # DataDome — captcha delivery domain (structural, not the word "datadome")
    (re.compile(r"captcha-delivery\.com", re.IGNORECASE),
     "DataDome captcha"),
    # Imperva/Incapsula — resource iframe
    (re.compile(r"_Incapsula_Resource", re.IGNORECASE),
     "Imperva/Incapsula block"),
    # Imperva/Incapsula — incident ID
    (re.compile(r"Incapsula\s+incident\s+ID", re.IGNORECASE),
     "Imperva/Incapsula incident"),
    # Sucuri firewall
    (re.compile(r"Sucuri\s+WebSite\s+Firewall", re.IGNORECASE),
     "Sucuri firewall block"),
    # Kasada
    (re.compile(r"KPSDK\.scriptStart\s*=\s*KPSDK\.now\(\)", re.IGNORECASE),
     "Kasada challenge"),
    # Network security block — Reddit and other platforms serve large SPA shells
    # with this message buried under 100KB+ of CSS/JS
    (re.compile(r"blocked\s+by\s+network\s+security", re.IGNORECASE),
     "Network security block"),
]

# ---------------------------------------------------------------------------
# Tier 2: Medium-confidence patterns — only match on SHORT pages (< 10KB)
# These terms appear in real content (articles, login forms, security blogs)
# so we require the page to be small to avoid false positives.
# ---------------------------------------------------------------------------
_TIER2_PATTERNS = [
    # Akamai / generic — "Access Denied" (extremely common on legit 403s too)
    (re.compile(r"Access\s+Denied", re.IGNORECASE),
     "Access Denied on short page"),
    # Cloudflare — "Just a moment" / "Checking your browser"
    (re.compile(r"Checking\s+your\s+browser", re.IGNORECASE),
     "Cloudflare browser check"),
    (_CF_INTERSTITIAL_TITLE_RE, "Cloudflare interstitial"),
    # CAPTCHA on a block page (not a login form — login forms are big pages)
    (re.compile(r'class=["\']g-recaptcha["\']', re.IGNORECASE),
     "reCAPTCHA on block page"),
    (re.compile(r'class=["\']h-captcha["\']', re.IGNORECASE),
     "hCaptcha on block page"),
    # PerimeterX block page title
    (re.compile(r"Access\s+to\s+This\s+Page\s+Has\s+Been\s+Blocked", re.IGNORECASE),
     "PerimeterX block page"),
    # Generic block phrases (only on short pages to avoid matching articles)
    (re.compile(r"blocked\s+by\s+security", re.IGNORECASE),
     "Blocked by security"),
    (re.compile(r"Request\s+unsuccessful", re.IGNORECASE),
     "Request unsuccessful (Imperva)"),
]

_TIER2_MAX_SIZE = 10000  # Only check tier 2 patterns on pages under 10KB

# ---------------------------------------------------------------------------
# Tier 3: Structural integrity — catches silent blocks, anti-bot redirects,
# incomplete renders that pass pattern detection but are structurally broken
# ---------------------------------------------------------------------------
_CONTENT_ELEMENT_TAGS = frozenset({
    "p", "h1", "h2", "h3", "h4", "h5", "h6", "article", "section", "li", "td", "a", "pre",
})
_CONTENT_ELEMENTS_RE = re.compile(
    r'<(?:p|h[1-6]|article|section|li|td|a|pre)\b', re.IGNORECASE
)
_SCRIPT_TAG_RE = re.compile(r'<script\b', re.IGNORECASE)
_BODY_START_CHUNK = 16384
_INLINE_OPEN_RE = re.compile(r"<(script|style)(?=[ \t\n\r\f/>])", re.IGNORECASE | re.ASCII)
_TAG_RE = re.compile(r'<[^>]+>')

# Block-page-only Tier 1 markers that live exclusively inside <script> tags.
# The large-page deep scan strips <script> blocks before re-running the Tier 1
# pattern list (a deliberate false-positive guard for the site-wide sensors
# window._pxAppId / captcha-delivery.com / KPSDK.scriptStart on legitimate
# large 200 articles). That strip also deletes these block-page-only
# markers, so the same pass examines the script blocks themselves and searches
# their content for just these. Site-wide markers are deliberately excluded
# here so the false-positive guard keeps working for legitimate articles.
_PX_CAPTCHA_RE = re.compile(r"captcha\.px-cdn\.net", re.IGNORECASE)
_CF_ORCHESTRATE_RE = re.compile(r'/cdn-cgi/challenge-platform/\S+orchestrate', re.IGNORECASE)

# Inline-CSS declarations that hide an element. Hidden-subtree removal is
# parser-based (lxml) rather than regex: a regex cannot pair nested tags
# (an inner </div> ends the match early, leaving padding "visible") and the
# tempered-dot patterns backtrack quadratically on adversarial input.
_INLINE_HIDDEN_RE = re.compile(
    r'display\s*:\s*none|visibility\s*:\s*hidden', re.IGNORECASE
)


def _inline_evidence(html: str) -> tuple[str, bool]:
    """Separate inline code and visible markup in one forward pass over the window."""
    pos = 0
    markup = []
    challenge = False
    while opener := _INLINE_OPEN_RE.search(html, pos):
        name = opener[1].lower()
        end = raw_element_end(html, name, opener.end(), len(html))
        if end == -1:
            end = len(html)
        markup.append(html[pos:opener.start()])
        if name == "script" and not challenge:
            challenge = any(pattern.search(html, opener.start(), end) for pattern in (
                _PX_CAPTCHA_RE, _CF_ORCHESTRATE_RE, _CF_CHALLENGE_OPTIONS_RE,
            ))
        pos = end
    markup.append(html[pos:])
    return "".join(markup), challenge


class _BodyStartFinder(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.position = None

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "body" and self.position is None:
            self.position = self.getpos()


def _body_start(html: str) -> Optional[int]:
    parser = _BodyStartFinder()
    try:
        for chunk_start in range(0, len(html), _BODY_START_CHUNK):
            parser.feed(html[chunk_start:chunk_start + _BODY_START_CHUNK])
            if parser.position is not None:
                break
        if parser.position is None:
            parser.close()
    except Exception:
        return None
    if parser.position is None:
        return None
    line, column = parser.position
    line_start = 0
    for _ in range(line - 1):
        nl = html.find("\n", line_start)
        if nl == -1:
            return None
        line_start = nl + 1
    return line_start + column


def _clean_body_tree(html: str, body_start: object = _UNSET):
    """Parse bounded <body> (or fragment) and drop scripts, styles, inert, and hidden subtrees."""
    try:
        if body_start is _UNSET:
            body_start = _body_start(html)
        source = html if body_start is None else html[body_start:]
        if len(source) > BLOCK_EVIDENCE_CHARS:
            # Strip inline scripts/styles before slicing so massive inline blobs
            # cannot hide visible body markup or stall synchronous lxml parsing.
            source, _ = _inline_evidence(source)
            if len(source) > BLOCK_EVIDENCE_CHARS:
                source = source[:BLOCK_EVIDENCE_CHARS]
        if body_start is not None:
            source = "<html>" + source + "</html>"
        # Browser serialization can omit nested </noscript>; unwrap orphaned openers
        # so removing balanced <noscript> warnings never deletes real page content.
        if "<noscript" in source.lower():
            source = unwrap_orphaned_noscript(source)
        body = lxml_html.document_fromstring(source).body
        if body is None:
            return None
        doomed = [
            el for el in body.iter()
            if el.tag in ("script", "style", "noscript", "template")
            or el.get("hidden") is not None
            or _INLINE_HIDDEN_RE.search(el.get("style") or "")
        ]
        for el in doomed:
            if el.getparent() is not None:
                # drop_tree() preserves .tail text immediately following the removed element.
                el.drop_tree()
        return body
    except Exception:
        return None


def _visible_text_len(html: str, body_start: object = _UNSET) -> Optional[int]:
    """Length of body text, excluding scripts, styles, elements with the
    HTML5 ``hidden`` attribute, and inline-CSS-hidden subtrees.

    Returns None when the document cannot be parsed; the caller then falls
    back to the regex pipeline, which cannot exclude hidden elements.
    ponytail: whole subtrees are dropped — a descendant that re-shows itself
    (visibility:visible inside visibility:hidden) is still excluded, and
    stylesheet/class-based hiding and opacity are out of scope. Upgrade path:
    computed styles via a real renderer, if FPs ever matter here.

    Full documents are scoped from an actual ``<body>`` start tag before lxml
    parses them, so text outside the body cannot be foster-parented into it.
    Fragments have no body tag and are parsed whole through the same hidden
    subtree removal path.
    """
    body = _clean_body_tree(html, body_start)
    if body is None:
        return None
    return len(body.text_content().strip())

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------
_BLOCK_PAGE_MAX_SIZE = 5000   # 403 + short page = likely block
_EMPTY_CONTENT_THRESHOLD = 100  # 200 + near-empty = JS-blocked render

# XML roots that are genuine feed or sitemap responses. A namespace prefix and
# XML declaration are optional, and the root's local name must be complete.
_XML_DATA_ROOT_RE = re.compile(
    r'^(?:<\?xml\b[^>]*\?>\s*)?'
    r'<(?:[a-z_][\w.-]*:)?(?:rss|urlset|sitemapindex|feed|rdf)(?=[\s/>])',
    re.IGNORECASE,
)

# Leading whitespace AND the Unicode byte-order mark (U+FEFF) to strip before
# classification. ``str.strip()`` does NOT remove U+FEFF (``'\ufeff'.isspace()``
# is ``False``), so a BOM-prefixed JSON/XML response served as text/html would
# survive the strip and defeat every prefix/first-char check in this function.
# The character class handles any interleaving of whitespace and the BOM
# (e.g. ``'\ufeff\n<rss/>'`` or ``'\n\ufeff{"k":1}'``).
_BOM_LSTRIP_RE = re.compile(r'^[\s\ufeff]+')


def _looks_like_data(html: str) -> bool:
    """Check if content looks like a JSON/XML API response (not an HTML block page)."""
    match = _BOM_LSTRIP_RE.match(html)
    start = match.end() if match else 0
    if start >= len(html):
        return False
    first = html[start]
    # Raw JSON/XML (not wrapped in HTML)
    if first in ('{', '['):
        return True
    head = html[start:start + 500]
    # Browser-rendered JSON: browsers wrap raw JSON in <html><body><pre>{...}</pre>
    if head[:10].lower().startswith(('<html', '<!')):
        if re.search(r'<body[^>]*>\s*<pre[^>]*>\s*[{\[]', head, re.IGNORECASE):
            return True
        return False
    # Feed and sitemap XML only; other < prefixed content is HTML.
    return first == '<' and bool(_XML_DATA_ROOT_RE.match(html[start:start + 1024]))


def _structural_integrity_check(
    html: str, *, truncated: bool = False
) -> Tuple[bool, str]:
    """
    Tier 3: Structural integrity check for pages that pass pattern detection
    but are structurally broken — incomplete renders, anti-bot redirects, empty shells.

    Applies to HTML pages of any size (including > 50KB SPA/challenge shells)
    that aren't JSON/XML.

    Returns:
        Tuple of (is_blocked, reason).
    """
    html_len = len(html)

    if truncated or _looks_like_data(html):
        return False, ""

    signals = []

    # Signal 1: No <body> tag — definitive structural failure.
    # Only meaningful for full HTML documents (<html>/<!) and plain text. An
    # HTML fragment (e.g. a css_selector-wrapped result starting with <div)
    # legitimately has no <body> tag, so its absence is not a structural
    # failure there — the remaining content/text signals handle fragments.
    # Strip leading whitespace and BOM (U+FEFF) by offset slice without
    # allocating a copy of multi-megabyte documents.
    match = _BOM_LSTRIP_RE.match(html)
    start = match.end() if match else 0
    _head = html[start:start + 10].lower()
    _is_fragment = _head.startswith("<") and not _head.startswith(("<html", "<!"))
    body_start = _body_start(html)
    if not _is_fragment and body_start is None:
        return True, f"Structural: no <body> tag ({html_len} bytes)"

    # Signal 2 & 3: Minimal visible text and missing semantic content elements
    # evaluated on the cleaned DOM so <script>/<style>/<noscript>/hidden subtrees
    # (and literal HTML tags embedded inside JS bundles) cannot spoof content.
    body = _clean_body_tree(html, body_start)
    if body is not None:
        visible_len = len(body.text_content().strip())
        has_content_element = any(
            el.tag in _CONTENT_ELEMENT_TAGS and bool(el.text_content().strip())
            for el in body.iter()
        )
    else:
        # Unparseable markup: regex fallback without hidden-element exclusion.
        fallback_window = (
            html[body_start:body_start + BLOCK_EVIDENCE_CHARS]
            if body_start is not None
            else html[:BLOCK_EVIDENCE_CHARS]
        )
        body_match = re.search(
            r'<body\b[^>]*>([\s\S]*)</body>', fallback_window, re.IGNORECASE
        )
        body_content = body_match.group(1) if body_match else fallback_window
        stripped, _ = _inline_evidence(body_content)
        visible_len = len(_TAG_RE.sub('', stripped).strip())
        has_content_element = bool(_CONTENT_ELEMENTS_RE.search(stripped))
    if visible_len < 50:
        signals.append("minimal_text")

    if not has_content_element:
        signals.append("no_content_elements")

    # Signal 4: Script-heavy shell — scripts present but no content
    has_scripts = bool(_SCRIPT_TAG_RE.search(html))
    if has_scripts and not has_content_element and visible_len < 100:
        signals.append("script_heavy_shell")

    # Scoring
    signal_count = len(signals)
    if signal_count >= 2:
        return True, f"Structural: {', '.join(signals)} ({html_len} bytes, {visible_len} chars visible)"

    if signal_count == 1 and html_len < 5000:
        return True, f"Structural: {signals[0]} on small page ({html_len} bytes, {visible_len} chars visible)"

    return False, ""


def is_blocked(
    status_code: Optional[int],
    html: str,
    error_message: Optional[str] = None,
    *,
    truncated: bool = False,
) -> Tuple[bool, str]:
    """
    Detect if a crawl result indicates anti-bot blocking.

    Uses layered detection to maximize coverage while minimizing false positives:
    - Tier 1 patterns (structural markers) trigger on any page size
    - Tier 2 patterns (generic terms) only trigger on short pages (< 10KB)
    - Tier 3 structural integrity catches silent blocks and empty shells
    - Status-code checks require corroborating content signals

    Args:
        status_code: HTTP status code from the response.
        html: Raw HTML content from the response.
        error_message: Error message from the crawl result, if any.

    Returns:
        Tuple of (is_blocked, reason). reason is empty string when not blocked.
    """
    html = html or ""
    html_len = len(html)

    # --- HTTP 429 is always rate limiting ---
    if status_code == 429:
        return True, "HTTP 429 Too Many Requests"

    # Fastly's HTTP 200 interstitial can exceed both size-based tiers. Require
    # its actual title AND challenge script, not article text or quoted markup.
    if _FASTLY_CHALLENGE_SCRIPT_RE.search(html[:BLOCK_EVIDENCE_CHARS]):
        try:
            document = lxml_html.document_fromstring(html[:BLOCK_EVIDENCE_CHARS])
            title = document.find(".//title")
            if (
                title is not None
                and re.fullmatch(r"\s*Client\s+Challenge\s*", title.text_content(), re.IGNORECASE)
                and any(
                    _FASTLY_CHALLENGE_SCRIPT_RE.match(script.get("src") or "")
                    for script in document.iter("script")
                )
            ):
                return True, "Fastly client challenge"
        except (etree.ParserError, ValueError):
            pass

    # --- Check for tier 1 patterns (high confidence, any page size) ---
    # First check the raw start of the page (fast path for small pages).
    # Then, for large pages, also check a stripped version (scripts/styles
    # removed) because modern block pages bury text under 100KB+ of CSS/JS.
    snippet = html[:15000]
    if snippet:
        for pattern, reason in _TIER1_PATTERNS:
            if pattern.search(snippet):
                return True, reason

    # Do not treat a site-wide sensor inside script code as visible challenge
    # text. Only block-specific script markers count inside the removed spans.
    markup, script_challenge = _inline_evidence(html[:BLOCK_EVIDENCE_CHARS])
    if html_len > 15000:
        for pattern, reason in _TIER1_PATTERNS:
            if pattern.search(markup, 0, 30000):
                return True, reason
    if script_challenge:
        return True, "Anti-bot script marker in <script>"

    # --- HTTP 403/503 — always blocked for non-data HTML responses ---
    # Rationale: 403/503 are never the content the user wants. Modern block pages
    # (Reddit, LinkedIn, etc.) serve full SPA shells that exceed 100KB, so
    # size-based filtering misses them. Even for a legitimate auth error, the
    # fallback (Web Unlocker) will also get 403 and we correctly report failure.
    # False positives are cheap — the fallback mechanism rescues them.
    if status_code in (403, 503) and not _looks_like_data(html):
        if html_len < _EMPTY_CONTENT_THRESHOLD:
            return True, f"HTTP {status_code} with near-empty response ({html_len} bytes)"
        # For large pages, strip scripts/styles to find block text in the
        # actual content (Reddit hides it under 180KB of inline CSS).
        # Check tier 2 patterns regardless of page size.
        if html_len > _TIER2_MAX_SIZE:
            _check_snippet = markup[:30000]
        else:
            _check_snippet = snippet
        for pattern, reason in _TIER2_PATTERNS:
            if pattern.search(_check_snippet):
                return True, f"{reason} (HTTP {status_code}, {html_len} bytes)"
        # Even without a pattern match, a non-data 403/503 HTML page is
        # almost certainly a block. Flag it so the fallback gets a chance.
        return True, f"HTTP {status_code} with HTML content ({html_len} bytes)"

    # --- Tier 2 patterns on other 4xx/5xx + short page ---
    if status_code and status_code >= 400 and html_len < _TIER2_MAX_SIZE:
        for pattern, reason in _TIER2_PATTERNS:
            if pattern.search(snippet):
                return True, f"{reason} (HTTP {status_code}, {html_len} bytes)"

    # --- Cloudflare interstitial title at any size or status ---
    # Checked after the vendor-specific tiers so their reasons win; a 200-status
    # challenge carries enough inline CSS/JS to exceed the Tier 2 size cap.
    if _CF_INTERSTITIAL_TITLE_RE.search(snippet):
        return True, "Cloudflare interstitial"

    # --- HTTP 200 + near-empty content (JS-rendered empty page) ---
    if status_code == 200:
        stripped = html.strip()
        if len(stripped) < _EMPTY_CONTENT_THRESHOLD and not _looks_like_data(html):
            return True, f"Near-empty content ({len(stripped)} bytes) with HTTP 200"

    # --- Tier 3: Structural integrity (catches silent blocks, redirects, incomplete renders) ---
    _blocked, _reason = _structural_integrity_check(html, truncated=truncated)
    if _blocked:
        return True, _reason

    return False, ""
