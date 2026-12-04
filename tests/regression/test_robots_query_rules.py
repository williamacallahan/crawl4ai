"""robots.txt rules ending in a bare '?' must not deny the whole site (upstream f56c69e9).

urllib drops the trailing '?', which the wildcard patch in crawl4ai.utils turns
into the regex '^/.*'. _preserve_bare_query rewrites the rule to the equivalent
'/*?*', which survives the round trip.
"""
import asyncio

import pytest

from crawl4ai.utils import RobotsParser, _preserve_bare_query

QUERY_RULES = "User-agent: *\nDisallow: /*?\n"


@pytest.mark.parametrize(
    "line, expected",
    [
        ("Disallow: /*?", "Disallow: /*?*"),
        ("Allow: /*?", "Allow: /*?*"),
        ("DISALLOW:/*?", "DISALLOW: /*?*"),
        ("Disallow: /*?*", "Disallow: /*?*"),
        ("Disallow: /private/", "Disallow: /private/"),
        ("Sitemap: https://example.com/sitemap.xml?", "Sitemap: https://example.com/sitemap.xml?"),
    ],
)
def test_preserve_bare_query_line_rewriting(line, expected):
    assert _preserve_bare_query(line) == expected


def _can_fetch(rules, path, tmp_path):
    """can_fetch for a host whose rules are pre-seeded in the cache.

    Nothing listens on the host and a failed fetch means 'allowed', so a denial
    can only come from the cached rules.
    """
    host = "localhost:8098"
    parser = RobotsParser(cache_dir=str(tmp_path))
    parser._cache_rules(host, rules)
    return asyncio.run(parser.can_fetch(f"http://{host}{path}", "bot"))


@pytest.mark.parametrize("path", ["/", "/article", "/a/b/c"])
def test_query_disallow_keeps_plain_urls_crawlable(path, tmp_path):
    assert _can_fetch(QUERY_RULES, path, tmp_path) is True


@pytest.mark.parametrize("path", ["/?page=2", "/article?ref=x", "/a/b?x=1&y=2"])
def test_query_disallow_denies_query_urls(path, tmp_path):
    assert _can_fetch(QUERY_RULES, path, tmp_path) is False


def test_ordinary_rules_still_apply(tmp_path):
    rules = "User-agent: *\nDisallow: /private/\nAllow: /public/\n"
    assert _can_fetch(rules, "/public/page", tmp_path) is True
    assert _can_fetch(rules, "/private/secret", tmp_path) is False


@pytest.mark.parametrize(
    "path, expected",
    [
        ("/report.pdf", False),
        ("/deep/report.pdf", False),
        ("/report.pdf.html", True),
        ("/report.pdf?download=1", True),
    ],
)
def test_end_anchor_rules_apply_to_the_exact_end(path, expected, tmp_path):
    """'$' ends a rule (upstream 7b3fe23e); the stdlib parser hands it over as '%24'."""
    assert _can_fetch("User-agent: *\nDisallow: /*.pdf$\n", path, tmp_path) is expected


@pytest.mark.parametrize("path, expected", [("/", True), ("/page", False)])
def test_end_anchor_without_wildcard(path, expected, tmp_path):
    assert _can_fetch("User-agent: *\nAllow: /$\nDisallow: /\n", path, tmp_path) is expected


@pytest.mark.parametrize(
    "rule, path, expected",
    [
        ("Disallow: /price%24", "/price", True),
        ("Disallow: /price%24", "/price$", False),
        ("Disallow: /price%24", "/price%24", False),
        ("Disallow: /*/price%24", "/shop/price", True),
        ("Disallow: /2%2A2", "/2x2", True),
        ("Disallow: /2%2A2", "/2*2", False),
        ("Disallow: /2%2a2", "/2*2/more", False),
        ("Disallow: /*/2%2a2$", "/calc/2*2", False),
        ("Disallow: /*/2%2a2$", "/calc/2x2", True),
    ],
)
def test_percent_encoded_specials_stay_literal(rule, path, expected, tmp_path):
    """An encoded %24 or %2A names a literal '$' or '*' (upstream d59718d5)."""
    assert _can_fetch(f"User-agent: *\n{rule}\n", path, tmp_path) is expected
