"""robots.txt matching follows RFC 9309 whatever the interpreter's urllib.robotparser does.

CPython 3.12 (the Docker image) and early 3.13/3.14 releases match literal
prefixes in file order; later ones have wildcards and longest-match precedence.
`robots_allows` probes the stock parser and falls back to `RobotsRules`, so every
rule below is also checked against `RobotsRules` directly on every interpreter.
"""
import asyncio

import pytest

from crawl4ai.robots_rules import RobotsRules, robots_allows
from crawl4ai.utils import RobotsParser


def _rules_engine(robots_text, user_agent, url):
    return RobotsRules(robots_text).can_fetch(user_agent, url)


@pytest.fixture(params=[robots_allows, _rules_engine], ids=["dispatch", "rules"])
def allows(request):
    def check(rules, path, user_agent="bot"):
        return request.param(rules, user_agent, f"http://example.com{path}")

    return check


QUERY_RULES = "User-agent: *\nDisallow: /*?\n"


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


@pytest.mark.parametrize(
    "rules, path, expected",
    [
        ("Allow: /\nDisallow: /private/", "/private/report", False),
        ("Disallow: /private/\nAllow: /", "/private/report", False),
        ("Allow: /\nDisallow: /private/", "/public", True),
        ("Disallow: /\nAllow: /public/*.html", "/public/a.html", True),
        ("Allow: /public/*.html\nDisallow: /", "/public/a.html", True),
        ("Allow: /public/*.html\nDisallow: /", "/public/a.pdf", False),
        ("Allow: /page\nDisallow: /page", "/page", True),
        ("Disallow: /page\nAllow: /page", "/page", True),
        ("Disallow: /*?\nAllow: /*?ok=1", "/a?ok=1", True),
        ("Disallow: /*?\nAllow: /*?ok=1", "/a?bad=1", False),
    ],
)
def test_longest_matching_rule_wins_and_allow_wins_ties(rules, path, expected, allows):
    """RFC 9309 section 2.2.2: specificity, not file order, decides; Allow wins a tie."""
    assert allows(f"User-agent: *\n{rules}\n", path) is expected


@pytest.mark.parametrize(
    "path, expected",
    [("/a?q=1", False), ("/a", True), ("/a#section", True), ("/a?q=1#top", False)],
)
def test_bare_query_rule_and_fragments(path, expected, allows):
    assert allows("User-agent: *\nDisallow: /*?\n", path) is expected


@pytest.mark.parametrize(
    "rule, path, expected",
    [
        ("Disallow: /page", "/page#anything", False),
        ("Disallow: /page$", "/page#anything", False),
        ("Disallow: /a%3Fb", "/a?b", True),
        ("Disallow: /a%3Fb", "/a%3Fb", False),
        ("Disallow: /a%3fb", "/a%3Fb", False),
        ("Disallow: /a?b", "/a?b", False),
        ("Disallow: /a?b", "/a%3Fb", True),
    ],
)
def test_fragment_dropped_and_encoded_question_mark_is_not_a_query(rule, path, expected, allows):
    assert allows(f"User-agent: *\n{rule}\n", path) is expected


@pytest.mark.parametrize(
    "rule, path, expected",
    [
        ("Disallow: /\ue000", "/*", True),
        ("Disallow: /\ue001", "/$", True),
        ("Disallow: /\ue000", "/\ue000", False),
        ("Disallow: /2%2A2", "/2\ue0002", True),
        ("Disallow: /%25%2A", "/%25*", False),
        ("Disallow: /caf\u00e9", "/caf%C3%A9", False),
    ],
)
def test_private_use_characters_do_not_collide_with_encoded_specials(rule, path, expected, allows):
    """A U+E000-style character in a rule or URL is ordinary text, never a stand-in for '*' or '$'."""
    assert allows(f"User-agent: *\n{rule}\n", path) is expected


def test_named_group_beats_wildcard_group(allows):
    rules = "User-agent: *\nDisallow: /\n\nUser-agent: goodbot\nAllow: /\nDisallow: /secret\n"
    assert allows(rules, "/page", user_agent="goodbot/1.0") is True
    assert allows(rules, "/secret", user_agent="goodbot/1.0") is False
    assert allows(rules, "/page", user_agent="other") is False
