"""robots.txt matching per RFC 9309 on every supported Python.

CPython's urllib.robotparser gained '*' and '$' wildcards, longest-match
precedence, and correct handling of a bare '?' only in some patch releases of
3.13 and 3.14 (older ones, and all of 3.12 which the Docker image runs, match
literal prefixes in file order). `robots_allows` therefore probes the stock
parser once and uses it only when it already behaves correctly; otherwise it
applies `RobotsRules`, a small RFC 9309 matcher.
"""
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Final, List, Tuple
from urllib.parse import urldefrag
from urllib.robotparser import RobotFileParser

_TOKEN: Final = re.compile(r"%[0-9A-Fa-f]{2}|.", re.DOTALL)
# Decoding these would merge a path byte with a URL delimiter or a '%' escape.
_KEPT_ENCODED: Final = frozenset("?#/%")
_SCHEME_AND_HOST: Final = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://[^/?#]*")


def _encoded(byte: int) -> str:
    return "%%%02X" % byte


def _atoms(text: str) -> List[str]:
    """Split text into comparable units, one per octet.

    A '%XX' escape for a plain printable character equals that character, so
    '%2A' and '*' compare equal as literal text; escapes for '?', '#', '/', '%',
    controls, and non-ASCII octets stay as upper-case '%XX' units, so an
    encoded '%3F' never equals the '?' that starts a query. A raw '%' that
    starts no escape becomes '%25', which keeps every '%XX' unit unambiguous
    (no substitute characters are involved).
    """
    units: List[str] = []
    for token in _TOKEN.findall(text):
        if len(token) == 3 and token[0] == "%":
            byte = int(token[1:], 16)
            if 0x21 <= byte <= 0x7E and chr(byte) not in _KEPT_ENCODED:
                units.append(chr(byte))
            else:
                units.append(_encoded(byte))
        elif token == "%":
            units.append("%25")
        elif ord(token) < 0x80:
            units.append(token)
        else:
            units.extend(_encoded(byte) for byte in token.encode("utf-8"))
    return units


@dataclass(frozen=True)
class _Rule:
    allow: bool
    pattern: "re.Pattern[str]"
    length: int


def _compile_rule(value: str, allow: bool) -> _Rule:
    """Compile a rule path; only raw '*' and a final raw '$' are special."""
    tokens = _TOKEN.findall(value)
    parts: List[str] = []
    for position, token in enumerate(tokens):
        if token == "*":
            parts.append(".*")
        elif token == "$" and position == len(tokens) - 1:
            parts.append(r"\Z")
        else:
            parts.extend(re.escape(unit) for unit in _atoms(token))
    length = sum(1 if token in ("*", "$") else len(_atoms(token)) for token in tokens)
    return _Rule(allow=allow, pattern=re.compile("".join(parts), re.DOTALL), length=length)


def _request_target(url: str) -> str:
    """Path plus query of a URL, without scheme, host, or fragment."""
    target = _SCHEME_AND_HOST.sub("", urldefrag(url)[0], count=1)
    return target if target.startswith("/") else "/" + target


class RobotsRules:
    """Parsed robots.txt groups with RFC 9309 longest-match precedence."""

    def __init__(self, robots_text: str) -> None:
        self._groups: List[Tuple[List[str], List[_Rule]]] = []
        agents: List[str] = []
        rules: List[_Rule] = []
        collecting_agents = False
        for raw_line in robots_text.splitlines():
            key, separator, value = raw_line.partition("#")[0].partition(":")
            if not separator:
                continue
            key, value = key.strip().lower(), value.strip()
            if key == "user-agent":
                if not collecting_agents:
                    agents, rules = [], []
                    self._groups.append((agents, rules))
                    collecting_agents = True
                agents.append(value.lower())
            elif key in ("allow", "disallow"):
                collecting_agents = False
                if value:
                    rules.append(_compile_rule(value, allow=key == "allow"))

    def can_fetch(self, user_agent: str, url: str) -> bool:
        product = user_agent.split("/")[0].lower()
        named = [
            (agent, rules)
            for agents, rules in self._groups
            for agent in agents
            if agent != "*" and agent in product
        ]
        if named:
            longest = max(len(agent) for agent, _ in named)
            applicable = [rule for agent, rules in named if len(agent) == longest for rule in rules]
        else:
            applicable = [
                rule for agents, rules in self._groups if "*" in agents for rule in rules
            ]
        target = "".join(_atoms(_request_target(url)))
        best: Tuple[int, bool] = (-1, True)
        for rule in applicable:
            if rule.pattern.match(target) and (rule.length, rule.allow) > best:
                best = (rule.length, rule.allow)
        return best[1]


# Each case is (robots.txt, url path, expected can_fetch) taken from behavior
# the stock parser must have before it is trusted.
_NATIVE_PROBES: Final = (
    ("Disallow: /*?", "/a?q=1", False),
    ("Disallow: /*?", "/a", True),
    ("Disallow: /a*b$", "/axb", False),
    ("Disallow: /a*b$", "/axbc", True),
    ("Allow: /public/*.html\nDisallow: /", "/public/a.html", True),
    ("Allow: /\nDisallow: /private/", "/private/report", False),
    ("Disallow: /price%24", "/price", True),
)


@lru_cache(maxsize=1)
def _stdlib_matches_rfc9309() -> bool:
    for rules, path, expected in _NATIVE_PROBES:
        parser = RobotFileParser()
        parser.parse(f"User-agent: *\n{rules}".splitlines())
        if parser.can_fetch("probe", f"http://probe.invalid{path}") is not expected:
            return False
    return True


def robots_allows(robots_text: str, user_agent: str, url: str) -> bool:
    """Whether robots.txt text lets user_agent fetch url."""
    if _stdlib_matches_rfc9309():
        parser = RobotFileParser()
        parser.parse(robots_text.splitlines())
        return parser.can_fetch(user_agent, urldefrag(url)[0])
    return RobotsRules(robots_text).can_fetch(user_agent, url)
