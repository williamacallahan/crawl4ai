"""Find where an HTML prefix cut mid-document can safely end."""

import re

_TAG = re.compile(r"""</?([A-Za-z][^\s/>"']*)[^>"']*(?:(?:"[^"]*"|'[^']*')[^>"']*)*>""")
_RAW_TEXT_TAGS = frozenset({"script", "style", "textarea", "title"})
_CLOSERS = {name: re.compile(rf"</{name}\b", re.IGNORECASE) for name in _RAW_TEXT_TAGS}


def closed_prefix_length(prefix: str) -> int:
    """Length of the longest prefix that ends outside an unfinished construct.

    A cut inside text keeps all the text. A cut inside a start or end tag, a
    comment, a CDATA section, a declaration, or a script, style, textarea or
    title element backs up to where that construct began.
    """
    position = 0
    while True:
        start = prefix.find("<", position)
        if start == -1:
            return len(prefix)
        following = prefix[start + 1:start + 2]
        if prefix.startswith("<!--", start):
            end = prefix.find("-->", start + 4)
            terminator = 3
        elif prefix.startswith("<![CDATA[", start):
            end = prefix.find("]]>", start + 9)
            terminator = 3
        elif following in ("!", "?"):
            end = prefix.find(">", start + 2)
            terminator = 1
        elif following.isalpha() or (following == "/" and prefix[start + 2:start + 3].isalpha()):
            tag = _TAG.match(prefix, start)
            if tag is None:
                return start
            position = tag.end()
            name = tag.group(1).lower()
            if name in _RAW_TEXT_TAGS and not tag.group(0).startswith("</") and not tag.group(0).endswith("/>"):
                closer = _CLOSERS[name].search(prefix, position)
                if closer is None:
                    return start
                position = closer.start()
            continue
        else:
            position = start + 1
            continue
        if end == -1:
            return start
        position = end + terminator
