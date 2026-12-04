"""Bound rendered HTML without encoding or tokenizing the whole capture."""

from string import ascii_letters, digits, hexdigits

_RAW_TEXT = {"script", "style", "title", "textarea", "xmp", "iframe", "noembed", "noframes", "noscript"}
_NAME_END = " \t\r\n\f/>"


def utf8_size(html: str) -> int:
    if html.isascii():
        return len(html)
    return sum(len(html[i:i + 65536].encode(errors="ignore")) for i in range(0, len(html), 65536))


def bounded_prefix(html: str, limit: int) -> tuple[str, int | None]:
    size = utf8_size(html)
    if size <= limit:
        return html, None
    if not html.isascii():
        # Count only complete UTF-8 characters; ignore lone surrogates exactly as
        # sanitize_input_encode does. Even a page of surrogates cannot inflate the prefix.
        prefix = bytearray()
        for i in range(0, len(html), 65536):
            prefix.extend(html[i:i + 65536].encode(errors="ignore")[:limit - len(prefix)])
            if len(prefix) == limit:
                break
        html = prefix.decode(errors="ignore")
    return html[:_closed_prefix_length(html, min(limit, len(html)))], size


def _tag_end(html: str, pos: int, end: int) -> int:
    while pos < end:
        if html[pos] == ">":
            return pos + 1
        if html[pos] in "\"'":
            pos = html.find(html[pos], pos + 1, end)
            if pos < 0:
                break
        pos += 1
    return -1


def raw_element_end(html: str, name: str, pos: int, end: int) -> int:
    """Exclusive end of a raw element, or -1 if its opening or closing tag is cut.

    pos follows the opening tag name. In legacy comment-escaped script data,
    a literal <script> is double-escaped: its first </script> is data, not markup.
    """
    pos = _tag_end(html, pos, end)
    escaped = double_escaped = False
    while 0 <= pos < end:
        if not escaped:
            pos = html.find("<" if name == "script" else "</", pos, end)
            if pos == -1:
                break
            if name == "script" and html.startswith("<!--", pos, end):
                escaped = True
                pos += 2  # The two dashes can also begin the escape terminator.
                continue
        elif html.startswith("-->", pos, end):
            escaped = double_escaped = False
            pos += 3
            continue
        elif html[pos] != "<":
            pos += 1
            continue
        closing = html.startswith("</", pos, end)
        pos += 2 if closing else 1
        after = pos + len(name)
        if after >= end or html[after] not in _NAME_END or html[pos:after].lower() != name:
            continue
        if closing and not double_escaped:
            return _tag_end(html, after, end)
        if escaped:
            double_escaped = not closing
        pos = after
    return -1


def _closed_prefix_length(html: str, end: int) -> int:
    """Omit incomplete constructs rather than emitting a fragment of inline code."""
    pos = 0
    while pos < end:
        start = html.find("<", pos, end)
        if start == -1:
            amp = html.rfind("&", pos, end)
            if amp >= 0:
                i = amp + 1
                alphabet = ascii_letters + digits
                if html.startswith("#", i, end):
                    i += 1
                    alphabet = digits
                    if i < end and html[i] in "xX":
                        i += 1
                        alphabet = hexdigits
                while i < end and html[i] in alphabet:
                    i += 1
                if i == end:
                    return amp
            return end
        pos = start + 1
        closer = None
        if html.startswith("<!--", start, end):
            pos, closer = start + 4, "-->"
        elif html.startswith("<![CDATA[", start, end):
            pos, closer = start + 9, "]]>"
        if closer:
            close = html.find(closer, pos, end)
            if close == -1:
                return start
            pos = close + len(closer)
            continue
        closing = html.startswith("/", pos, end)
        if closing:
            pos += 1
        if pos == end:
            return start
        if html[pos] in ascii_letters:
            name_start = pos
            while pos < end and html[pos] not in _NAME_END:
                pos += 1
            if not closing and pos - name_start <= len("plaintext"):
                name = html[name_start:pos].lower()
                if name == "plaintext":
                    return start
                if name in _RAW_TEXT:
                    pos = raw_element_end(html, name, pos, end)
                    if pos == -1:
                        return start
                    continue
        elif html[pos] not in "!?":
            continue  # Literal '<' in ordinary text.
        pos = _tag_end(html, pos, end)
        if pos == -1:
            return start
    return end
