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


def _closed_prefix_length(html: str, end: int) -> int:
    """Scan forward only. Omit an unfinished raw element rather than inventing a
    closing tag (plaintext has none) or emitting a fragment of inline code.
    """
    pos = 0
    raw = ""
    raw_start = 0
    while pos < end:
        if raw:
            close = html.find("</", pos, end)
            if close == -1:
                return raw_start
            pos = close + 2
            after = pos + len(raw)
            if after >= end or html[pos:after].lower() != raw or html[after] not in _NAME_END:
                continue
            start = raw_start  # An incomplete end tag still belongs to the raw element.
            pos = after
            raw = ""
        else:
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
                        raw_start, raw = start, name
            elif html[pos] not in "!?":
                continue  # Literal '<' in ordinary text.
        # Ignore '>' inside quoted attributes. Each character is visited at most
        # once, including when the cutoff falls in a long tag name or attribute.
        while pos < end and html[pos] != ">":
            if html[pos] in "\"'":
                pos = html.find(html[pos], pos + 1, end)
                if pos == -1:
                    return start
            pos += 1
        if pos == end:
            return start
        pos += 1
    return raw_start if raw else end
