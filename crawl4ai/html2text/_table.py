"""Place HTML table cells before rendering them as Markdown or structured data."""

from copy import deepcopy
from itertools import groupby
import re
from typing import NamedTuple

from lxml import etree


MAX_EXPANDED_TABLE_CELLS = 50_000


class TableGridError(ValueError):
    """The table cannot safely be represented as a rectangular grid."""


class TableBudget:
    """Limit projected output, not just the number of references to source cells."""

    def __init__(self):
        self.remaining = 1_000_000

    def reserve(self, size: int) -> None:
        if size > min(100_000, self.remaining):
            raise TableGridError("expanded table exceeds the text budget")
        self.remaining -= size


class Slot(NamedTuple):
    cell: etree._Element
    origin: bool


def parse_span(span: str | None, attribute: str) -> int:
    """Parse an HTML span without allocating beyond browser span limits."""
    if not span:
        return 1
    match = re.match(r"[ \t\n\r\f]*\+?([0-9]+)", span)
    if match is None:
        return 1
    digits = match.group(1).lstrip("0") or "0"
    limit = 1000 if attribute == "colspan" else 65534
    value = limit if len(digits) > 5 else min(int(digits), limit)
    return max(1, value) if attribute == "colspan" else value


def has_span(cell) -> bool:
    return parse_span(cell.get("colspan"), "colspan") > 1 or parse_span(cell.get("rowspan"), "rowspan") != 1


def table_rows(table: etree._Element) -> list[etree._Element]:
    # Footer rows render last even when their element precedes the body.
    return table.xpath("./tr | ./thead/tr | ./tbody/tr") + table.xpath("./tfoot/tr")


def heading_count(table, rows) -> int:
    """Only one leading, uninterrupted band can own the whole table."""
    heads = table.findall("thead")
    if not rows or len(heads) > 1 or (heads and rows[0].getparent() is not heads[0]):
        return 0
    count = 0
    body = False
    grouped = True
    for index, row in enumerate(rows):
        cells = list(row.iterchildren("th", "td"))
        th = [c for c in cells if c.tag == "th"]
        scoped = any(c.get("scope", "").lower() in ("row", "rowgroup") for c in cells)
        if heads and row.getparent() is heads[0]:
            if scoped or (body and th):
                return 0
            if not th or count:
                body |= any("".join(c.itertext()).strip() for c in cells if c.tag == "td")
            count += 1
            continue
        if (not heads and grouped and index == count and index + 1 < len(rows)
                and row.getparent() is rows[0].getparent() and row.getparent().tag != "tfoot"
                and th and len(th) == len(cells) and not scoped):
            count += 1
            grouped = any(parse_span(c.get("colspan"), "colspan") > 1 for c in th)
            continue
        if not count:
            return 0
        # Consecutive th-only rows after a leaf can be observations (e.g.
        # a full-width total). A new band after data cannot own earlier rows.
        if not heads and not body and len(th) == len(cells):
            continue
        body = True
        columns = [c for c in th if c.get("scope", "").lower() not in ("row", "rowgroup")]
        if columns and (any(c.get("scope", "").lower() in ("col", "colgroup")
                            or parse_span(c.get("colspan"), "colspan") > 1 for c in columns)
                        or not any("".join(c.itertext()).strip() for c in cells if c.tag == "td")):
            return 0
    return count


def table_grid(rows) -> tuple[list[list[Slot | None]], int]:
    """Place all cells, resetting pending row spans at each row group."""
    grid: list[list[Slot | None]] = []
    width = 0
    for _, group in groupby(rows, key=lambda row: row.getparent()):
        group_rows = list(group)
        pending: dict[int, tuple[Slot, int]] = {}
        for index, row in enumerate(group_rows):
            slots = [None] * (max(pending, default=-1) + 1)
            for column, (slot, _) in pending.items():
                slots[column] = slot
            pending = {column: carry for column, carry in pending.items() if carry[1] > index}
            column = 0
            for cell in row.iterchildren("td", "th"):
                while column < len(slots) and slots[column] is not None:
                    column += 1
                stop = column + parse_span(cell.get("colspan"), "colspan")
                width = max(width, stop)
                if len(rows) * width > MAX_EXPANDED_TABLE_CELLS:
                    raise TableGridError("grid exceeds the size limit")
                if any(slots[column:stop]):
                    raise TableGridError("overlapping spans")
                slots.extend([None] * (stop - len(slots)))
                slots[column] = Slot(cell, True)
                continuation = Slot(cell, False)
                slots[column + 1:stop] = [continuation] * (stop - column - 1)
                rowspan = parse_span(cell.get("rowspan"), "rowspan") or (len(group_rows) - index)
                if rowspan > 1 and index + 1 < len(group_rows):
                    expires = index + rowspan - 1
                    for covered in range(column, stop):
                        pending[covered] = continuation, expires
                column = stop
            grid.append(slots)
    return grid, width


# Skip raw text, comments and preserved subtrees. Parse only candidate fragments,
# not the entire page, and never mix nested grids with their outer table.
_ATTRIBUTES = r"""(?:[^<>"']++|"[^"]*+"|'[^']*+')*+"""
_RAW_TEXT = r"(?P<raw>script|style|textarea|title)\b" + _ATTRIBUTES + r">.*?(?:</(?P=raw)\s*>|$)"


_TABLE_TOKENS = re.compile(
    rf"<(?:!--.*?(?:-->|$)|{_RAW_TEXT}|(?P<close>/)?(?P<tag>[a-z][a-z0-9:._-]*+){_ATTRIBUTES}>)",
    re.ASCII | re.IGNORECASE | re.DOTALL,
)


def _candidate_tables(source, span_pattern, preserve_tags):
    depth = preserved = 0
    excluded = False
    start = 0
    for token in _TABLE_TOKENS.finditer(source):
        if token["tag"] is None:
            continue
        tag = token["tag"].lower()
        closing = token["close"] is not None
        if tag in preserve_tags:
            if closing:
                preserved = max(0, preserved - 1)
            elif not token[0].endswith("/>"):
                preserved += 1
                excluded |= depth > 0
        if tag != "table":
            continue
        if not closing:
            if depth == 0:
                start = token.start()
                excluded = bool(preserved)
            depth += 1
        elif depth:
            depth -= 1
            if not depth and not excluded and span_pattern.search(source, start, token.end()):
                yield start, token.end()


def _append_text(element, text):
    if len(element):
        element[-1].tail = (element[-1].tail or "") + text
    else:
        element.text = (element.text or "") + text


_BLOCK_IN_CELL = (
    "blockquote", "dd", "div", "dl", "dt", "h1", "h2", "h3", "h4", "h5", "h6",
    "hr", "li", "ol", "p", "pre", "ul",
)


def _inline_cells(rows):
    # A block or list break would detach every cell to its right.
    for row in rows:
        for cell in row.iterchildren("td", "th"):
            for child in cell.iterdescendants(*_BLOCK_IN_CELL):
                child.tag = "span"
                child.text = " " + (child.text or "")
                child.tail = " " + (child.tail or "")


def _plain_table(table, rows):
    block = etree.Element("div")
    for caption in table.xpath("./caption"):
        caption.tag = "p"
        block.append(caption)
    for row in rows:
        row.tag = "p"
        block.append(row)
        for cell in row.iterchildren("td", "th"):
            cell.tag = "span"
            cell.tail = " " + (cell.tail or "") + " "
        for child in row.iterdescendants("br"):
            child.tag = "span"
            child.tail = " " + (child.tail or "")
    return block


def _render_grid(table, rows, budget, baseurl):
    grid, width = table_grid(rows)
    count = heading_count(table, rows)
    # Count label markup (including links resolved against the base URL) before
    # copying it. Body continuations stay blank: a total is not another sale.
    paths = [[] for _ in range(width)]
    # Body text appears only once. Charge delimiters, padding, and each copy
    # of a heading (including the base URL of its links) before cloning it.
    height = len(rows) - count + 2
    size = (3 * width + 4) * height + 3 * width
    for slots in grid[:count]:
        for col, slot in enumerate(slots):
            if not slot or not slot.origin:
                continue
            cell = slot.cell
            label = " ".join("".join(cell.itertext()).split())
            if not label and cell.find(".//img") is None:
                continue
            span = parse_span(cell.get("colspan"), "colspan")
            markup = (cell.text or "") + "".join(etree.tostring(c, encoding="unicode", method="html") for c in cell)
            links = sum(1 for _ in cell.iterdescendants("a", "img"))
            size += span * (len(markup) + markup.count("|") + markup.count("\\") + len(baseurl) * links + 1)
            for column in range(col, col + span):
                paths[column].append((label, cell))
    budget.reserve(size)

    header = etree.Element("tr")
    rows[0].addprevious(header)
    for path in paths:
        heading = etree.SubElement(header, "th")
        seen = set()
        for label, cell in path:
            if label and label in seen:
                continue
            _append_text(heading, (" " if seen else "") + (cell.text or ""))
            heading.extend(deepcopy(child) for child in cell)
            seen.add(label)
    for row in rows[:count]:
        row.getparent().remove(row)
    for row, slots in zip(rows[count:], grid[count:]):
        for cell in row.iterchildren("td", "th"):
            row.remove(cell)
        for column in range(width):
            slot = slots[column] if column < len(slots) else None
            if slot is not None and slot.origin:
                row.append(slot.cell)
            else:
                etree.SubElement(row, "td")
    for footer in table.xpath("./tfoot"):
        table.append(footer)
    return table


def _normalize_table(source, budget, baseurl):
    parser = etree.HTMLParser()
    root = etree.HTML(source, parser=parser)
    if root is None or parser.error_log.filter_from_fatals():
        return source
    table = root.find(".//table")
    if table is None:
        return source
    if table.get("role", "").lower() in {"presentation", "none"}:
        # A layout table containing only a single data table has no grid or
        # text of its own. Never unwrap a sibling, caption or surrounding text.
        while table.tag in ("table", "tbody", "tr", "td") and len(table) == 1:
            if (table.text or "").strip() or (table[0].tail or "").strip():
                return source
            table = table[0]
            if table.tag == "table":
                break
        else:
            return source
    if table.find(".//table") is not None or table.get("role", "").lower() in {"presentation", "none"}:
        return source
    rows = table_rows(table)
    _inline_cells(rows)
    try:
        if any(cell.tail and cell.tail.strip() for row in rows for cell in row.iterchildren("td", "th")):
            raise TableGridError("text between cells")
        if not any(has_span(cell) for row in rows for cell in row.iterchildren("td", "th")):
            return source
        result = _render_grid(table, rows, budget, baseurl)
    except TableGridError:
        result = _plain_table(table, rows)
    return etree.tostring(result, encoding="unicode", method="html", with_tail=False)


def normalize_spanning_tables(source: str, span_pattern, preserve_tags, baseurl: str) -> str:
    parts = []
    budget = TableBudget()
    previous = 0
    for start, stop in _candidate_tables(source, span_pattern, preserve_tags):
        parts.extend((source[previous:start], _normalize_table(source[start:stop], budget, baseurl)))
        previous = stop
    if not parts:
        return source
    parts.append(source[previous:])
    return "".join(parts)
