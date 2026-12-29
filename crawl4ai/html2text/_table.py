"""Place HTML table cells before rendering them as Markdown or structured data."""

from copy import deepcopy
from html import escape
from html.parser import HTMLParser
from itertools import groupby, takewhile
import re
from typing import NamedTuple

from lxml import etree


MAX_EXPANDED_TABLE_CELLS = 50_000
_MAX_HEADER_MARKUP = 1_000_000
ROW_CELLS = "./td | ./th"
_SPAN_ATTRIBUTES = {"rowspan", "colspan"}


class TableGridError(ValueError):
    """The table cannot safely be represented as a rectangular grid."""


class Slot(NamedTuple):
    cell: etree._Element
    origin: bool


def cell_span(cell: etree._Element, attribute: str) -> int:
    """Parse an HTML span without allocating beyond browser span limits."""
    span = cell.get(attribute)
    if not span:
        return 1
    match = re.match(r"[ \t\n\r\f]*\+?([0-9]+)", span)
    if match is None:
        return 1
    digits = match.group(1).lstrip("0") or "0"
    limit = 1000 if attribute == "colspan" else 65534
    value = limit if len(digits) > 5 else min(int(digits), limit)
    return max(1, value) if attribute == "colspan" else value


def table_rows(table: etree._Element) -> list[etree._Element]:
    # Footer rows render last even when their element precedes the body.
    return table.xpath("./tr | ./thead/tr | ./tbody/tr") + table.xpath("./tfoot/tr")


def table_grid(
    rows: list[etree._Element], cell_selector: str = ROW_CELLS
) -> tuple[list[list[Slot | None]], int]:
    """Return the occupied slots (including continuations) and full grid width."""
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
            for cell in row.xpath(cell_selector):
                while column < len(slots) and slots[column] is not None:
                    column += 1
                stop = column + cell_span(cell, "colspan")
                width = max(width, stop)
                if len(rows) * width > MAX_EXPANDED_TABLE_CELLS:
                    raise TableGridError("grid exceeds the size limit")
                if any(slots[column:stop]):
                    raise TableGridError("overlapping spans")
                slots.extend([None] * (stop - len(slots)))
                slots[column] = Slot(cell, True)
                continuation = Slot(cell, False)
                slots[column + 1:stop] = [continuation] * (stop - column - 1)
                rowspan = cell_span(cell, "rowspan") or (len(group_rows) - index)
                if rowspan > 1 and index + 1 < len(group_rows):
                    expires = index + rowspan - 1
                    for covered in range(column, stop):
                        pending[covered] = continuation, expires
                column = stop
            grid.append(slots)
    return grid, width


class _SpanningTableRanges(HTMLParser):
    """Find offsets without reserializing markup outside spanned tables."""

    def __init__(self, source: str):
        super().__init__(convert_charrefs=False)
        self.source = source
        self.line_starts = [0, *(match.end() for match in re.finditer("\n", source))]
        self.ranges: list[tuple[int, int]] = []
        self.depth = 0
        self.nested = False
        self.has_span = False
        self.start = 0

    def _offset(self) -> int:
        line, column = self.getpos()
        return self.line_starts[line - 1] + column

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            if self.depth == 0:
                self.start = self._offset()
                self.nested = self.has_span = False
            else:
                self.nested = True
            self.depth += 1
        elif self.depth == 1 and tag in ("th", "td"):
            self.has_span |= any(name in _SPAN_ATTRIBUTES for name, _ in attrs)

    def handle_endtag(self, tag):
        if tag == "table" and self.depth:
            self.depth -= 1
            if self.depth == 0 and self.has_span and not self.nested:
                self.ranges.append((self.start, self.source.index(">", self._offset()) + 1))


def _header_paths(grid: list[list[Slot | None]], width: int) -> list[list[etree._Element]]:
    paths: list[list[etree._Element]] = [[] for _ in range(width)]
    seen: list[set[str | etree._Element]] = [set() for _ in range(width)]
    labels: dict[etree._Element, tuple[str, int]] = {}
    markup_size = 0
    for slots in grid:
        for column, slot in enumerate(slots):
            if slot is None:
                continue
            cell = slot.cell
            if cell not in labels:
                size = len(escape(cell.text or "")) + sum(
                    len(etree.tostring(child, encoding="unicode", method="html"))
                    for child in cell
                )
                labels[cell] = (" ".join("".join(cell.itertext()).split()), size)
            label, size = labels[cell]
            identity = label or cell
            if identity in seen[column] or (not label and cell.find(".//img") is None):
                continue
            seen[column].add(identity)
            paths[column].append(cell)
            markup_size += size
            if markup_size > _MAX_HEADER_MARKUP:
                raise TableGridError("header markup exceeds the size limit")
    return paths


def _flatten_header(row: etree._Element, paths: list[list[etree._Element]]) -> None:
    for cell in row.xpath(ROW_CELLS):
        row.remove(cell)
    for path in paths:
        header = etree.SubElement(row, "th")
        for index, cell in enumerate(path):
            text = (" " if index else "") + (cell.text or "")
            if len(header):
                header[-1].tail = (header[-1].tail or "") + text
            else:
                header.text = (header.text or "") + text
            header.extend(deepcopy(child) for child in cell)


def _normalize_table(source: str) -> str:
    table = etree.HTML(source).find(".//table")
    if table is None or table.get("role", "").lower() in {"presentation", "none"}:
        return source
    rows = table_rows(table)
    header_rows = table.xpath("./thead/tr")
    if not any(
        cell_span(cell, "colspan") > 1 or cell_span(cell, "rowspan") != 1
        for row in rows for cell in row.xpath(ROW_CELLS)
    ):
        return source

    if not header_rows and rows[0].getparent().tag != "tfoot":
        first_group = rows[0].getparent()

        def column_headings(row):
            if row.getparent() is not first_group:
                return False
            cells = row.xpath(ROW_CELLS)
            return bool(cells) and all(
                cell.tag == "th" and cell.get("scope", "").lower() not in {"row", "rowgroup"}
                for cell in cells
            )

        header_rows = list(takewhile(column_headings, rows))
    header_set = set(header_rows)
    try:
        grid, width = table_grid(rows)
        if header_rows:
            paths = _header_paths([slots for row, slots in zip(rows, grid) if row in header_set], width)
            _flatten_header(header_rows[0], paths)
            for row in header_rows[1:]:
                row.getparent().remove(row)
    except TableGridError as error:
        # Conflicting or oversized grids have no trustworthy Markdown columns.
        text = escape(" ".join(" ".join(table.itertext()).split()), quote=False)
        return f"<p>Table could not be aligned: {error}.</p><p>{text}</p>"

    for row, slots in zip(rows, grid):
        if row in header_set:
            continue
        for cell in row.xpath(ROW_CELLS):
            row.remove(cell)
        for column in range(width):
            slot = slots[column] if column < len(slots) else None
            if slot is not None and slot.origin:
                # Only an actual source cell supplies a value. A blank keeps
                # the column without turning a merged number into a second one.
                row.append(slot.cell)
            else:
                etree.SubElement(row, "td")
    if header_rows and header_rows[0].getparent().tag == "thead":
        first_section = table.xpath("./tr | ./thead | ./tbody")[0]
        header_section = header_rows[0].getparent()
        if header_section is not first_section:
            first_section.addprevious(header_section)
    for footer in table.xpath("./tfoot"):
        table.append(footer)
    return etree.tostring(table, encoding="unicode", method="html", with_tail=False)


def normalize_spanning_tables(source: str) -> str:
    spans = _SpanningTableRanges(source)
    spans.feed(source)
    spans.close()
    if not spans.ranges:
        return source
    parts = []
    previous = 0
    for start, stop in spans.ranges:
        parts.extend((source[previous:start], _normalize_table(source[start:stop])))
        previous = stop
    parts.append(source[previous:])
    return "".join(parts)
