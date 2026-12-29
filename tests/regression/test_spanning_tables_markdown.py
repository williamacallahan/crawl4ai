"""Assert what a GFM reader gets, including column ownership and table boundaries."""

import asyncio
import re

from lxml import html
from markdown_it import MarkdownIt
import pytest

from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig
from crawl4ai.content_filter_strategy import PruningContentFilter
from crawl4ai.html2text import HTML2Text
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator
from crawl4ai.table_extraction import DefaultTableExtraction


GFM = MarkdownIt("commonmark").enable("table")


def tables(markdown):
    document = html.fromstring("<main>" + GFM.render(markdown) + "</main>")
    return [
        [[c.text_content().strip() for c in row.xpath("./th|./td")] for row in table.xpath(".//tr")]
        for table in document.xpath(".//table")
    ]


@pytest.fixture
def crawl(tmp_path):
    def convert(fragment, **options):
        generator = DefaultMarkdownGenerator(content_filter=PruningContentFilter(), options=options)
        crawler = AsyncWebCrawler(config=BrowserConfig(verbose=False), base_directory=str(tmp_path))
        result = asyncio.run(crawler.aprocess_html(
            url="https://example.com/", html=f"<html><body>{fragment}</body></html>",
            extracted_content=None, config=CrawlerRunConfig(markdown_generator=generator),
            screenshot_data=None, pdf_data=None, verbose=False, include_schema_html=False,
        ))
        assert result.success
        return result.get_markdown_generation_result()

    return convert


def period(year, a, b):
    return (
        f'<table><thead><tr><th colspan="2">{year}</th></tr>'
        '<tr><th>Domestic</th><th>Export</th></tr></thead>'
        f'<tbody><tr><td>{a}</td><td>{b}</td></tr></tbody></table>'
    )


def test_adjacent_tables_and_following_prose_do_not_inherit_a_year(crawl):
    ordinary = '<table><tr><th>Assets</th><th>Debt</th></tr><tr><td>500</td><td>600</td></tr></table>'
    result = crawl(period(2024, 101, 202) + period(2025, 303, 404) + ordinary + '<p>Notes to financial statements</p>')
    for markdown in (result.raw_markdown, result.fit_markdown):
        assert tables(markdown) == [
            [['2024 Domestic', '2024 Export'], ['101', '202']],
            [['2025 Domestic', '2025 Export'], ['303', '404']],
            [['Assets', 'Debt'], ['500', '600']],
        ]
        assert markdown.strip().endswith('Notes to financial statements')


@pytest.mark.parametrize('markup,expected', [
    ('<tr><td colspan="2">2025</td></tr><tr><td>Domestic</td><td>Export</td></tr>'
     '<tr><td>101</td><td>202</td></tr>', [['2025', ''], ['Domestic', 'Export'], ['101', '202']]),
    ('<tr><th scope="rowgroup" colspan="2">East</th></tr><tr><td>101</td><td>202</td></tr>'
     '<tr><th scope="rowgroup" colspan="2">West</th></tr><tr><td>303</td><td>404</td></tr>',
     [['East', ''], ['101', '202'], ['West', ''], ['303', '404']]),
    ('<tr><th>Item</th><th>Q1</th><th>Q2</th></tr><tr><th colspan="2">East</th><td></td></tr>'
     '<tr><td>A</td><td>101</td><td>202</td></tr><tr><th colspan="2">West</th><td></td></tr>'
     '<tr><td>B</td><td>303</td><td>404</td></tr>',
     [['Item', 'Q1', 'Q2'], ['East', '', ''], ['A', '101', '202'], ['West', '', ''], ['B', '303', '404']]),
    ('<thead><tr><th colspan="2">Revenue</th></tr></thead><tbody><tr><td>11</td><td>22</td></tr></tbody>'
     '<tbody><tr><th scope="col">Balance</th><th scope="col">Rate</th></tr>'
     '<tr><td>900</td><td>4%</td></tr></tbody>', [['Revenue', ''], ['11', '22'], ['Balance', 'Rate'], ['900', '4%']]),
    ('<tbody><tr><td>101</td><td>202</td></tr></tbody><thead><tr><th colspan="2">Late</th></tr></thead>',
     [['101', '202'], ['Late', '']]),
    ('<thead><tr><th>2024</th><th>2025</th></tr></thead><tbody><tr><td>11</td><td>22</td></tr></tbody>'
     '<thead><tr><th>2026</th><th>2027</th></tr></thead><tbody><tr><td>33</td><td>44</td></tr>'
     '<tr><td colspan="2">Total</td></tr></tbody>',
     [['2024', '2025'], ['11', '22'], ['2026', '2027'], ['33', '44'], ['Total', '']]),
    ('<tr><td>&nbsp;</td><th colspan="2">2026</th></tr>'
     '<tr><th>Region</th><th>Q1</th><th>Q2</th></tr><tr><td>Europe</td><td>12</td><td>23</td></tr>',
     [['', '2026', ''], ['Region', 'Q1', 'Q2'], ['Europe', '12', '23']]),
    ('<thead><tr><th scope="row" colspan="2">East</th></tr></thead><tr><td>West</td><td>220</td></tr>',
     [['East', ''], ['West', '220']]),
    ('<tr><th>Region</th><th colspan="2">2024</th></tr><tr><td>Region</td><th colspan="2">2025</th></tr>'
     '<tr><td>West</td><td>30</td><td>40</td></tr>', [['Region', '2024', ''], ['Region', '2025', ''], ['West', '30', '40']]),
    ('<thead><tr><th colspan="2">2024</th></tr><tr><td>10</td><td>20</td></tr>'
     '<tr><th colspan="2">2025</th></tr></thead><tr><td>30</td><td>40</td></tr>',
     [['2024', ''], ['10', '20'], ['2025', ''], ['30', '40']]),
], ids=['td-only', 'rowgroup', 'mixed-group', 'replacement', 'late', 'second-thead', 'empty-stub',
        'row-in-head', 'filled-stub', 'separated-bands'])
def test_uncertain_headers_are_body_rows(crawl, markup, expected):
    source = f'<table>{markup}</table>'
    result = crawl(source)
    for markdown in (result.raw_markdown, result.fit_markdown):
        assert tables(markdown) == [[[''] * len(expected[0]), *expected]]
    structured = DefaultTableExtraction().extract_table_data(html.fromstring(source))
    assert not structured['metadata']['has_headers']
    assert structured['headers'] == [f'Column {i+1}' for i in range(len(expected[0]))]
    # Structured continuations repeat their owner; compare each original observation.
    assert len(structured['rows']) == len(expected)
    for row, actual in zip(expected, structured['rows']):
        for i, label in enumerate(row):
            if label:
                assert actual[i] == label


def test_explicit_td_headings_and_short_rowspan_continuations_survive_pruning(crawl):
    source = (
        '<table><thead><tr><td>Region</td><td>Revenue</td><td>Profit</td></tr></thead><tbody>'
        '<tr><td rowspan="2">Americas</td><td>500</td><td>80</td></tr>'
        '<tr><td>2</td><td>3</td></tr><tr><td>Europe</td><td>300</td><td>40</td></tr></tbody></table>'
    )
    result = crawl(source)
    for markdown in (result.raw_markdown, result.fit_markdown):
        assert tables(markdown) == [[['Region', 'Revenue', 'Profit'], ['Americas', '500', '80'],
                                     ['', '2', '3'], ['Europe', '300', '40']]]
    structured = DefaultTableExtraction().extract_table_data(html.fromstring(source))
    assert structured['headers'] == ['Region', 'Revenue', 'Profit']
    assert structured['rows'][1] == ['Americas', '2', '3']


def test_a_span_is_not_a_pruning_exemption():
    source = '<article>' + 'Financial statement disclosures. ' * 15 + period(2025, 101, 202) + '</article>'
    filtered = PruningContentFilter(min_word_threshold=10).filter_content(source)
    assert 'Financial statement' in ''.join(filtered)
    assert '2025' not in ''.join(filtered)


@pytest.mark.parametrize('role', ['none', 'presentation'])
def test_layout_table_does_not_protect_navigation(crawl, role):
    source = (f'<table role="{role}" class="nav"><tr><td colspan="2">Navigation</td></tr>'
              + '<tr><td><a href="/a">A</a></td><td><a href="/b">B</a></td></tr>' * 40 + '</table>')
    result = crawl(source + '<p>Notes to financial statements</p>')
    assert '/a' in result.raw_markdown and '/a' not in result.fit_markdown
    assert 'Notes to financial statements' in result.fit_markdown


def test_pruning_density_is_independent_of_semantic_attributes(crawl):
    source = ('<table role="table"><tr><th scope="col">Item</th><th>Price</th></tr>'
              '<tr><td role="cell" scope="row">xx</td><td>1</td></tr></table>')
    assert tables(crawl(source).fit_markdown) == [[['Item', 'Price'], ['xx', '1']]]


def test_sole_data_table_inside_layout_cell_keeps_both_figures(crawl):
    result = crawl('<table role="presentation"><tr><td>' + period(2025, 101, 202) + '</td></tr></table>')
    for markdown in (result.raw_markdown, result.fit_markdown):
        assert tables(markdown) == [[['2025 Domestic', '2025 Export'], ['101', '202']]]


@pytest.mark.parametrize('span', ['', ' colspan="2"'])
def test_gfm_reads_literal_pipes_backslashes_and_link_targets(crawl, span):
    heading = f'<th{span}>A | B</th>' + ('' if span else '<th>C</th>')
    source = (
        f'<table><thead><tr>{heading}</tr></thead><tbody>'
        r'<tr><td>1 &#124; 2</td><td>45</td></tr><tr><td>3 \&#124; 4</td><td>67</td></tr>'
        r'<tr><td><code>a\|b</code></td><td>20</td></tr><tr><td>path\</td><td>30</td></tr>'
        r'<tr><td><a href="/a|b">Financial statements</a></td><td>40</td></tr></tbody></table>'
    )
    result = crawl(source)
    for markdown in (result.raw_markdown, result.fit_markdown, result.markdown_with_citations):
        [rows] = tables(markdown)
        assert rows[0] == ['A | B', 'A | B' if span else 'C']
        assert rows[1:5] == [['1 | 2', '45'], [r'3 \| 4', '67'], [r'a\|b', '20'], ['path\\', '30']]
        assert rows[5][1] == '40'
    assert 'https://example.com/a|b' in result.references_markdown


@pytest.mark.parametrize('cause', ['overlap', 'slots', 'text'])
def test_plain_rows_keep_content_once_without_commentary(crawl, cause):
    if cause == 'overlap':
        first = '<tr><th>Left</th><th>Middle</th><th>Right</th></tr>'
    else:
        label = 'Periods' if cause == 'slots' else 'R' * 110
        first = f'<tr><th colspan="1000">{label}</th></tr>'
        if cause == 'slots':
            first += '<tr><td>49</td></tr>' * 49
    source = ('<table>' + first + '<tr><td><a href="/reports">Revenue</a></td><td rowspan="2">50</td><td>61</td></tr>'
              '<tr><td colspan="2"><img src="/symbol.png" alt="Estimate"> 73</td><td>82</td></tr></table>')
    if cause != 'overlap':
        source = source.replace(' rowspan="2"', '')
    result = crawl(source + '<p>After</p>')
    for markdown in (result.raw_markdown, result.fit_markdown):
        assert not tables(markdown) and 'could not be aligned' not in markdown
        assert '/reports' in markdown and 'Estimate' in markdown
        assert len(markdown) < 2000
        assert sum('50' in line and '61' in line for line in markdown.splitlines()) == 1
        assert sum('73' in line and '82' in line for line in markdown.splitlines()) == 1
        assert not any('50' in line and '73' in line for line in markdown.splitlines())


def test_grouped_headings_keep_links_and_do_not_repeat_a_carried_label():
    source = (
        '<table><caption>Results</caption><thead>'
        '<tr><th rowspan="3">Region</th><th colspan="2"><strong>2026</strong></th></tr>'
        '<tr><th>2026</th><th><a href="/reports">Forecast</a></th></tr>'
        '<tr><th>Actual</th><th>Estimate</th></tr></thead>'
        '<tr><th scope="row">North</th><td>10</td><td>20</td></tr></table>'
    )
    markdown = HTML2Text(baseurl='https://example.com', bodywidth=0).handle(source)
    assert markdown.startswith('Results')
    assert '**2026**' in markdown and '[Forecast](https://example.com/reports)' in markdown
    assert tables(markdown) == [[['Region', '2026 Actual', '2026 Forecast Estimate'], ['North', '10', '20']]]


@pytest.mark.parametrize('rowspan', ['2', '0', '9' * 5000], ids=['two', 'to-end', 'huge'])
def test_implicit_th_band_and_body_spans_stop_at_group_boundary(rowspan):
    source = (
        '<table><tr><th rowspan="2">Item</th><th colspan="2">Sales</th></tr>'
        '<tr><th>2024</th><th>2025</th></tr>'
        f'<tbody><tr><th scope="row">A</th><td rowspan="{rowspan}">60</td><td>20</td></tr>'
        '<tr><th scope="row">B</th><td>40</td></tr></tbody>'
        '<tbody><tr><th scope="row">C</th><td colspan="bad">65</td><td>50</td></tr>'
        '<tr><th scope="row">Total</th><td colspan="2">100</td></tr></tbody></table>'
    )
    assert tables(HTML2Text(bodywidth=0).handle(source)) == [[
        ['Item', 'Sales 2024', 'Sales 2025'], ['A', '60', '20'], ['B', '', '40'],
        ['C', '65', '50'], ['Total', '100', ''],
    ]]


def test_quoted_angle_bracket_does_not_hide_a_large_span():
    span = '9' * 5000
    source = f'<table><tr><TH title="A > B" CoLsPaN="{span}">Period</TH><th>Note</th></tr><tr><td>1</td></tr></table>'
    assert tables(HTML2Text(bodywidth=0).handle(source))[0][0] == ['Period'] * 1000 + ['Note']


def test_document_budget_limits_repeated_headers_without_losing_following_text():
    label = 'R' * 80
    source = f'<table><tr><th colspan="1000">{label}</th></tr><tr><td>1</td></tr></table>'
    rendered = HTML2Text(bodywidth=0).handle(source * 16 + '<p>After</p>')
    assert 1000 < rendered.count(label) < 16000
    assert len(rendered) < 1_010_000 and rendered.strip().endswith('After')


@pytest.mark.parametrize('preserved', ['table', 'section'])
def test_preserved_tables_and_ancestors_are_not_normalized(crawl, preserved):
    result = crawl('<section>' + period(2026, 50, 61) + '</section>', preserve_tags=[preserved])
    for markdown in (result.raw_markdown, result.fit_markdown):
        assert '<th colspan="2">2026</th>' in markdown
        assert re.search(r'<td>50</td>\s*<td>61</td>', markdown)


def test_block_content_does_not_detach_later_figures(crawl):
    result = crawl(
        '<table><thead><tr><th colspan="2">Revenue</th></tr><tr><th>Region</th><th>Value</th></tr></thead>'
        '<tr><td><ul><li><a href="/north">North</a></li><li>South</li></ul></td><td>45</td></tr></table>'
    )
    for markdown in (result.raw_markdown, result.fit_markdown):
        [[head, (label, amount)]] = tables(markdown)
        assert head == ['Revenue Region', 'Revenue Value']
        assert 'North' in label and 'South' in label and amount == '45'
        assert 'https://example.com/north' in markdown


def test_implicit_leaf_does_not_consume_an_all_th_total(crawl):
    source = ('<table><caption>Sales</caption><tr><th>Region</th><th>Sales</th></tr>'
              '<tr><th colspan="2">Total 120</th></tr></table>')
    result = crawl(source)
    for markdown in (result.raw_markdown, result.fit_markdown):
        assert tables(markdown) == [[['Region', 'Sales'], ['Total 120', '']]]
    structured = DefaultTableExtraction().extract_table_data(html.fromstring(source))
    assert structured['headers'] == ['Region', 'Sales']
    assert structured['rows'] == [['Total 120', 'Total 120']]


def test_quoted_table_end_in_cell_attribute_is_not_a_boundary():
    source = '<table><tr><th colspan="2">X</th></tr><tr><td title="</table>">120</td></tr></table>'
    assert tables(HTML2Text(bodywidth=0).handle(source)) == [[['X', 'X'], ['120', '']]]


def test_depth_limit_does_not_replace_source_with_truncated_fragment():
    contents = '<span>' * 260 + '120' + '</span>' * 260
    source = f'<table><tr><th>A</th><th>B</th></tr><tr><td colspan="2">{contents}</td></tr></table>'
    assert tables(HTML2Text(bodywidth=0).handle(source)) == [[['A', 'B'], ['120', '']]]


def test_intercell_text_is_not_part_of_either_figure(crawl):
    source = '<table><tr><th>Sales</th><th>Cost</th></tr><tr><td>12</td>34<td>56</td></tr></table>'
    result = crawl(source)
    for markdown in (result.raw_markdown, result.fit_markdown):
        assert not tables(markdown) and '12 34 56' in ' '.join(markdown.split())
    assert DefaultTableExtraction().extract_table_data(html.fromstring(source))['rows'] == [['12', '56']]


def test_spanned_link_navigation_is_still_pruned(crawl):
    source = '<table class="nav">' + '<tr><td colspan="2"><a href="/a">A</a></td></tr>' * 40 + '</table>'
    result = crawl(source)
    assert '/a' in result.raw_markdown and not result.fit_markdown.strip()


def test_a_long_label_does_not_exempt_short_menu_links(crawl):
    result = crawl('<table><tr><td colspan="2">Navigation</td></tr>'
                   '<tr><td><a href="/a">A</a></td><td><a href="/b">B</a></td></tr></table>')
    assert 'Navigation' in result.fit_markdown and 'https://' not in result.fit_markdown


def test_pruning_link_heavy_rows_does_not_shift_the_next_figure(crawl):
    source = ('<table><tr><th>Year</th><th>Sales</th></tr>'
              '<tr><td rowspan="2"><a href="/report">Annual report</a></td><td><a href="/a">A</a></td></tr>'
              '<tr><td>120</td></tr></table>')
    result = crawl(source)
    assert tables(result.fit_markdown)[0][-1] == ['', '120']


def test_table_inside_list_does_not_end_the_list(crawl):
    source = ('<ol><li>Sales<table><tr><th>2025</th></tr><tr><td>120</td></tr></table>USD</li>'
              '<li>Debt</li></ol>')
    result = crawl(source)
    for markdown in (result.raw_markdown, result.fit_markdown):
        items = html.fromstring(GFM.render(markdown)).xpath('//ol/li')
        assert len(items) == 2 and 'USD' in items[0].text_content() and 'Debt' in items[1].text_content()


def test_carried_implicit_heading_is_not_a_json_observation():
    source = '<table><tr><th rowspan="2">Region</th><th>Sales</th></tr><tr><td>120</td></tr></table>'
    result = DefaultTableExtraction().extract_table_data(html.fromstring(source))
    assert result['headers'] == ['Region', 'Sales'] and result['rows'] == [['', '120']]
