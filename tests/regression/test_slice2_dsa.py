"""Regression tests for Slice 2 DOM pruning, table extraction, /md, and PDF reader reuse."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from lxml import html as lhtml

from crawl4ai.content_scraping_strategy import LXMLWebScrapingStrategy
from crawl4ai.models import AsyncCrawlResponse
from crawl4ai.processors.pdf import PDFContentScrapingStrategy
from crawl4ai.processors.pdf.processor import NaivePDFProcessorStrategy
from crawl4ai.table_extraction import DefaultTableExtraction, NoTableExtraction


def test_remove_empty_elements_preserves_code_whitespace_and_cascades():
    strategy = LXMLWebScrapingStrategy()
    doc = (
        "<div>"
        "<pre><code><span class='w'> </span><span class='k'>x</span></code></pre>"
        "<pre></pre>"
        "<div><span></span></div>"
        "<p>Before<span> </span>after</p>"
        "<p><span> </span>edge</p>"
        "<p>keep</p>"
        "</div>"
    )
    root = lhtml.fromstring(doc)
    strategy.remove_empty_elements_fast(root, word_count_threshold=1)

    out = lhtml.tostring(root, encoding="unicode")
    assert '<span class="w"> </span>' in out
    assert "<pre></pre>" not in out
    assert "<span></span>" not in out
    assert "Before after" in out
    assert "edge" in out
    assert "keep" in out


def test_remove_empty_elements_root_inside_code_is_untouched():
    strategy = LXMLWebScrapingStrategy()
    doc = "<pre><code><div><span></span><span class='w'> </span></div></code></pre>"
    root = lhtml.fromstring(doc).xpath(".//div")[0]
    strategy.remove_empty_elements_fast(root, word_count_threshold=5)

    out = lhtml.tostring(root, encoding="unicode")
    assert "<span></span>" in out
    assert '<span class="w"> </span>' in out


def test_find_closest_parent_with_useful_text_single_call_per_node(monkeypatch):
    strategy = LXMLWebScrapingStrategy()
    doc = lhtml.fromstring("<div><p>One two three four five six</p></div>")
    para = doc.xpath(".//p")[0]
    calls = 0
    original = lhtml.HtmlElement.text_content

    def counting_text_content(self):
        nonlocal calls
        calls += 1
        return original(self)

    monkeypatch.setattr(lhtml.HtmlElement, "text_content", counting_text_content)
    text = strategy.find_closest_parent_with_useful_text(
        para, image_description_min_word_threshold=3
    )
    assert text == "One two three four five six"
    assert calls == 1


def test_image_variants_keep_short_context_and_use_complete_words_from_a_long_block():
    prefix = "A complete caption. " * 25
    long_block = prefix + "oversizedcaptionword " + "More article text. " * 30
    short_caption = "Résumé  of the second photo."
    result = LXMLWebScrapingStrategy().scrap(
        "https://example.com/",
        f"""<html><body><article>{long_block}
          <picture>
            <source srcset="/wide.jpg 1600w">
            <img src="/base.jpg" srcset="/small.jpg 480w, /medium.jpg 960w" alt="Figure">
          </picture>
          <p>{short_caption}<img src="/second.jpg" alt="Second figure" width="800" height="600"></p>
        </article></body></html>""",
    )
    excerpt = prefix.rstrip() + "…"
    assert {image.src: image.desc for image in result.media.images} == {
        "/base.jpg": excerpt,
        "/small.jpg": excerpt,
        "/medium.jpg": excerpt,
        "/wide.jpg": excerpt,
        "/second.jpg": short_caption,
    }
    assert "oversizedcaptionword" in result.cleaned_html


def test_table_extraction_caches_cell_text_and_handles_rowspan_zero(monkeypatch):
    doc = lhtml.fromstring(
        "<html><body><table>"
        "<caption>Quarterly</caption>"
        "<thead><tr><th rowspan='0'>Dept</th><th colspan='2'>2024</th></tr>"
        "<tr><th>Q1</th><th>Q2</th></tr></thead>"
        "<tbody>"
        "<tr><td rowspan='0'>Sales</td><td>100</td><td>200</td></tr>"
        "<tr><td>300</td><td>400</td></tr>"
        "</tbody>"
        "<tbody><tr><td>Eng</td><td>500</td><td>600</td></tr></tbody>"
        "</table></body></html>"
    )
    strategy = DefaultTableExtraction()
    calls = 0
    original = DefaultTableExtraction._cell_text

    def counting_cell_text(cell, table_depth):
        nonlocal calls
        calls += 1
        return original(cell, table_depth)

    monkeypatch.setattr(DefaultTableExtraction, "_cell_text", staticmethod(counting_cell_text))
    tables = strategy.extract_tables(doc)

    assert len(tables) == 1
    assert tables[0]["headers"] == ["Dept", "Q1", "Q2"]
    assert tables[0]["rows"] == [
        ["Sales", "100", "200"],
        ["Sales", "300", "400"],
        ["Eng", "500", "600"],
    ]
    # 4 th + 8 td = 12 unique cells; each scored and extracted once total.
    assert calls == 12


def test_pdf_strategy_uses_single_reader_and_batch_bounds_readers(monkeypatch, tmp_path):
    pypdf = pytest.importorskip("pypdf")
    pdf_path = tmp_path / "twenty.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 dummy")
    opened = 0

    class _Page:
        def __init__(self, idx):
            self.idx = idx

        def extract_text(self, visitor_text=None):
            visitor_text(f"page {self.idx}", None, (0, 0, 0, 0, 0, 0), None, None)

        def __contains__(self, key):
            return False

        def get(self, key, default=None):
            return default

    class _CountingReader:
        def __init__(self, *args, **kwargs):
            nonlocal opened
            opened += 1
            self.metadata = {}
            self.is_encrypted = False
            self.pages = [_Page(i + 1) for i in range(20)]

    monkeypatch.setattr(pypdf, "PdfReader", _CountingReader)

    scraping = PDFContentScrapingStrategy(extract_images=False, batch_size=4)
    res = scraping.scrap(str(pdf_path), "")
    assert res.success is True
    assert opened == 1

    opened = 0
    processor = NaivePDFProcessorStrategy(extract_images=False, batch_size=4)
    batch_res = processor.process_batch(pdf_path)
    assert len(batch_res.pages) == 20
    assert opened <= 5  # 1 metadata + at most 4 worker readers

    opened = 0
    seq_processor = NaivePDFProcessorStrategy(extract_images=False, batch_size=1)
    seq_res = seq_processor.process_batch(pdf_path)
    assert len(seq_res.pages) == 20
    assert opened == 1


@pytest.mark.asyncio
async def test_md_request_uses_no_table_extraction(monkeypatch, tmp_path):
    import sys

    docker_dir = str(Path(__file__).resolve().parents[2] / "deploy" / "docker")
    if docker_dir not in sys.path:
        sys.path.insert(0, docker_dir)
    import api
    from crawl4ai import AsyncWebCrawler

    captured = {}
    crawler = AsyncWebCrawler(base_directory=str(tmp_path))
    crawler.ready = True
    monkeypatch.setattr(
        crawler.crawler_strategy,
        "crawl",
        AsyncMock(
            return_value=AsyncCrawlResponse(
                html=(
                    "<html><body><h1>Report</h1><p>"
                    + "Quarterly revenue summary text. " * 20
                    + "</p><table><caption>Metrics</caption><thead><tr><th>ColA</th><th>ColB</th></tr></thead>"
                    "<tbody><tr><td>Value1</td><td>Value2</td></tr></tbody></table></body></html>"
                ),
                status_code=200,
                response_headers={},
            )
        ),
    )
    original_arun = api._crawler_arun

    async def spy_arun(c, *args, **kwargs):
        captured["config"] = kwargs.get("config")
        return await original_arun(c, *args, **kwargs)

    monkeypatch.setattr(api, "validate_url_destination", lambda _: None)
    monkeypatch.setattr(api, "acquire_crawler", AsyncMock(return_value=crawler))
    monkeypatch.setattr(api, "_dispose_crawler", AsyncMock())
    monkeypatch.setattr(api, "_crawler_arun", spy_arun)

    md, result = await api.handle_markdown_request(
        None,
        "https://example.test/",
        api.FilterType.RAW,
        cache="0",
        config={"crawler": {"browser": {"kwargs": {}}, "base_config": {}}, "limits": {"wall_clock_s": 30}},
    )
    assert isinstance(captured["config"].table_extraction, NoTableExtraction)
    assert result.tables == []
    assert "A" in md
