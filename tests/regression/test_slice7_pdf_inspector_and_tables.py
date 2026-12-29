"""Regression tests for Slice 7: pdf-inspector fast-path and hierarchical tables."""

import base64
import importlib
import io
import sys
from pathlib import Path
from unittest.mock import AsyncMock

from aiohttp import web
import pytest
from lxml import html as lhtml
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import crawl4ai.processors.pdf as pdf_pkg
from crawl4ai.processors.pdf import PDFContentScrapingStrategy
from crawl4ai.processors.pdf import processor as pdf_processor
from crawl4ai.table_extraction import DefaultTableExtraction
from fastapi import HTTPException

DOCKER_DIR = str(Path(__file__).resolve().parents[2] / "deploy" / "docker")


def _build_pdf_bytes(*, text_pages: int = 1, blank_pages: int = 0) -> bytes:
    """Create a real in-memory PDF with Helvetica text pages and optional blank pages."""
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)
    for i in range(text_pages):
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        stream = DecodedStreamObject()
        stream.set_data(
            f"BT /F1 12 Tf 72 720 Td (Quarterly report page {i + 1} revenue summary.) Tj ET".encode()
        )
        page[NameObject("/Contents")] = writer._add_object(stream)
    for _ in range(blank_pages):
        writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _write_pdf(tmp_path: Path, name: str = "sample.pdf", *, text_pages: int = 2, blank_pages: int = 0) -> Path:
    path = tmp_path / name
    path.write_bytes(_build_pdf_bytes(text_pages=text_pages, blank_pages=blank_pages))
    return path


def _api():
    if DOCKER_DIR not in sys.path:
        sys.path.insert(0, DOCKER_DIR)
    return importlib.import_module("api")


def test_inspector_extracts_metadata_and_skips_ocr_and_gil_bindings():
    data = _build_pdf_bytes(text_pages=2)
    out = pdf_processor.extract_pdf_bytes_with_inspector(data)
    meta = out["metadata"]
    assert meta["pdf_type"] == "text_based"
    assert meta["page_count"] == 2
    assert meta["pages_needing_ocr"] == []
    assert meta["ocr_reasons_by_page"] == {}
    assert meta["cmap_gaps"] is None
    assert "Quarterly report page 1" in out["markdown"]
    assert "Quarterly report page 2" in out["markdown"]


def test_inspector_enforces_max_pdf_bytes_and_pages_before_rust(monkeypatch):
    import pdf_inspector

    called = {}

    def spy_ocr(data, **kwargs):
        called["kwargs"] = kwargs
        raise RuntimeError("sentinel")

    monkeypatch.setattr(pdf_inspector, "process_pdf_with_ocr_bytes", spy_ocr)

    with pytest.raises(ValueError, match="max_pdf_bytes"):
        pdf_processor.extract_pdf_bytes_with_inspector(b"%PDF-1.4 " + b"x" * 100, max_pdf_bytes=50)
    assert "kwargs" not in called

    data = _build_pdf_bytes(text_pages=4)
    with pytest.raises(RuntimeError, match="sentinel"):
        pdf_processor.extract_pdf_bytes_with_inspector(
            data, max_pdf_pages=2, page_numbers=[1, 2, 3, 4]
        )
    assert called["kwargs"]["mode"] == "off"
    assert called["kwargs"]["offline"] is True
    assert called["kwargs"]["page_numbers"] == [1, 2]


def test_pdf_strategy_uses_inspector_when_installed_and_escapes_html(tmp_path):
    pdf_path = _write_pdf(tmp_path, text_pages=2)
    strategy = PDFContentScrapingStrategy(extract_images=False)
    result = strategy.scrap(str(pdf_path), "")
    assert result.success is True
    assert result.metadata["page_count"] == 2
    assert result.metadata["pdf_type"] == "text_based"
    assert "cmap_gaps" in result.metadata
    assert '<div class="pdf-page" data-page="1">' in result.cleaned_html
    assert "Quarterly report page 1" in result.cleaned_html


def test_pdf_strategy_falls_back_to_pypdf_when_inspector_absent(monkeypatch, tmp_path):
    pdf_path = _write_pdf(tmp_path, text_pages=2)
    monkeypatch.setattr(pdf_pkg, "has_pdf_inspector", lambda: False)
    strategy = PDFContentScrapingStrategy(extract_images=False)
    result = strategy.scrap(str(pdf_path), "")
    assert result.success is True
    assert result.metadata["pages"] == 2
    assert "pdf_type" not in result.metadata


def test_hierarchical_table_header_paths_row_headers_and_no_truncation():
    html_doc = (
        "<table><thead>"
        "<tr><th rowspan='3'>Dept</th><th colspan='2'>2024</th><th colspan='2'>2025</th></tr>"
        "<tr><th colspan='2'>H1</th><th colspan='2'>H2</th></tr>"
        "<tr><th>Q1</th><th>Q2</th><th>Q3</th><th>Q4</th></tr>"
        "</thead><tbody>"
        "<tr><td>Sales</td><td>10</td><td>20</td><td>30</td><td>40</td><td>EXTRA</td></tr>"
        "</tbody></table>"
        "<table><caption>c</caption><tbody>"
        "<tr><th>Region</th><td>North</td><td>South</td></tr>"
        "<tr><th>Sales</th><td>100</td><td>50</td></tr>"
        "</tbody></table>"
    )
    root = lhtml.fromstring("<html><body>" + html_doc + "</body></html>")
    tables = DefaultTableExtraction(table_score_threshold=0).extract_tables(root)
    assert len(tables) == 2

    multi = tables[0]
    assert multi["headers"] == ["Dept", "Q1", "Q2", "Q3", "Q4", ""]
    assert multi["header_paths"] == [
        "Dept",
        "2024 > H1 > Q1",
        "2024 > H1 > Q2",
        "2025 > H2 > Q3",
        "2025 > H2 > Q4",
        "",
    ]
    assert multi["rows"] == [["Sales", "10", "20", "30", "40", "EXTRA"]]
    assert multi["metadata"]["header_row_count"] == 3
    assert multi["metadata"]["column_count"] == 6

    row_hdr = tables[1]
    assert row_hdr["rows"] == [["North", "South"], ["100", "50"]]
    assert row_hdr["row_headers"] == ["Region", "Sales"]
    assert row_hdr["metadata"]["has_row_headers"] is True


@pytest.mark.asyncio
async def test_md_and_crawl_pdf_fast_path_skips_browser_and_enforces_ssrf_and_caps(monkeypatch):
    api = _api()
    crawler_pool = importlib.import_module("crawler_pool")
    egress_broker = importlib.import_module("egress_broker")
    pdf_bytes = _build_pdf_bytes(text_pages=2)

    async def serve_pdf(_request):
        return web.Response(body=pdf_bytes, content_type="application/pdf")

    async def serve_redirect(_request):
        raise web.HTTPFound(location="http://169.254.169.254/latest/meta-data/")

    app = web.Application()
    app.router.add_get("/doc.pdf", serve_pdf)
    app.router.add_get("/evil.pdf", serve_redirect)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"

    acquire_spy = AsyncMock(side_effect=AssertionError("browser pool must not be acquired for PDF"))
    get_crawler_spy = AsyncMock(side_effect=AssertionError("get_crawler must not be called for PDF"))

    def validate_block_metadata(url):
        if "169.254.169.254" in url:
            raise HTTPException(status_code=400, detail="URL blocked (SSRF protection): URL blocked")

    async def pin_loopback(url):
        return egress_broker.PinnedTarget(scheme="http", host="127.0.0.1", port=port, ip="127.0.0.1")

    monkeypatch.setattr(api, "acquire_crawler", acquire_spy)
    monkeypatch.setattr(crawler_pool, "get_crawler", get_crawler_spy)
    monkeypatch.setattr(api, "validate_url_destination", validate_block_metadata)
    monkeypatch.setattr(api, "resolve_and_pin_async", pin_loopback)
    monkeypatch.setattr(api, "get_egress_proxy", lambda: None)

    cfg = {
        "crawler": {"browser": {"kwargs": {}}, "base_config": {"max_pdf_pages": 50}},
        "limits": {"wall_clock_s": 30, "max_body_bytes": 10 * 1024 * 1024},
    }
    try:
        # /md fast-path skips browser and attaches inspector metadata.
        md, result = await api.handle_markdown_request(
            None, f"{base_url}/doc.pdf", api.FilterType.FIT, cache="0", config=cfg
        )
        assert len(md) > 20
        assert result.metadata["pdf_type"] == "text_based"
        assert result.metadata["page_count"] == 2
        assert result.metadata["pages_needing_ocr"] == []
        assert result.metadata["cmap_gaps"] is None
        acquire_spy.assert_not_awaited()

        # /crawl fast-path skips browser entirely for PDF URLs.
        crawl_resp = await api.handle_crawl_request(
            urls=[f"{base_url}/doc.pdf"],
            browser_config={},
            crawler_config={"type": "CrawlerRunConfig", "params": {"cache_mode": "bypass"}},
            config=cfg,
        )
        assert crawl_resp["success"] is True
        assert crawl_resp["results"][0]["metadata"]["page_count"] == 2
        get_crawler_spy.assert_not_awaited()

        # Redirect to metadata IP fails closed before dialing.
        with pytest.raises(HTTPException) as blocked:
            await api.handle_markdown_request(
                None, f"{base_url}/evil.pdf", api.FilterType.RAW, cache="0", config=cfg
            )
        assert blocked.value.status_code == 400

        # Oversized PDF returns 413 without falling through to Chromium.
        small_cfg = {
            **cfg,
            "limits": {"wall_clock_s": 30, "max_body_bytes": 128},
        }
        with pytest.raises(HTTPException) as too_large:
            await api.handle_markdown_request(
                None, f"{base_url}/doc.pdf", api.FilterType.RAW, cache="0", config=small_cfg
            )
        assert too_large.value.status_code == 413
        acquire_spy.assert_not_awaited()
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_archive_pdf_url_uses_archive_budget(monkeypatch):
    api = _api()
    pdf_bytes = _build_pdf_bytes(text_pages=2)
    archive_spy = AsyncMock(
        return_value={
            "url": "https://web.archive.org/web/2024/https://example.com/doc.pdf",
            "status": 200,
            "initialStatus": 200,
            "contentType": "application/pdf",
            "responseHeaders": {"Content-Type": "application/pdf"},
            "bodyBase64": base64.b64encode(pdf_bytes).decode("ascii"),
        }
    )
    acquire_spy = AsyncMock(side_effect=AssertionError("browser pool must not be acquired"))
    monkeypatch.setattr(api, "archive_fetch", archive_spy)
    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(api, "acquire_crawler", acquire_spy)

    cfg = {
        "crawler": {"browser": {"kwargs": {}}, "base_config": {}},
        "limits": {"wall_clock_s": 30, "max_body_bytes": 10 * 1024 * 1024},
    }
    md, result = await api.handle_markdown_request(
        object(),
        "https://web.archive.org/web/2024/https://example.com/doc.pdf",
        api.FilterType.FIT,
        cache="0",
        config=cfg,
    )
    assert len(md) > 20
    assert result.metadata["page_count"] == 2
    archive_spy.assert_awaited_once()
    assert archive_spy.await_args.kwargs["binary"] is True
    assert archive_spy.await_args.kwargs["enforce_egress"] is True
    assert archive_spy.await_args.kwargs["overflow_status_code"] == 413
    acquire_spy.assert_not_awaited()
