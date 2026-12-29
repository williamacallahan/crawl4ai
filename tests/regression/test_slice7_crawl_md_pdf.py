"""Regression tests for Slice 7 /crawl, /md, worker-pool, and table guards."""

import importlib
import io
import sys
from pathlib import Path
from unittest.mock import AsyncMock

from aiohttp import web
from fastapi import HTTPException
from lxml import html as lhtml
import pytest

from crawl4ai.processors.pdf import PDFContentScrapingStrategy
from crawl4ai.processors.pdf import processor as pdf_processor
from crawl4ai.table_extraction import DefaultTableExtraction

from tests.regression.test_slice7_pdf_inspector_and_tables import (
    _api,
    _build_pdf_bytes,
    _write_pdf,
)


@pytest.mark.asyncio
async def test_crawl_preserves_matcher_configs_after_pdf_split(monkeypatch):
    api = _api()
    crawler_pool = importlib.import_module("crawler_pool")
    egress_broker = importlib.import_module("egress_broker")
    pdf_bytes = _build_pdf_bytes(text_pages=1)

    async def serve_pdf(_req):
        return web.Response(body=pdf_bytes, content_type="application/pdf")

    app = web.Application()
    app.router.add_get("/a.pdf", serve_pdf)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    called = {}

    class _MatcherCrawler:
        _docker_admission_released = False
        _docker_request_owned = False
        active_requests = 1

        async def arun(self, *args, **kwargs):
            raise AssertionError("arun must not be called for a matcher config list")

        async def arun_many(self, urls, config=None, dispatcher=None):
            called["urls"] = list(urls)
            called["config"] = config
            return [{"url": u, "success": True} for u in urls]

    monkeypatch.setattr(crawler_pool, "get_crawler", AsyncMock(return_value=_MatcherCrawler()))
    monkeypatch.setattr(crawler_pool, "release_crawler", AsyncMock())
    monkeypatch.setattr(api, "_normalize_and_validate_seeds", AsyncMock(side_effect=lambda u: u))
    monkeypatch.setattr(api, "validate_url_destination", lambda _u: None)
    monkeypatch.setattr(
        api,
        "resolve_and_pin_async",
        lambda _u: __import__("asyncio").sleep(
            0, result=egress_broker.PinnedTarget("http", "127.0.0.1", port, "127.0.0.1")
        ),
    )
    monkeypatch.setattr(api, "get_egress_proxy", lambda: None)

    cfg = importlib.import_module("utils").load_config()
    pdf_matcher = {"type": "CrawlerRunConfig", "params": {"url_matcher": "*.pdf*"}}
    html_matcher = {"type": "CrawlerRunConfig", "params": {"url_matcher": "*example.com*"}}
    try:
        resp = await api.handle_crawl_request(
            urls=[f"http://127.0.0.1:{port}/a.pdf", "https://example.com/one", "https://example.com/two"],
            browser_config={},
            crawler_config={"type": "CrawlerRunConfig", "params": {"cache_mode": "bypass"}},
            crawler_configs=[pdf_matcher, html_matcher],
            config=cfg,
        )
        assert resp["success"] is True
        assert len(resp["results"]) == 3
        assert called["urls"] == ["https://example.com/one", "https://example.com/two"]
        assert isinstance(called["config"], list) and len(called["config"]) == 2

        # Also when only 1 HTML URL remains, arun_many must be called for list config.
        called.clear()
        resp2 = await api.handle_crawl_request(
            urls=[f"http://127.0.0.1:{port}/a.pdf", "https://example.com/only"],
            browser_config={},
            crawler_config={"type": "CrawlerRunConfig", "params": {"cache_mode": "bypass"}},
            crawler_configs=[pdf_matcher, html_matcher],
            config=cfg,
        )
        assert resp2["success"] is True
        assert called["urls"] == ["https://example.com/only"]
        assert isinstance(called["config"], list) and len(called["config"]) == 2
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_pdf_deadline_stops_work_and_bounds_admission(monkeypatch):
    import asyncio
    import os
    import time

    # Spawned worker executes extract_pdf_bytes_with_inspector; verify real kill on timeout
    # and clean respawn for subsequent requests, plus semaphore bounding.
    pool = pdf_processor._PdfInspectorWorkerPool(max_workers=2)
    orig_request = pdf_processor._PdfInspectorWorker.request_sync
    active = 0
    peak = 0
    pids = []

    def slow_then_fast(self, payload):
        nonlocal active, peak
        pids.append(self.pid)
        data = payload[0]
        if data == b"SLOW":
            time.sleep(0.4)
        active += 1
        peak = max(peak, active)
        try:
            time.sleep(0.05)
            return orig_request(self, payload)
        finally:
            active -= 1

    monkeypatch.setattr(pdf_processor._PdfInspectorWorker, "request_sync", slow_then_fast)
    pdf_bytes = _build_pdf_bytes(text_pages=1)
    try:
        with pytest.raises(asyncio.TimeoutError):
            await pool.run(
                b"SLOW",
                max_pdf_bytes=1024 * 1024,
                max_pdf_pages=10,
                page_numbers=None,
                include_html=False,
                timeout_s=0.15,
            )
        # Timed-out worker PID must be dead (reaped).
        killed_pid = pids[0]
        with pytest.raises(ProcessLookupError):
            os.kill(killed_pid, 0)

        # Admission stays bounded to max_workers=2 under a 6-request burst.
        active = 0
        peak = 0
        outs = await asyncio.gather(*[
            pool.run(
                pdf_bytes,
                max_pdf_bytes=1024 * 1024,
                max_pdf_pages=10,
                page_numbers=None,
                include_html=False,
                timeout_s=10.0,
            )
            for _ in range(6)
        ])
        assert all(o["metadata"]["page_count"] == 1 for o in outs)
        assert peak <= 2
    finally:
        pool.close()


@pytest.mark.asyncio
async def test_crawl_pdf_respects_requested_capture_extraction_and_hooks(monkeypatch):
    api = _api()
    crawler_pool = importlib.import_module("crawler_pool")
    fetch_spy = AsyncMock(side_effect=AssertionError("fast-path must be skipped"))
    monkeypatch.setattr(api, "_try_fetch_pdf_result", fetch_spy)
    monkeypatch.setattr(api, "_normalize_and_validate_seeds", AsyncMock(side_effect=lambda u: u))
    monkeypatch.setattr(api, "validate_url_destination", lambda _u: None)

    class _HookStrategy:
        def set_hook(self, _name, _fn):
            return None

    class _BrowserCrawler:
        _docker_admission_released = False
        _docker_request_owned = False
        active_requests = 1
        crawler_strategy = _HookStrategy()

        async def arun(self, url, **kwargs):
            return {"url": url, "success": True, "screenshot": "abc"}

    get_spy = AsyncMock(return_value=_BrowserCrawler())
    monkeypatch.setattr(crawler_pool, "get_crawler", get_spy)
    monkeypatch.setattr(crawler_pool, "release_crawler", AsyncMock())
    monkeypatch.setattr(api, "_new_hook_crawler", get_spy)
    monkeypatch.setattr(api, "_dispose_crawler", AsyncMock())

    cfg = importlib.import_module("utils").load_config()
    for crawler_cfg, hooks_cfg in [
        ({"type": "CrawlerRunConfig", "params": {"screenshot": True}}, None),
        ({"type": "CrawlerRunConfig", "params": {"pdf": True}}, None),
        ({"type": "CrawlerRunConfig", "params": {"css_selector": "#main"}}, None),
        ({"type": "CrawlerRunConfig", "params": {"wait_for": ".ready"}}, None),
        ({"type": "CrawlerRunConfig", "params": {"cache_mode": "bypass"}}, {"hooks": [{"action": "block_resources", "params": {"resource_types": ["image"]}}]}),
    ]:
        resp = await api.handle_crawl_request(
            urls=["https://example.com/report.pdf"],
            browser_config={},
            crawler_config=crawler_cfg,
            hooks_config=hooks_cfg,
            config=cfg,
        )
        assert resp["success"] is True
    fetch_spy.assert_not_awaited()
    assert get_spy.await_count == 5


@pytest.mark.asyncio
async def test_md_pdf_honors_bm25_query_and_page_timeout(monkeypatch):
    import asyncio
    api = _api()
    egress_broker = importlib.import_module("egress_broker")
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    # Build a multi-paragraph PDF so BM25 IDF cleanly selects only matching text.
    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    font_ref = writer._add_object(font)
    paragraphs = [
        "Orchard apples and ripe oranges grow across sunny northern valleys every autumn season.",
        "Ocean tides follow lunar gravitation patterns measured by coastal buoys throughout winter.",
        "Mountain hikers pack warm jackets and compasses before ascending steep alpine granite trails.",
        "Quarterly revenue jumped forty two percent driven by enterprise cloud subscriptions globally.",
    ]
    for p_idx, text in enumerate(paragraphs):
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})})
        s = DecodedStreamObject()
        s.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(s)
    buf = io.BytesIO()
    writer.write(buf)
    pdf_bytes = buf.getvalue()

    async def serve_fast(_req):
        return web.Response(body=pdf_bytes, content_type="application/pdf")

    async def serve_slow(_req):
        await asyncio.sleep(2.0)
        return web.Response(body=pdf_bytes, content_type="application/pdf")

    app = web.Application()
    app.router.add_get("/bm25.pdf", serve_fast)
    app.router.add_get("/slow.pdf", serve_slow)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    monkeypatch.setattr(api, "validate_url_destination", lambda _u: None)
    monkeypatch.setattr(
        api,
        "resolve_and_pin_async",
        lambda _u: asyncio.sleep(0, result=egress_broker.PinnedTarget("http", "127.0.0.1", port, "127.0.0.1")),
    )
    monkeypatch.setattr(api, "get_egress_proxy", lambda: None)
    monkeypatch.setattr(api, "acquire_crawler", AsyncMock(side_effect=AssertionError("no browser")))

    cfg = {
        "crawler": {"browser": {"kwargs": {}}, "base_config": {}},
        "limits": {"wall_clock_s": 30, "max_body_bytes": 10 * 1024 * 1024},
    }
    try:
        md, _ = await api.handle_markdown_request(
            None,
            f"http://127.0.0.1:{port}/bm25.pdf",
            api.FilterType.BM25,
            query="quarterly revenue enterprise",
            cache="0",
            config=cfg,
        )
        assert "revenue" in md.lower()
        assert "orchard apples" not in md.lower()

        with pytest.raises(HTTPException) as timed_out:
            await api.handle_markdown_request(
                None,
                f"http://127.0.0.1:{port}/slow.pdf",
                api.FilterType.RAW,
                cache="0",
                config=cfg,
                page_timeout_ms=200,
            )
        assert timed_out.value.status_code == 504
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_md_cache_hit_does_not_repeat_pdf_probe(monkeypatch, tmp_path):
    api = _api()
    import crawl4ai.async_webcrawler as awc
    from crawl4ai.async_database import AsyncDatabaseManager
    from crawl4ai.models import CrawlResult, MarkdownGenerationResult
    from crawl4ai.utils import ensure_content_dirs

    mgr = AsyncDatabaseManager()
    mgr.db_path = str(tmp_path / "cache.db")
    mgr.content_paths = ensure_content_dirs(str(tmp_path))
    await mgr.ainit_db()
    await mgr.update_db_schema()
    mgr._initialized = True
    url = "https://example.com/cached.pdf"
    await mgr.acache_url(
        CrawlResult(
            url=url,
            html="",
            success=True,
            markdown=MarkdownGenerationResult(
                raw_markdown="# Cached PDF",
                markdown_with_citations="# Cached PDF",
                references_markdown="",
                fit_markdown="# Cached PDF",
            ),
            metadata={"pdf_type": "text_based", "page_count": 1},
        )
    )
    monkeypatch.setattr(awc, "async_db_manager", mgr)
    monkeypatch.setattr(api, "validate_url_destination", lambda _u: None)
    probe_spy = AsyncMock(side_effect=AssertionError("cache hit must not probe PDF"))
    acquire_spy = AsyncMock(side_effect=AssertionError("cache hit must not acquire browser"))
    monkeypatch.setattr(api, "_try_fetch_pdf_result", probe_spy)
    monkeypatch.setattr(api, "acquire_crawler", acquire_spy)

    md, res = await api.handle_markdown_request(
        None,
        url,
        api.FilterType.FIT,
        cache="1",
        config={"crawler": {"browser": {"kwargs": {}}, "base_config": {}}, "limits": {"wall_clock_s": 30}},
    )
    assert md == "# Cached PDF"
    assert res.metadata["page_count"] == 1
    probe_spy.assert_not_awaited()
    acquire_spy.assert_not_awaited()


@pytest.mark.asyncio
async def test_md_pdf_markdown_only_skips_html_materialization(monkeypatch):
    api = _api()
    egress_broker = importlib.import_module("egress_broker")
    pdf_bytes = _build_pdf_bytes(text_pages=2)

    async def serve_pdf(_req):
        return web.Response(body=pdf_bytes, content_type="application/pdf")

    app = web.Application()
    app.router.add_get("/mdonly.pdf", serve_pdf)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    monkeypatch.setattr(api, "validate_url_destination", lambda _u: None)
    monkeypatch.setattr(
        api,
        "resolve_and_pin_async",
        lambda _u: __import__("asyncio").sleep(
            0, result=egress_broker.PinnedTarget("http", "127.0.0.1", port, "127.0.0.1")
        ),
    )
    monkeypatch.setattr(api, "get_egress_proxy", lambda: None)

    cfg = {
        "crawler": {"browser": {"kwargs": {}}, "base_config": {}},
        "limits": {"wall_clock_s": 30, "max_body_bytes": 10 * 1024 * 1024},
    }
    try:
        md, res = await api.handle_markdown_request(
            None, f"http://127.0.0.1:{port}/mdonly.pdf", api.FilterType.RAW, cache="0", config=cfg
        )
        assert "Quarterly report" in md
        assert res.cleaned_html == ""
    finally:
        await runner.cleanup()


def test_sdk_pdf_preserves_markdown_structure(tmp_path):
    from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator

    html_out = pdf_processor.render_pdf_markdown_to_html(
        "## Title\n\nParagraph with **bold** and <script>alert(1)</script>.\n\n| A | B |\n| --- | --- |\n| 1 | 2 |\n"
    )
    assert "<pre>" not in html_out
    assert "<script>" not in html_out
    assert "&lt;script&gt;" in html_out
    assert "<h2>Title</h2>" in html_out
    assert "<table>" in html_out

    md_back = DefaultMarkdownGenerator().generate_markdown(input_html=html_out).raw_markdown
    assert "```" not in md_back
    assert "## Title" in md_back

    pdf_path = _write_pdf(tmp_path, text_pages=1)
    result = PDFContentScrapingStrategy(extract_images=False).scrap(str(pdf_path), "")
    assert "<pre>" not in result.cleaned_html


def test_row_header_span_stays_within_row_group():
    html_doc = (
        "<table>"
        "<tbody>"
        "<tr><th rowspan='0'>Sales</th><td>Q1</td><td>100</td></tr>"
        "<tr><td>Q2</td><td>200</td></tr>"
        "</tbody>"
        "<tbody>"
        "<tr><th>Eng</th><td>Q1</td><td>300</td></tr>"
        "<tr><td>Q2</td><td>400</td></tr>"
        "</tbody>"
        "</table>"
    )
    root = lhtml.fromstring("<html><body>" + html_doc + "</body></html>")
    table = DefaultTableExtraction(table_score_threshold=0).extract_tables(root)[0]
    assert table["rows"] == [["Q1", "100"], ["Q2", "200"], ["Q1", "300"], ["Q2", "400"]]
    assert table["row_headers"] == ["Sales", "Sales", "Eng", ""]
    assert table["metadata"]["has_row_headers"] is True


def test_wide_body_row_respects_table_cell_budget():
    wide_cells = "".join(f"<td>c{i}</td>" for i in range(60))
    normal_rows = "".join(f"<tr><td>r{r}</td><td>v{r}</td></tr>" for r in range(20))
    html_doc = (
        "<table><thead><tr><th>A</th><th>B</th></tr></thead>"
        f"<tbody>{normal_rows}<tr>{wide_cells}</tr></tbody></table>"
    )
    root = lhtml.fromstring("<html><body>" + html_doc + "</body></html>")
    table = DefaultTableExtraction(table_score_threshold=0).extract_tables(root, max_cells=200)[0]
    assert table["metadata"]["padding_skipped_cell_budget"] is True
    assert table["metadata"]["cell_budget"] == 200
    assert table["metadata"]["max_row_width"] == 60
    assert len(table["rows"][-1]) == 60  # never silently truncated
    assert len(table["rows"][0]) == 2  # no padded giant matrix allocated
