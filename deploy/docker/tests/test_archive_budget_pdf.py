"""PDF handoff regression tests for the per-Swarm-node archive.org budget."""

import os
import sys

import pytest
from fastapi import HTTPException

DOCKER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if DOCKER_DIR not in sys.path:
    sys.path.insert(0, DOCKER_DIR)

import archive_budget
from test_archive_budget import budget_config, redis_client, redis_url  # noqa: F401


@pytest.mark.asyncio
async def test_pdf_archive_handoff_preserves_egress_policy_and_redirect_budget(
    redis_client, monkeypatch,
):
    import api
    from aiohttp import web

    node = "pdf-archive-node"
    monkeypatch.setenv("CRAWL4AI_NODE", node)
    validated = []
    seen_archive_kwargs = {}

    async def serve_redirect(_request):
        raise web.HTTPFound(location="https://web.archive.org/web/2024/https://example.com/doc.pdf")

    app = web.Application()
    app.router.add_get("/start.pdf", serve_redirect)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]

    import egress_broker

    def record_validate(url):
        validated.append(url)
        if "blocked.archive.org" in url:
            raise HTTPException(status_code=400, detail="URL blocked")

    async def spy_archive_fetch(redis, config, url, **kwargs):
        seen_archive_kwargs.update(kwargs)
        assert kwargs["enforce_egress"] is True
        assert kwargs["overflow_status_code"] == 413
        # Run real archive_budget.fetch redirect validation against a stubbed opener.
        async def hop_opener(hop_url, max_body):
            return 302, {"Location": "https://blocked.archive.org/secret.pdf"}, b""

        return await archive_budget.fetch(
            redis,
            config,
            url,
            opener=hop_opener,
            **{k: v for k, v in kwargs.items()},
        )

    monkeypatch.setattr(api, "validate_url_destination", record_validate)
    monkeypatch.setattr(
        api,
        "resolve_and_pin_async",
        lambda _u: __import__("asyncio").sleep(
            0, result=egress_broker.PinnedTarget("http", "127.0.0.1", port, "127.0.0.1")
        ),
    )
    monkeypatch.setattr(api, "get_egress_proxy", lambda: None)
    monkeypatch.setattr(api, "archive_fetch", spy_archive_fetch)
    monkeypatch.setattr("utils.validate_url_destination", record_validate)

    cfg = budget_config(max_redirect_hops=5)
    cfg["limits"]["max_body_bytes"] = 2048
    try:
        # max_redirects=2 -> 1 direct hop leaves 1 archive hop (stops with 502 instead of resetting to 5).
        with pytest.raises(HTTPException) as capped:
            await api._try_fetch_pdf_result(
                redis_client,
                cfg,
                f"http://127.0.0.1:{port}/start.pdf",
                max_redirects=2,
            )
        assert capped.value.status_code == 502
        assert seen_archive_kwargs["max_redirect_hops"] == 1
        assert seen_archive_kwargs["max_body_bytes"] == 2048

        # max_redirects=3 -> 1 direct hop leaves 2 archive hops; hop 2 hits egress policy refusal (400).
        validated.clear()
        with pytest.raises(HTTPException) as blocked:
            await api._try_fetch_pdf_result(
                redis_client,
                cfg,
                f"http://127.0.0.1:{port}/start.pdf",
                max_redirects=3,
            )
        assert blocked.value.status_code == 400
        assert seen_archive_kwargs["max_redirect_hops"] == 2
        assert any("blocked.archive.org" in u for u in validated)
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_archive_pdf_preserves_upstream_failure_and_returns_413_on_overflow(
    redis_client, monkeypatch,
):
    import api
    import base64

    node = "pdf-archive-err-node"
    monkeypatch.setenv("CRAWL4AI_NODE", node)
    monkeypatch.setattr("utils.validate_url_destination", lambda _u: None)
    cfg = budget_config()
    cfg["limits"]["max_body_bytes"] = 1024

    async def err_404(url, max_body):
        return 404, {"Content-Type": "application/pdf"}, b"%PDF-1.4 missing"

    monkeypatch.setattr(
        api,
        "archive_fetch",
        lambda redis, config, url, **kw: archive_budget.fetch(
            redis, config, url, opener=err_404, **kw
        ),
    )
    res, entry = await api._try_fetch_pdf_result(
        redis_client,
        cfg,
        "https://web.archive.org/web/2024/https://example.com/missing.pdf",
    )
    assert entry is None
    assert res is not None and res.success is False
    assert res.redirected_status_code == 404

    async def oversized(url, max_body):
        assert max_body == 1024
        return 200, {"Content-Type": "application/pdf"}, b"%PDF-1.4 " + b"x" * 2048

    monkeypatch.setattr(
        api,
        "archive_fetch",
        lambda redis, config, url, **kw: archive_budget.fetch(
            redis, config, url, opener=oversized, **kw
        ),
    )
    with pytest.raises(HTTPException) as too_large:
        await api._try_fetch_pdf_result(
            redis_client,
            cfg,
            "https://web.archive.org/web/2024/https://example.com/huge.pdf",
        )
    assert too_large.value.status_code == 413
