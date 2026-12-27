from unittest.mock import AsyncMock

import api
import httpx
import pytest
import server
from api import MarkdownFailure
from auth import create_access_token
from crawl4ai import AsyncWebCrawler, async_webcrawler
from crawl4ai.models import AsyncCrawlResponse, CrawlResult, MarkdownGenerationResult
from fastapi import HTTPException


def _captured(**fields):
    return CrawlResult(
        url='https://example.com/', html='<p>captured</p>', success=True, status_code=200,
        redirected_url='https://example.com/final', redirected_status_code=200,
        markdown=MarkdownGenerationResult(raw_markdown='raw text', markdown_with_citations='',
                                          references_markdown='', fit_markdown='fit text'),
    ).model_copy(update=fields)


async def _post_full_and_compact(monkeypatch, render, mode='fit'):
    monkeypatch.setattr(server, 'handle_markdown_request', render)
    monkeypatch.setenv('CRAWL4AI_API_TOKEN', 'test-token')
    monkeypatch.setitem(server.app.dependency_overrides, server.token_dep, lambda: {})
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=server.app), base_url='http://test',
        headers={'Authorization': 'Bearer test-token'},
    ) as client:
        body = {'url': 'https://example.com/', 'f': mode}
        return (await client.post('/md', json=body),
                await client.post('/md', json={**body, 'include_capture': False}))


def _without_correlation(body):
    return {k: v for k, v in body.items() if k != 'correlation_id'}


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['fit', 'raw'])
@pytest.mark.parametrize('evidence', [
    {'status_code': 302},
    {'redirected_status_code': 403},
    {'html_original_bytes': 9_000_000},
], ids=['redirected', 'target-denied', 'truncated'])
async def test_capture_opt_out_drops_only_the_two_capture_fields(monkeypatch, mode, evidence):
    result = _captured(**evidence)

    async def render(*args, **kwargs):
        return ('fit text' if mode == 'fit' else 'raw text'), result

    full, compact = await _post_full_and_compact(monkeypatch, render, mode)

    assert full.status_code == compact.status_code == 200
    assert (full.json()['html'], full.json()['raw_markdown']) == ('<p>captured</p>', 'raw text')
    assert compact.json() == {
        k: v for k, v in full.json().items() if k not in {'html', 'raw_markdown'}
    }
    for header in ('Crawl4AI-Target-Denial', 'X-Crawl4ai-Html-Truncated'):
        assert compact.headers.get(header) == full.headers.get(header)
    if 'redirected_status_code' in evidence:
        assert compact.headers['Crawl4AI-Target-Denial'] == '403'
    if 'html_original_bytes' in evidence:
        assert compact.headers['X-Crawl4ai-Html-Truncated'] == '9000000'


@pytest.mark.asyncio
async def test_capture_opt_out_keeps_failure_evidence(monkeypatch):
    result = _captured(redirected_status_code=403)

    async def render(*args, **kwargs):
        raise MarkdownFailure(HTTPException(502, 'Blocked by anti-bot protection'), result)

    full, compact = await _post_full_and_compact(monkeypatch, render)

    assert full.status_code == compact.status_code == 502
    assert _without_correlation(compact.json()) == _without_correlation(full.json())
    assert compact.json()['html'] == '<p>captured</p>'
    assert compact.headers['Crawl4AI-Target-Denial'] == '403'


def test_md_does_not_need_the_schema_html_step(stock_client, monkeypatch, tmp_path):
    crawler = AsyncWebCrawler(base_directory=str(tmp_path))
    crawler.ready = True
    monkeypatch.setattr(crawler.crawler_strategy, 'crawl', AsyncMock(return_value=AsyncCrawlResponse(
        html='<html><body><h1>Title</h1><p>' + 'Article text. ' * 40 + '</p></body></html>',
        status_code=200, response_headers={},
    )))
    monkeypatch.setattr(api, 'validate_url_destination', lambda _: None)
    monkeypatch.setattr(api, 'acquire_crawler', AsyncMock(return_value=crawler))
    monkeypatch.setattr(api, '_dispose_crawler', AsyncMock())

    def unavailable(*args, **kwargs):
        raise RuntimeError('schema HTML was built')

    monkeypatch.setattr(async_webcrawler, 'preprocess_html_for_schema', unavailable)

    response = stock_client.post('/md', json={'url': 'https://example.test/', 'f': 'fit'}, headers={
        'Authorization': f"Bearer {create_access_token({'sub': 'test@example.com'})}"})

    assert response.status_code == 200, response.text
    assert 'Article text.' in response.json()['markdown']
