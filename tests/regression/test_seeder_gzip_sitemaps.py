"""Gzipped sitemaps are decoded once and read for <lastmod>, URLs, and cache freshness."""
import gzip
import json
import sys
from types import SimpleNamespace

import pytest

# Avoid the optional rank_bm25 dependency when importing the seeder.
sys.modules.setdefault("rank_bm25", SimpleNamespace(BM25Okapi=lambda corpus: None))

from crawl4ai.async_configs import SeedingConfig
from crawl4ai.async_url_seeder import AsyncUrlSeeder, _write_cache

ROOT = "https://example.com/sitemap.xml"
URLSET = """<?xml version="1.0"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
    <url><loc>https://example.com/posts/1</loc><lastmod>2026-12-01</lastmod></url>
    <url><loc>https://example.com/posts/2</loc><lastmod>2026-12-03</lastmod></url>
</urlset>
"""
INDEX = """<?xml version="1.0"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
    <sitemap><loc>{child}</loc></sitemap>
</sitemapindex>
"""


class _Response:
    def __init__(self, url, body):
        self.url = url
        self.status_code = 200
        self.headers = {}
        self.content = body if isinstance(body, bytes) else body.encode()
        self.text = self.content.decode("utf-8", "replace")

    def raise_for_status(self):
        return None


class _Client:
    """Serves bodies by URL; every other URL answers 404 to HEAD and raises on GET."""

    def __init__(self, bodies):
        self.bodies = bodies

    async def head(self, url, **kwargs):
        return SimpleNamespace(status_code=200 if url in self.bodies else 404, url=url, headers={})

    async def get(self, url, **kwargs):
        return _Response(url, self.bodies[url])


def _seeder(tmp_path, bodies):
    seeder = AsyncUrlSeeder(
        client=_Client(bodies), base_directory=tmp_path, cache_root=tmp_path / "head-cache"
    )
    seeder.index_id = "test-index"
    return seeder


def _config(source="sitemap"):
    return SeedingConfig(source=source, hits_per_sec=0, concurrency=2)


async def _seed(seeder, source="sitemap"):
    return sorted(item["url"] for item in await seeder.urls("example.com", _config(source)))


def _cache_file(seeder):
    (path,) = seeder.cache_dir.glob("sitemap_example.com_*.json")
    return path


@pytest.mark.asyncio
async def test_urls_reads_a_prefetched_gzip_root(tmp_path):
    seeder = _seeder(tmp_path, {ROOT: gzip.compress(URLSET.encode())})

    assert await _seed(seeder) == ["https://example.com/posts/1", "https://example.com/posts/2"]


@pytest.mark.asyncio
async def test_gzip_root_lastmod_is_cached_for_freshness(tmp_path):
    seeder = _seeder(tmp_path, {ROOT: gzip.compress(URLSET.encode())})
    await _seed(seeder)

    assert json.loads(_cache_file(seeder).read_text())["sitemap_lastmod"] == "2026-12-03"


@pytest.mark.asyncio
async def test_cache_without_timestamp_is_refreshed_when_sitemap_has_one(tmp_path):
    seeder = _seeder(tmp_path, {ROOT: gzip.compress(URLSET.encode())})
    # Cache a stale URL list the way an earlier run stored it: no sitemap timestamp.
    await _seed(seeder)
    _write_cache(_cache_file(seeder), ["https://example.com/stale"], ROOT, None)

    assert await _seed(seeder) == ["https://example.com/posts/1", "https://example.com/posts/2"]


@pytest.mark.asyncio
async def test_current_cache_is_still_served(tmp_path):
    seeder = _seeder(tmp_path, {ROOT: gzip.compress(URLSET.encode())})
    await _seed(seeder)
    _write_cache(_cache_file(seeder), ["https://example.com/cached"], ROOT, "2026-12-03")

    assert await _seed(seeder) == ["https://example.com/cached"]


@pytest.mark.asyncio
async def test_undecodable_gzip_root_is_logged_once_and_common_crawl_still_runs(tmp_path, monkeypatch):
    seeder = _seeder(tmp_path, {ROOT: b"\x1f\x8b" + b"not a gzip stream"})
    logged = []
    monkeypatch.setattr(seeder, "_log", lambda level, message, **kw: logged.append((level, message)))

    async def common_crawl(domain, pattern, force):
        yield "https://example.com/from-cc"

    monkeypatch.setattr(seeder, "_from_cc", common_crawl)

    assert await _seed(seeder, "sitemap+cc") == ["https://example.com/from-cc"]
    assert [m for lvl, m in logged if "decode" in m] == ["Cannot decode gzipped sitemap {url}: {error}"]


CHILD = "https://example.com/posts.xml.gz"


@pytest.mark.asyncio
@pytest.mark.parametrize("child_body", [gzip.compress(URLSET.encode()), URLSET.encode()])
async def test_gzip_child_sitemap_decodes_with_or_without_client_decoding(tmp_path, child_body):
    seeder = _seeder(tmp_path, {ROOT: INDEX.format(child=CHILD), CHILD: child_body})

    assert await _seed(seeder) == ["https://example.com/posts/1", "https://example.com/posts/2"]


@pytest.mark.asyncio
async def test_gzip_child_without_gz_suffix_decodes(tmp_path):
    child = "https://example.com/posts.xml?v=2"
    seeder = _seeder(tmp_path, {ROOT: INDEX.format(child=child), child: gzip.compress(URLSET.encode())})

    assert await _seed(seeder) == ["https://example.com/posts/1", "https://example.com/posts/2"]
