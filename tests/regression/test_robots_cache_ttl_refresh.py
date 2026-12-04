import sqlite3

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from crawl4ai.utils import RobotsParser


@pytest.mark.asyncio
async def test_unchanged_refetch_renews_robots_policy_until_next_expiry(tmp_path):
    rules = "User-agent: *\nDisallow: /restricted\n"

    async def robots_txt(_request):
        return web.Response(text=rules)

    app = web.Application()
    app.router.add_get("/robots.txt", robots_txt)
    parser = RobotsParser(cache_dir=tmp_path)

    def expire_rules():
        with sqlite3.connect(parser.db_path) as connection:
            connection.execute("UPDATE robots_cache SET fetch_time = 0")

    async with TestServer(app) as origin:
        target = str(origin.make_url("/restricted"))
        assert not await parser.can_fetch(target)
        expire_rules()
        assert not await parser.can_fetch(target)

        rules = "User-agent: *\nAllow: /restricted\n"
        assert not await parser.can_fetch(target), "the successful refetch must renew the TTL"

        expire_rules()
        assert await parser.can_fetch(target)
