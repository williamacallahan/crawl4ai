"""Multi-process SQLite WAL initialization and busy-timeout regressions.

Verifies that concurrent OS processes sharing container-local Crawl4AI cache
directories initialize and use both ``robots_cache.db`` and ``crawl4ai.db``
without ``sqlite3.OperationalError: database is locked``, and that the Docker
entrypoint pre-initializes both databases in WAL mode before starting
``supervisord``.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from crawl4ai.async_database import AsyncDatabaseManager
from crawl4ai.models import CrawlResult
from crawl4ai.utils import RobotsParser, ensure_content_dirs

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKER_DIR = REPO_ROOT / "deploy" / "docker"

_WORKER_SCRIPT = """
import asyncio
import os
import sys
import time
from pathlib import Path

from crawl4ai.async_database import async_db_manager
from crawl4ai.models import CrawlResult
from crawl4ai.utils import RobotsParser

worker_id = int(sys.argv[1])
ready_file = Path(sys.argv[2])
go_file = Path(sys.argv[3])

ready_file.write_text("ready", encoding="utf-8")
deadline = time.monotonic() + 20.0
while not go_file.exists():
    if time.monotonic() > deadline:
        raise TimeoutError("timed out waiting for start barrier")
    time.sleep(0.005)


async def run_worker() -> None:
    parser = RobotsParser()
    for iteration in range(6):
        domain = f"https://worker-{worker_id}-{iteration}.example.com"
        rules = f"User-agent: *\\nDisallow: /blocked-{worker_id}-{iteration}\\n"
        parser._cache_rules(domain, rules)
        cached, is_fresh = parser._get_cached_rules(domain)
        assert is_fresh and cached == rules

        url = f"https://example.com/worker/{worker_id}/{iteration}"
        await async_db_manager.acache_url(
            CrawlResult(
                url=url,
                html=f"<html><body>worker {worker_id} iter {iteration}</body></html>",
                success=True,
            )
        )
        loaded = await async_db_manager.aget_cached_url(url)
        assert loaded is not None and loaded.url == url
    await async_db_manager.cleanup()


asyncio.run(run_worker())
"""


def test_multiprocess_cold_init_and_writes_have_no_lock_errors(tmp_path):
    """Four concurrent processes starting against an empty cache dir must not lock."""
    worker_count = 4
    ready_files = [tmp_path / f"ready-{idx}" for idx in range(worker_count)]
    go_file = tmp_path / "go"

    env = {
        **os.environ,
        "CRAWL4_AI_BASE_DIRECTORY": str(tmp_path),
        "HOME": str(tmp_path),
        "PYTHONPATH": str(REPO_ROOT),
    }

    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _WORKER_SCRIPT, str(idx), str(ready_files[idx]), str(go_file)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for idx in range(worker_count)
    ]

    try:
        deadline = time.monotonic() + 20.0
        while not all(path.exists() for path in ready_files):
            assert time.monotonic() < deadline, "workers failed to reach start barrier"
            time.sleep(0.01)
        go_file.write_text("go", encoding="utf-8")

        outputs = [proc.communicate(timeout=45) for proc in procs]
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    for idx, (proc, (stdout, stderr)) in enumerate(zip(procs, outputs)):
        combined = f"{stdout}\n{stderr}"
        assert proc.returncode == 0, f"worker {idx} failed (rc={proc.returncode}): {combined}"
        assert "database is locked" not in combined.lower(), f"worker {idx} hit lock error: {combined}"

    robots_db = tmp_path / ".crawl4ai" / ".crawl4ai" / "robots" / "robots_cache.db"
    crawl_db = tmp_path / ".crawl4ai" / "crawl4ai.db"
    assert robots_db.is_file()
    assert crawl_db.is_file()

    for db_file in (robots_db, crawl_db):
        conn = sqlite3.connect(db_file)
        try:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert str(mode).lower() == "wal"
        finally:
            conn.close()

    conn = sqlite3.connect(crawl_db)
    try:
        count = conn.execute("SELECT COUNT(*) FROM crawled_data").fetchone()[0]
        assert count == worker_count * 6
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_get_connection_preserves_30s_busy_timeout_and_reads_during_writer_lock(tmp_path):
    """Connections keep 30s busy_timeout and read without write-locking WAL mode."""
    mgr = AsyncDatabaseManager()
    mgr.db_path = str(tmp_path / "crawl4ai.db")
    mgr.content_paths = ensure_content_dirs(str(tmp_path))
    await mgr.ainit_db()
    await mgr.update_db_schema()
    mgr._initialized = True

    await mgr.acache_url(CrawlResult(url="https://example.com/item", html="<p>ok</p>", success=True))

    async with mgr.get_connection() as db:
        async with db.execute("PRAGMA busy_timeout") as cursor:
            busy_timeout = (await cursor.fetchone())[0]
        assert busy_timeout == 30_000

    # Hold a real BEGIN IMMEDIATE write lock on a separate SQLite connection
    # while a fresh AsyncDatabaseManager (unconfirmed WAL cache) reads a row.
    writer = sqlite3.connect(mgr.db_path, isolation_level=None)
    try:
        writer.execute("BEGIN IMMEDIATE")
        reader = AsyncDatabaseManager()
        reader.db_path = mgr.db_path
        reader.content_paths = mgr.content_paths
        reader._initialized = True
        cached = await reader.aget_cached_url("https://example.com/item")
        assert cached is not None
        assert cached.html == "<p>ok</p>"
        await reader.cleanup()
    finally:
        writer.execute("ROLLBACK")
        writer.close()
        await mgr.cleanup()


@pytest.mark.asyncio
async def test_robots_parser_enforces_disallow_and_avoids_wal_write_lock_on_init(tmp_path):
    """RobotsParser keeps 30s busy_timeout, skips redundant WAL switches, and enforces Disallow."""
    async def robots_txt(_request):
        return web.Response(text="User-agent: *\nDisallow: /private\n")

    app = web.Application()
    app.router.add_get("/robots.txt", robots_txt)

    parser = RobotsParser(cache_dir=str(tmp_path))
    with parser._connect() as conn:
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 30_000
        assert str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"

    # While a separate connection holds a write transaction, constructing a new
    # RobotsParser must succeed immediately without trying to flip journal_mode.
    writer = sqlite3.connect(parser.db_path, isolation_level=None)
    try:
        writer.execute("BEGIN IMMEDIATE")
        second = RobotsParser(cache_dir=str(tmp_path))
        assert second.db_path == parser.db_path
    finally:
        writer.execute("ROLLBACK")
        writer.close()

    async with TestServer(app) as origin:
        assert not await parser.can_fetch(str(origin.make_url("/private/doc")))
        assert await parser.can_fetch(str(origin.make_url("/public/doc")))


def test_entrypoint_preinitializes_sqlite_caches_before_supervisord(tmp_path):
    """entrypoint.sh initializes both SQLite caches in WAL mode before starting supervisord."""
    (tmp_path / "config.yml").write_text('security:\n  api_token: ""\n', encoding="utf-8")

    fake_python = tmp_path / "python3"
    fake_python.write_text('#!/bin/sh\nexec "$TEST_PYTHON" "$@"\n', encoding="utf-8")
    fake_python.chmod(0o755)

    # Stub supervisord verifies both databases already exist in WAL mode with
    # their tables created before any supervised worker process launches.
    fake_supervisor = tmp_path / "supervisord"
    fake_supervisor.write_text(
        "#!/bin/sh\n"
        'exec "$TEST_PYTHON" -c \'\n'
        "import os, sqlite3\n"
        "from pathlib import Path\n"
        "home = Path(os.environ[\"HOME\"])\n"
        "checks = [\n"
        "    (home / \".crawl4ai\" / \".crawl4ai\" / \"robots\" / \"robots_cache.db\", \"robots_cache\"),\n"
        "    (home / \".crawl4ai\" / \"crawl4ai.db\", \"crawled_data\"),\n"
        "]\n"
        "for db_path, table_name in checks:\n"
        "    assert db_path.is_file(), f\"missing {db_path}\"\n"
        "    conn = sqlite3.connect(db_path)\n"
        "    try:\n"
        "        mode = conn.execute(\"PRAGMA journal_mode\").fetchone()[0]\n"
        "        assert str(mode).lower() == \"wal\", f\"{db_path} mode={mode}\"\n"
        "        row = conn.execute(\"SELECT name FROM sqlite_master WHERE type=\\\"table\\\" AND name=?\", (table_name,)).fetchone()\n"
        "        assert row is not None, f\"missing table {table_name} in {db_path}\"\n"
        "    finally:\n"
        "        conn.close()\n"
        "print(\"preinit-verified\")\n"
        "'\n",
        encoding="utf-8",
    )
    fake_supervisor.chmod(0o755)

    result = subprocess.run(
        ["/bin/bash", str(DOCKER_DIR / "entrypoint.sh")],
        cwd=tmp_path,
        env={
            "PATH": f"{tmp_path}{os.pathsep}{os.defpath}",
            "PYTHONPATH": str(DOCKER_DIR),
            "HOME": str(tmp_path),
            "TEST_PYTHON": sys.executable,
            "REDIS_HOST": "test-redis",
            "CRAWL4AI_API_TOKEN": "test-token-123",
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
    assert "preinit-verified" in result.stdout
