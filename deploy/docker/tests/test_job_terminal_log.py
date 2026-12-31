import asyncio

import test_crawl_job_queue_redis as queue_fixtures
from redis import asyncio as aioredis

public_seed_validation = queue_fixtures.public_seed_validation
redis_url = queue_fixtures.redis_url


def test_finished_job_logs_one_terminal_record_with_its_trace(redis_url, caplog):
    from crawl_job_queue import CrawlJobQueue

    trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"

    async def exercise():
        client = aioredis.from_url(redis_url)
        queue = CrawlJobQueue(client, queue_fixtures.queue_config())
        try:
            await queue.ensure_group()
            task_id = await queue.enqueue(["https://traced.example"], {}, {}, None, None,
                                          owner="alice", trace_id=trace_id)
            entry = (await queue.read_new("worker-a"))[0]
            payload = await queue.load_payload(task_id)
            assert payload is not None
            attempt = await queue.start_attempt(entry, payload, "worker-a")
            with caplog.at_level("INFO", logger="crawl_job_queue"):
                await queue.complete(entry, payload, attempt, error="Every crawled URL failed")
            return task_id
        finally:
            await client.aclose()

    task_id = asyncio.run(exercise())
    terminal = [r.getMessage() for r in caplog.records if "event=job_terminal" in r.getMessage()]
    assert len(terminal) == 1
    assert "\n" not in terminal[0]
    assert f"task_id={task_id}" in terminal[0]
    assert "status=failed" in terminal[0]
    assert "reason=all_urls_failed" in terminal[0]
    assert "attempt=1" in terminal[0]
    assert "duration_ms=" in terminal[0]
    assert f"trace_id={trace_id}" in terminal[0]
    assert terminal[0].endswith(" source_event=web_source_failure")
    [failure] = [r.message for r in caplog.records if r.name == "crawl4ai.source_failure"]
    assert f"job_id={task_id} target_scope=withheld" in failure
    assert "traced.example" not in failure


def test_worker_reports_only_verified_failed_sites_before_result_projection(
    redis_url, offline_dns, monkeypatch, caplog
):
    from types import SimpleNamespace

    import crawler_pool
    import egress_broker
    import utils
    from crawl4ai.models import CrawlResult
    from crawl_job_queue import CrawlJobQueue
    from crawl_job_worker import CrawlJobWorker

    trace = "a" * 32
    first = "https://one.example/report?token=private"
    second = "https://two.xn--p1ai/other"
    private = "https://db.internal.example/"
    offline_dns.set("127.0.0.1", "127.0.0.1")
    offline_dns.set("db.internal.example", "10.0.0.4")
    monkeypatch.setattr(egress_broker, "ALLOW_INTERNAL", False)
    monkeypatch.setattr(utils, "ALLOW_INTERNAL_URLS", False)

    batch_started = asyncio.Event()
    single_started = asyncio.Event()

    async def failed_browser(_cfg):
        async def arun(url, **_kwargs):
            if url == first and not batch_started.is_set():
                single_started.set()
                await asyncio.wait_for(batch_started.wait(), 3)
            telemetry: dict[str, str | int] = {"reason": "anti_bot" if url == first else "page_timeout"}
            redirect = url
            if url.endswith("/redirect"):
                redirect = private
            elif url.endswith("/unknown"):
                redirect = None
                telemetry["redirect_hops"] = 1
            elif url.endswith("/refused"):
                telemetry = {"reason": "destination_refused", "hop": "egress_policy"}
            elif url.endswith("/navigation"):
                telemetry["document_host"] = "db.internal.example"
                redirect = None
            elif url.startswith("http:"):
                telemetry = {"reason": "anti_bot", "phase": "html_capture"}
            return CrawlResult(url=url, success=False, html="",
                               status_code=302 if url.endswith("/hop") else 403,
                               redirected_url=redirect, redirected_status_code=403,
                               failure_telemetry=telemetry)

        async def arun_many(urls, **_kwargs):
            await asyncio.wait_for(single_started.wait(), 3)
            batch_started.set()
            return [await arun(url) for url in reversed(urls)]

        return SimpleNamespace(arun=arun, arun_many=arun_many, active_requests=1)

    monkeypatch.setattr(crawler_pool, "_get_admitted_crawler", failed_browser)

    async def exercise():
        async with aioredis.from_url(redis_url) as client:
            cfg = {**utils.load_config(), **queue_fixtures.queue_config()}
            queue = CrawlJobQueue(client, cfg)
            await queue.ensure_group()
            async def submit(urls, owner):
                task_id = await queue.enqueue(urls, {}, {}, ["success"], None, owner=owner, trace_id=trace)
                [entry] = await queue.read_new(owner)
                assert entry.task_id == task_id
                worker = CrawlJobWorker(queue, cfg, owner, webhook_service=object())
                return task_id, worker.process(entry)

            single, run_single = await submit([first], "worker-a")
            batch, run_batch = await submit([second, second, first], "worker-b")
            await asyncio.gather(run_single, run_batch)
            hidden = []
            for url in (second + "/redirect", second + "/unknown", second + "/refused",
                        second + "/navigation", "http://public.example/", "http://public.example/hop", private):
                task_id, run = await submit([url], "worker-a")
                await run
                hidden.append(task_id)
            monkeypatch.setattr(utils, "ALLOW_INTERNAL_URLS", True)
            bypass, run = await submit([private], "worker-a")
            await run
            hidden.append(bypass)
            for task_id in (single, batch, *hidden):
                assert await client.hget(queue.task_key(task_id), "status") == b"failed"
            return single, batch, hidden

    single, batch, hidden = asyncio.run(exercise())
    failures = [r.message for r in caplog.records if r.name == "crawl4ai.source_failure"]
    assert all("token=" not in line and "db.internal" not in line for line in failures)
    fields = [dict(token.split("=", 1) for token in line.split()) for line in failures]
    assert sorted((row["job_id"], row["target_scope"], row["target_host"]) for row in fields) == sorted([
        (single, "public", "one.example"), (batch, "public", "one.example"),
        (batch, "public", "two.xn--p1ai"), *((job, "withheld", "-") for job in hidden),
    ])
    assert {row["target_host"]: row["error_class"] for row in fields if row["job_id"] == batch} == {
        "one.example": "anti_bot", "two.xn--p1ai": "page_timeout",
    }
