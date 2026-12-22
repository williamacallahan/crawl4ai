import asyncio
import time
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import api
import crawler_pool
import egress_broker
import llm_broker
import pytest
import utils
from redis import asyncio as aioredis
from redis.exceptions import NoScriptError
from test_crawl_job_queue_redis import redis_url  # noqa: F401

from crawl4ai import AsyncWebCrawler, CrawlerRunConfig
from crawl4ai.async_logger import AsyncLogger
from crawl4ai.markdown_generation_strategy import MarkdownGenerationStrategy
from crawl4ai.models import MarkdownGenerationResult
from utils import load_config


class PermitRedis:
    def __init__(self, acquired=True):
        self.hset = AsyncMock()
        self.expire = AsyncMock()
        self.eval = AsyncMock(return_value=1 if acquired else 0)
        self.evalsha = AsyncMock(side_effect=NoScriptError("NOSCRIPT"))


@pytest.mark.parametrize(
    ("request_config", "expected_delay"),
    [
        ({}, 1.0),
        ({"delay_before_return_html": 0.0}, 0.0),
        (
            {
                "type": "CrawlerRunConfig",
                "params": {"delay_before_return_html": 0.1},
            },
            0.1,
        ),
        ({"params": {"delay_before_return_html": 0.0}}, 1.0),
    ],
)
def test_server_defaults_preserve_explicit_wire_values(
    request_config,
    expected_delay,
):
    loaded = CrawlerRunConfig.load(request_config)

    api.apply_server_crawler_defaults(loaded, request_config, load_config())

    assert loaded.delay_before_return_html == expected_delay


@pytest.mark.parametrize(
    "request_config",
    [{}, {"type": "CrawlerRunConfig", "params": {}}],
)
def test_per_url_configs_receive_omitted_server_defaults(request_config):
    loaded = CrawlerRunConfig.load(request_config)

    api.apply_server_crawler_defaults(loaded, request_config, load_config())

    assert loaded.delay_before_return_html == 1.0


def test_markdown_uses_server_render_readiness_default(monkeypatch):
    captured = {}
    markdown_result = SimpleNamespace(
        raw_markdown="raw",
        fit_markdown="fit",
    )

    async def arun(_crawler, *args, **kwargs):
        captured["config"] = kwargs["config"]
        return SimpleNamespace(
            success=True, markdown=markdown_result, redirected_url=None,
            html_truncated=False, html_original_bytes=None,
        )

    async def get_crawler(_browser_config):
        return object()

    async def release_crawler(_crawler):
        return None

    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(api, "_crawler_arun", arun)
    monkeypatch.setattr(crawler_pool, "get_crawler", get_crawler)
    monkeypatch.setattr(crawler_pool, "release_crawler", release_crawler)
    monkeypatch.setattr(egress_broker, "enforce_egress", lambda _config: None)

    markdown, _ = asyncio.run(
        api.handle_markdown_request(
            object(),
            "https://example.com",
            api.FilterType.FIT,
            config=load_config(),
        )
    )

    assert markdown == "fit"
    assert captured["config"].delay_before_return_html == 1.0


def test_llm_markdown_uses_one_async_provider_call(monkeypatch):
    completion = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="<content># Filtered</content>")
            )
        ]
    )

    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(
        api,
        "_crawler_arun",
        AsyncMock(
            return_value=SimpleNamespace(
                success=True,
                html_truncated=False,
                html_original_bytes=None,
                cleaned_html="<h1>Example</h1>",
                redirected_url=None,
                markdown=SimpleNamespace(
                    raw_markdown="# Example",
                    fit_markdown="",
                ),
            )
        ),
    )
    monkeypatch.setattr(crawler_pool, "get_crawler", AsyncMock(return_value=object()))
    monkeypatch.setattr(crawler_pool, "release_crawler", AsyncMock())
    monkeypatch.setattr(egress_broker, "enforce_egress", lambda _config: None)
    monkeypatch.setattr(
        api,
        "aperform_completion_with_backoff",
        AsyncMock(return_value=completion),
    )
    monkeypatch.setattr(
        llm_broker,
        "resolve_llm",
        lambda *_args, **_kwargs: {
            "provider": "openai/qwen3.8-27b",
            "api_token": "test-only",
            "temperature": None,
            "base_url": "https://gateway.example/v1",
            "extra_args": {
                "timeout": 300,
                "num_retries": 0,
                "reasoning_effort": "low",
                "max_tokens": 4096,
            },
        },
    )

    markdown, _ = asyncio.run(
        api.handle_markdown_request(
            PermitRedis(),
            "https://example.com",
            api.FilterType.LLM,
            query="Keep the title",
            config=load_config(),
        )
    )

    assert markdown == "# Filtered"
    api.aperform_completion_with_backoff.assert_awaited_once()


def test_quick_llm_uses_server_render_readiness_default(monkeypatch):
    captured = {}
    crawl_result = SimpleNamespace(
        success=True,
        html_truncated=False,
        html_original_bytes=None,
        markdown=SimpleNamespace(
            fit_markdown="context",
            raw_markdown="context",
        ),
    )
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))]
    )

    async def arun(_crawler, *args, **kwargs):
        captured["config"] = kwargs["config"]
        return crawl_result

    async def get_crawler(_browser_config):
        return object()

    async def release_crawler(_crawler):
        return None

    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(api, "_crawler_arun", arun)
    monkeypatch.setattr(
        api,
        "aperform_completion_with_backoff",
        AsyncMock(return_value=completion),
    )
    monkeypatch.setattr(
        llm_broker,
        "resolve_llm",
        lambda *_args, **_kwargs: {
            "provider": "test/provider",
            "api_token": "test-only",
            "temperature": 0.0,
            "base_url": None,
            "extra_args": {
                "timeout": 300,
                "num_retries": 0,
                "reasoning_effort": "low",
                "max_tokens": 4096,
            },
        },
    )
    monkeypatch.setattr(crawler_pool, "get_crawler", get_crawler)
    monkeypatch.setattr(crawler_pool, "release_crawler", release_crawler)
    monkeypatch.setattr(egress_broker, "enforce_egress", lambda _config: None)

    answer = asyncio.run(
        api.handle_llm_qa(
            "https://example.com",
            "question",
            {
                **load_config(),
                "llm": {
                    "provider": "test/provider",
                    "api_key": "test-only",
                },
            },
            redis=PermitRedis(),
        )
    )

    assert answer == "answer"
    assert captured["config"].delay_before_return_html == 1.0
    assert api.aperform_completion_with_backoff.await_args.kwargs["max_attempts"] == 1


def test_llm_job_uses_async_budget_and_rejects_error_blocks(monkeypatch, redis_url):
    captured = {}

    class FakeCrawler:
        async def arun(self, *, config, **_kwargs):
            captured["extra_args"] = config.extraction_strategy.extra_args
            captured["apply_chunking"] = config.extraction_strategy.apply_chunking
            return SimpleNamespace(
                success=True,
                extracted_content='[{"error":true,"content":"provider timeout"}]',
            )

    config = load_config()
    webhook = SimpleNamespace(notify_job_completion=AsyncMock())

    monkeypatch.setattr(crawler_pool, "get_crawler", AsyncMock(return_value=FakeCrawler()))
    monkeypatch.setattr(crawler_pool, "release_crawler", AsyncMock())
    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(api, "WebhookDeliveryService", lambda _config: webhook)
    monkeypatch.setattr(utils, "load_config", lambda: config)
    monkeypatch.setattr(egress_broker, "enforce_egress", lambda _config: None)
    monkeypatch.setattr(
        llm_broker,
        "resolve_llm",
        lambda *_args, **_kwargs: {
            "provider": "openai/qwen3.8-27b",
            "api_token": "test-only",
            "temperature": None,
            "base_url": "https://gateway.example/v1",
            "extra_args": {
                "timeout": 300,
                "num_retries": 0,
                "reasoning_effort": "low",
                "max_tokens": 4096,
            },
        },
    )

    async def exercise():
        redis = aioredis.from_url(redis_url, decode_responses=True)
        try:
            await redis.hset("task:llm_test", mapping={"status": "processing"})
            await api.process_llm_extraction(redis, config, "llm_test", "https://example.com", "extract")
            return await redis.hgetall("task:llm_test")
        finally:
            await redis.delete("task:llm_test")
            await redis.aclose()

    stored = asyncio.run(exercise())
    assert captured["extra_args"] == {
        "timeout": 300,
        "num_retries": 0,
        "reasoning_effort": "low",
        "max_tokens": 12288,
    }
    assert captured["apply_chunking"] is False
    assert (stored["status"], stored["error"]) == (api.TaskStatus.FAILED, "provider timeout")
    webhook.notify_job_completion.assert_awaited_once_with(
        task_id="llm_test",
        task_type="llm_extraction",
        status="failed",
        urls=["https://example.com"],
        webhook_config=None,
        error="provider timeout",
    )


def test_concurrent_llm_request_fails_without_calling_provider(monkeypatch):
    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(
        api,
        "aperform_completion_with_backoff",
        AsyncMock(side_effect=AssertionError("provider must not be called")),
    )
    monkeypatch.setattr(
        crawler_pool,
        "get_crawler",
        AsyncMock(
            return_value=SimpleNamespace()
        ),
    )
    monkeypatch.setattr(crawler_pool, "release_crawler", AsyncMock())
    monkeypatch.setattr(
        api,
        "_crawler_arun",
        AsyncMock(
            return_value=SimpleNamespace(
                success=True,
                html_truncated=False,
                html_original_bytes=None,
                markdown=SimpleNamespace(
                    fit_markdown="context",
                    raw_markdown="context",
                ),
            )
        ),
    )
    monkeypatch.setattr(egress_broker, "enforce_egress", lambda _config: None)

    with pytest.raises(api.HTTPException) as error:
        asyncio.run(
            api.handle_llm_qa(
                "https://example.com",
                "question",
                load_config(),
                redis=PermitRedis(acquired=False),
            )
        )

    assert error.value.status_code == 503
    assert error.value.headers == {"Retry-After": "30"}
    api.aperform_completion_with_backoff.assert_not_awaited()


def test_lost_llm_permit_cancels_the_protected_operation():
    redis = PermitRedis()
    redis.eval = AsyncMock(side_effect=[1, 0, 1])
    config = load_config()
    config["llm"]["permit_ttl_seconds"] = 0.03

    async def exercise():
        with pytest.raises(api.HTTPException) as error:
            async with api.llm_permit(redis, config):
                await asyncio.sleep(1)
        return error.value

    error = asyncio.run(exercise())

    assert error.status_code == 503
    assert error.detail == "Crawl4AI LLM capacity lease was lost"


def test_llm_permit_release_failure_does_not_discard_successful_work():
    """A Redis failure during permit release must not mask a successful body.

    Regression: previously a ConnectionError raised by the release Lua call in
    the ``finally`` block propagated to callers, turning successful LLM work
    into HTTP 500 responses.
    """
    redis = PermitRedis()
    redis.eval = AsyncMock(side_effect=[1, ConnectionError("Redis connection lost")])
    config = load_config()
    config["llm"]["permit_ttl_seconds"] = 300

    async def exercise():
        result = None
        async with api.llm_permit(redis, config):
            result = "SUCCESS: LLM answer generated"
        return result

    result = asyncio.run(exercise())

    assert result == "SUCCESS: LLM answer generated"
    # The renewal heartbeat never fires for a fast body with a 300s TTL, so the
    # only eval call after acquisition is the release attempt: it must still be
    # made, and it must not raise out of the context manager.
    assert [call.args[0] for call in redis.eval.await_args_list] == [
        api._ACQUIRE_LLM_PERMIT, api._RELEASE_LLM_PERMIT,
    ]


def test_llm_permit_release_failure_does_not_mask_body_exception():
    """Release cleanup failure must not replace the body's original exception."""
    redis = PermitRedis()
    redis.eval = AsyncMock(side_effect=[1, ConnectionError("Redis connection lost")])
    config = load_config()
    config["llm"]["permit_ttl_seconds"] = 300

    async def exercise():
        async with api.llm_permit(redis, config):
            raise RuntimeError("LLM body failed")

    with pytest.raises(RuntimeError, match="LLM body failed"):
        asyncio.run(exercise())


def test_llm_permit_release_failure_does_not_mask_lease_lost_signal():
    """Release failure must not hide the lease-lost HTTPException raised on cancellation."""
    redis = PermitRedis()
    redis.eval = AsyncMock(side_effect=[1, 0, ConnectionError("Redis connection lost")])
    config = load_config()
    config["llm"]["permit_ttl_seconds"] = 0.03

    async def exercise():
        with pytest.raises(api.HTTPException) as error:
            async with api.llm_permit(redis, config):
                await asyncio.sleep(1)
        return error.value

    error = asyncio.run(exercise())

    assert error.status_code == 503
    assert error.detail == "Crawl4AI LLM capacity lease was lost"


def test_handle_llm_qa_returns_result_when_permit_release_fails(monkeypatch):
    """End-to-end: handle_llm_qa must return the answer even if Redis release fails.

    Without the fix, the ConnectionError from the release cleanup surfaced as an
    HTTP 500 from handle_llm_qa's catch-all, discarding the successful answer.
    """
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))]
    )

    async def arun(_crawler, *args, **kwargs):
        return SimpleNamespace(
            success=True,
            html_truncated=False,
            html_original_bytes=None,
            markdown=SimpleNamespace(
                fit_markdown="context",
                raw_markdown="context",
            ),
        )

    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(api, "_crawler_arun", arun)
    monkeypatch.setattr(
        api,
        "aperform_completion_with_backoff",
        AsyncMock(return_value=completion),
    )
    monkeypatch.setattr(
        llm_broker,
        "resolve_llm",
        lambda *_args, **_kwargs: {
            "provider": "test/provider",
            "api_token": "test-only",
            "temperature": 0.0,
            "base_url": None,
            "extra_args": {
                "timeout": 300,
                "num_retries": 0,
                "reasoning_effort": "low",
                "max_tokens": 4096,
            },
        },
    )
    async def get_crawler(_browser_config):
        return object()

    async def release_crawler(_crawler):
        return None

    monkeypatch.setattr(crawler_pool, "get_crawler", get_crawler)
    monkeypatch.setattr(crawler_pool, "release_crawler", release_crawler)
    monkeypatch.setattr(egress_broker, "enforce_egress", lambda _config: None)

    redis = PermitRedis()
    redis.eval = AsyncMock(side_effect=[1, ConnectionError("Redis connection lost")])

    answer = asyncio.run(
        api.handle_llm_qa(
            "https://example.com",
            "question",
            {
                **load_config(),
                "llm": {
                    "provider": "test/provider",
                    "api_key": "test-only",
                },
            },
            redis=redis,
        )
    )

    assert answer == "answer"
    api.aperform_completion_with_backoff.assert_awaited_once()


@pytest.mark.parametrize("phase", ["scrape", "preprocess"])
def test_html_processing_keeps_loop_responsive_and_holds_cancelled_permit(monkeypatch, phase):
    import crawl4ai.async_webcrawler as crawler_module
    from crawl4ai.content_scraping_strategy import LXMLWebScrapingStrategy

    async def exercise():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()
        calls = []
        strategy = LXMLWebScrapingStrategy()
        owner, name = (
            (strategy, "scrap") if phase == "scrape"
            else (crawler_module, "preprocess_html_for_schema")
        )
        original = getattr(owner, name)

        def controlled(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                loop.call_soon_threadsafe(started.set)
                assert release.wait(2), "HTML processing blocked the event loop"
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, controlled)
        crawler = object.__new__(AsyncWebCrawler)
        crawler.logger = AsyncLogger(verbose=False)
        crawler._content_processing_sem = asyncio.Semaphore(1)
        config = CrawlerRunConfig(scraping_strategy=strategy)

        def process():
            return crawler.aprocess_html(
                "https://example.com", "<html><body><h1>Example</h1></body></html>",
                None, config, None, None, False,
            )

        task = asyncio.create_task(process())
        replacement = None
        try:
            await asyncio.wait_for(started.wait(), timeout=1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            replacement = asyncio.create_task(process())
            await asyncio.sleep(0.05)
            assert len(calls) == 1, "cancelled work released admission before finishing"
        finally:
            release.set()
            if replacement is not None:
                result = await replacement
            else:
                await asyncio.gather(task, return_exceptions=True)
        assert result.success
        assert "Example" in result.cleaned_html
        assert len(calls) == 2

    asyncio.run(exercise())


def test_markdown_generation_does_not_block_the_event_loop():
    class SlowMarkdownGenerator(MarkdownGenerationStrategy):
        def generate_markdown(self, **_kwargs):
            time.sleep(0.2)
            return MarkdownGenerationResult(
                raw_markdown="markdown",
                markdown_with_citations="markdown",
                references_markdown="",
            )

    async def exercise():
        crawler = object.__new__(AsyncWebCrawler)
        crawler.logger = AsyncLogger(verbose=False)
        crawler._content_processing_sem = asyncio.Semaphore(1)
        config = CrawlerRunConfig(markdown_generator=SlowMarkdownGenerator())
        processing = asyncio.create_task(
            crawler.aprocess_html(
                "https://example.com",
                "<html><body><h1>Example</h1></body></html>",
                None,
                config,
                None,
                None,
                False,
            )
        )
        started = time.monotonic()
        await asyncio.sleep(0.05)
        responsive_after = time.monotonic() - started
        result = await processing
        return responsive_after, result

    responsive_after, result = asyncio.run(exercise())

    assert responsive_after < 0.15
    assert result.markdown.raw_markdown == "markdown"


def test_markdown_deadline_keeps_admission_until_worker_completion():
    call_started = []

    class SlowMarkdownGenerator(MarkdownGenerationStrategy):
        def generate_markdown(self, **_kwargs):
            call_started.append(time.monotonic())
            time.sleep(0.2)
            return MarkdownGenerationResult(
                raw_markdown="markdown",
                markdown_with_citations="markdown",
                references_markdown="",
            )

    async def exercise():
        crawler = object.__new__(AsyncWebCrawler)
        crawler.logger = AsyncLogger(verbose=False)
        crawler._content_processing_sem = asyncio.Semaphore(1)
        config = CrawlerRunConfig(markdown_generator=SlowMarkdownGenerator())
        processing = asyncio.create_task(
            crawler.aprocess_html(
                "https://example.com",
                "<html><body><h1>Example</h1></body></html>",
                None,
                config,
                None,
                None,
                False,
            )
        )
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(processing, timeout=0.05)
        timed_out_after = time.monotonic() - started
        replacement = asyncio.create_task(
            crawler.aprocess_html(
                "https://example.org",
                "<html><body><h1>Replacement</h1></body></html>",
                None,
                config,
                None,
                None,
                False,
            )
        )
        await asyncio.sleep(0.05)
        assert len(call_started) == 1
        await replacement
        return timed_out_after

    assert asyncio.run(exercise()) < 0.1
    assert len(call_started) == 2


def test_streaming_uses_server_render_readiness_default(monkeypatch):
    captured = {}

    class FakeCrawler:
        async def arun_many(self, *, config, **_kwargs):
            captured["config"] = config

            async def results():
                if False:
                    yield None

            return results()

    async def get_crawler(_browser_config):
        return FakeCrawler()

    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    monkeypatch.setattr(crawler_pool, "get_crawler", get_crawler)
    monkeypatch.setattr(egress_broker, "enforce_egress", lambda _config: None)

    async def exercise():
        _, results, _, _ = await api.handle_stream_crawl_request(
            ["https://example.com"], {}, {}, load_config(),
        )
        async for _ in results:
            pass
    asyncio.run(exercise())
    assert captured["config"].delay_before_return_html == 1.0
