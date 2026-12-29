from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, TypeAdapter, field_validator
from utils import FilterType


class CrawlRequest(BaseModel):
    urls: list[str] = Field(min_length=1, max_length=100)
    browser_config: dict = Field(default_factory=dict)
    crawler_config: dict = Field(default_factory=dict)
    crawler_configs: list[dict] | None = Field(
        default=None,
        description=(
            "List of per-URL CrawlerRunConfig dicts for arun_many(). "
            "When provided, each config can include a 'url_matcher' pattern "
            "to match against specific URLs. Takes precedence over crawler_config."
        ),
    )
    result_fields: list[str] | None = None
    screenshot_only_payload: bool = Field(
        default=False,
        description=(
            "When true (and screenshot is enabled), skip heavy HTML/markdown/media/links "
            "extraction and omit those fields from serialized crawl results."
        ),
    )
    screenshot_format: Literal["png", "webp"] = Field(
        default="png",
        description="Output image format for captured screenshots ('png' or 'webp').",
    )
    screenshot_quality: int = Field(
        default=85,
        ge=1,
        le=100,
        description="Compression quality (1-100) when screenshot_format is 'webp'.",
    )

    @field_validator("result_fields", mode="before")
    @classmethod
    def validate_result_fields(cls, value):
        # job imports schemas; defer this import until request validation.
        # Its Literal annotation remains the single owner of allowed fields.
        from job import CrawlJobPayload

        return TypeAdapter(
            CrawlJobPayload.model_fields["result_fields"].annotation
        ).validate_python(value)


class HookSpec(BaseModel):
    """A single declarative hook: a fixed action plus schema-validated params.

    Arbitrary Python (the old `code` map) is no longer accepted - it was an
    exec()-based RCE surface. Available actions are enumerated by GET /hooks/info
    and validated server-side by hook_registry.py.
    """
    action: str = Field(..., description="One of the registered hook actions")
    params: dict[str, Any] = Field(default_factory=dict, description="Action parameters")


class HookConfig(BaseModel):
    """Configuration for declarative hooks."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "hooks": [
                    {"action": "block_resources", "params": {"resource_types": ["image", "font"]}},
                    {"action": "scroll_to_bottom", "params": {"max_steps": 10, "delay_ms": 500}},
                ],
            }
        }
    )

    code: Any | None = Field(
        default=None,
        description="REMOVED in 0.9.0: inline hook code is accepted for compatibility but never executed",
    )

    hooks: list[HookSpec] = Field(
        default_factory=list,
        max_length=10,
        description="Declarative hook specs (action + params), max 10",
    )


class CrawlRequestWithHooks(CrawlRequest):
    """Extended crawl request with hooks support"""
    hooks: HookConfig | None = Field(
        default=None,
        description="Optional user-provided hook functions"
    )

class PreviewOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StreamCrawlRequest(CrawlRequestWithHooks):
    picture_stream: PreviewOptions | None = None


class MarkdownRequest(BaseModel):
    """Request body for the /md endpoint."""
    url: str                    = Field(...,  description="Absolute http/https URL to fetch")
    f:   FilterType             = Field(FilterType.FIT, description="Content‑filter strategy: fit, raw, bm25, or llm")
    q:   str | None = Field(None,  description="Query string used by BM25/LLM filters")
    c:   str | None = Field("0",   description="Cache‑bust / revision counter")
    include_capture: bool = Field(True, description="Include HTML and raw Markdown in successful responses")
    provider: str | None = Field(None, description="LLM provider override (e.g., 'anthropic/claude-3-opus')")
    temperature: float | None = Field(None, ge=0.0, le=2.0, description="LLM temperature override (0.0-2.0)")
    oversize_policy: Literal["reject", "truncate"] = Field(
        "reject",
        description="'truncate' keeps the first max_html_bytes of an oversized page and flags it; 'reject' fails it",
    )
    page_timeout_ms: int | None = Field(
        None,
        ge=1000,
        le=60000,
        description="Per-request page navigation timeout in milliseconds",
    )
    # base_url removed: a request-supplied LLM endpoint was a credential-exfil
    # vector. The endpoint is derived server-side from the provider name.


class RawCode(BaseModel):
    code: str

class ArchiveFetchRequest(BaseModel):
    """Request body for /archive/fetch (archive.org hosts only).

    ``binary`` opts into the exact response bytes (``bodyBase64``) for non-text
    media; the default text mode is unchanged.
    """
    url: str
    binary: bool = False

class HTMLRequest(BaseModel):
    url: str
    
class ScreenshotRequest(BaseModel):
    url: str
    screenshot_wait_for: float | None = Field(default=2, ge=0, le=5)
    wait_for_images: bool | None = False
    screenshot_format: Literal["png", "webp"] = Field(
        default="png",
        description="Output image format for the captured screenshot ('png' or 'webp').",
    )
    screenshot_quality: int = Field(
        default=85,
        ge=1,
        le=100,
        description="Compression quality (1-100) when screenshot_format is 'webp'.",
    )
    # Deprecated no-op: results are written only to the server artifact store.
    output_path: str | None = Field(
        default=None,
        deprecated=True,
        description=(
            "REMOVED in 0.9.0 and ignored - no file is written. Results are "
            "stored server-side; fetch via GET /artifacts/{artifact_id}."
        ),
    )


class PDFRequest(BaseModel):
    url: str
    # output_path deprecated no-op (see ScreenshotRequest).
    output_path: str | None = Field(
        default=None,
        deprecated=True,
        description=(
            "REMOVED in 0.9.0 and ignored - no file is written. Results are "
            "stored server-side; fetch via GET /artifacts/{artifact_id}."
        ),
    )


class JSEndpointRequest(BaseModel):
    url: str
    scripts: list[str] = Field(
        ...,
        description="List of separated JavaScript snippets to execute"
    )


class WebhookConfig(BaseModel):
    """Configuration for webhook notifications."""
    webhook_url: HttpUrl
    webhook_data_in_payload: bool = False
    webhook_headers: dict[str, str] | None = None

    @field_validator("webhook_headers")
    @classmethod
    def _validate_headers(cls, v):
        # Reject unsafe outbound headers early (422). Mirrors
        # webhook.sanitize_webhook_headers; kept inline to avoid an import cycle.
        if not v:
            return v
        from webhook import sanitize_webhook_headers
        return sanitize_webhook_headers(v)


class WebhookPayload(BaseModel):
    """Payload sent to webhook endpoints."""
    task_id: str
    task_type: str  # "crawl", "llm_extraction", etc.
    status: str  # "completed" or "failed"
    timestamp: str  # ISO 8601 format
    urls: list[str]
    error: str | None = None
    data: dict | None = None  # Included only if webhook_data_in_payload=True
