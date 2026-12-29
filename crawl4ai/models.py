from pydantic import BaseModel, HttpUrl, PrivateAttr, Field, ConfigDict, BeforeValidator, model_serializer
from typing import Annotated, Literal
from typing import List, Dict, Optional, Callable, Awaitable, Union, Any
from typing import AsyncGenerator
from typing import Generic, TypeVar
from enum import Enum
from dataclasses import dataclass
from .ssl_certificate import SSLCertificate
from datetime import datetime


###############################
# Dispatcher Models
###############################
@dataclass
class DomainState:
    last_request_time: float = 0
    current_delay: float = 0
    fail_count: int = 0


@dataclass
class CrawlerTaskResult:
    task_id: str
    url: str
    result: "CrawlResult"
    memory_usage: float
    peak_memory: float
    start_time: Union[datetime, float]
    end_time: Union[datetime, float]
    error_message: str = ""
    retry_count: int = 0
    wait_time: float = 0.0
    
    @property
    def success(self) -> bool:
        return self.result.success

class CrawlStatus(Enum):
    QUEUED = "QUEUED"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"

class DisplayMode(Enum):
    DETAILED = "DETAILED"
    AGGREGATED = "AGGREGATED"


###############################
# Crawler Models
###############################
@dataclass
class TokenUsage:
    completion_tokens: int = 0
    prompt_tokens: int = 0
    total_tokens: int = 0
    completion_tokens_details: Optional[dict] = None
    prompt_tokens_details: Optional[dict] = None

class UrlModel(BaseModel):
    url: HttpUrl
    forced: bool = False



@dataclass
class TraversalStats:
    """Statistics for the traversal process"""

    start_time: datetime = datetime.now()
    urls_processed: int = 0
    urls_failed: int = 0
    urls_skipped: int = 0
    total_depth_reached: int = 0
    current_depth: int = 0

class DispatchResult(BaseModel):
    task_id: str
    memory_usage: float
    peak_memory: float
    start_time: Union[datetime, float]
    end_time: Union[datetime, float]
    error_message: str = ""

class MarkdownGenerationResult(BaseModel):
    raw_markdown: str
    markdown_with_citations: str
    references_markdown: str
    fit_markdown: Optional[str] = None
    fit_html: Optional[str] = None
    _generation_failed: bool = PrivateAttr(default=False)

    def __str__(self):
        return self.raw_markdown
    
class QuoteLocation(BaseModel):
    status: Literal['found', 'outside', 'missing', 'ambiguous', 'unavailable']
    rects: list[tuple[int, int, int, int]] = Field(default_factory=list)


class CrawlResult(BaseModel):
    url: str
    html: str
    fit_html: Optional[str] = None
    success: bool
    cleaned_html: Optional[str] = None
    # The keys a scraped page gets (arun moves media's "tables" to .tables), so
    # a result built without them -- robots.txt refusal, a failed fetch --
    # keeps the shape.
    media: Dict[str, List[Dict]] = Field(
        default_factory=lambda: {"images": [], "videos": [], "audios": []}
    )
    links: Dict[str, List[Dict]] = Field(
        default_factory=lambda: {"internal": [], "external": []}
    )
    downloaded_files: Optional[List[str]] = None
    js_execution_result: Optional[Dict[str, Any]] = None
    screenshot: Optional[str] = None
    pixel_width: int | None = None
    quotes: list[QuoteLocation] | None = None
    pdf: Optional[bytes] = None
    mhtml: Optional[str] = None
    _markdown: Optional[MarkdownGenerationResult] = PrivateAttr(default=None)
    _processing_failed: bool = PrivateAttr(default=False)
    extracted_content: Optional[str] = None
    metadata: Optional[dict] = None
    error_message: Optional[str] = None
    session_id: Optional[str] = None
    response_headers: Optional[dict] = None
    status_code: Optional[int] = None
    ssl_certificate: Optional[SSLCertificate] = None
    dispatch_result: Optional[DispatchResult] = None
    redirected_url: Optional[str] = None
    redirected_status_code: Optional[int] = None
    network_requests: Optional[List[Dict[str, Any]]] = None
    console_messages: Optional[List[Dict[str, Any]]] = None
    tables: List[Dict] = Field(default_factory=list)  # NEW – [{headers,rows,caption,summary}]
    # Cache validation metadata (Smart Cache)
    head_fingerprint: Optional[str] = None
    cached_at: Optional[float] = None
    cache_status: Optional[str] = None  # "hit", "hit_validated", "hit_fallback", "miss"
    # Request-local capture metadata. Only /md publishes it; the general
    # result serializer is also used for queued jobs during rolling upgrades.
    html_original_bytes: Optional[int] = Field(default=None, exclude=True)
    # Request-local renderer crash telemetry; excluded from client/Redis serialization.
    renderer_crash_telemetry: Optional[Dict[str, Any]] = Field(default=None, exclude=True)
    # Request-local failure hop/phase telemetry; excluded from client/Redis serialization.
    failure_telemetry: Optional[Dict[str, Any]] = Field(default=None, exclude=True)
    robots_policy_refused: bool = Field(default=False, exclude=True)
    # Anti-bot retry/proxy usage stats
    crawl_stats: Optional[Dict[str, Any]] = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

# NOTE: The StringCompatibleMarkdown class, custom __init__ method, property getters/setters,
# and model_dump override all exist to support a smooth transition from markdown as a string
# to markdown as a MarkdownGenerationResult object, while maintaining backward compatibility.
# 
# This allows code that expects markdown to be a string to continue working, while also
# providing access to the full MarkdownGenerationResult object's properties.
# 
# The markdown_v2 property is deprecated and raises an error directing users to use markdown.
# 
# When backward compatibility is no longer needed in future versions, this entire mechanism
# can be simplified to a standard field with no custom accessors or serialization logic.
    
    def __init__(self, **data):
        markdown_result = data.pop('markdown', None)
        super().__init__(**data)
        if markdown_result is not None:
            self._markdown = (
                MarkdownGenerationResult(**markdown_result)
                if isinstance(markdown_result, dict)
                else markdown_result
            )
    
    @property
    def html_truncated(self) -> bool:
        return self.html_original_bytes is not None

    @property
    def markdown(self):
        """
        Property that returns a StringCompatibleMarkdown object that behaves like
        a string but also provides access to MarkdownGenerationResult attributes.
        
        This approach allows backward compatibility with code that expects 'markdown'
        to be a string, while providing access to the full MarkdownGenerationResult.
        """
        if self._markdown is None:
            return None
        return StringCompatibleMarkdown(self._markdown)
    
    @markdown.setter
    def markdown(self, value):
        """
        Setter for the markdown property.
        """
        self._markdown = value

    def get_markdown_generation_result(self) -> Optional["MarkdownGenerationResult"]:
        """
        Return the underlying MarkdownGenerationResult without the
        StringCompatibleMarkdown wrapper.

        The ``markdown`` property always returns a StringCompatibleMarkdown
        wrapper whose string value is only ``raw_markdown``. Callers that need
        to serialize the *full* object — e.g. cache writes in
        ``AsyncDatabaseManager.acache_url``, which must persist
        ``markdown_with_citations`` / ``references_markdown`` / ``fit_markdown``
        / ``fit_html`` and not just ``raw_markdown`` — should use this accessor
        instead of reaching into the ``_markdown`` ``PrivateAttr`` directly.
        Returns ``None`` when markdown was never set.
        """
        return self._markdown

    @property
    def markdown_v2(self):
        """
        Deprecated property that raises an AttributeError when accessed.

        This property exists to inform users that 'markdown_v2' has been
        deprecated and they should use 'markdown' instead.
        """
        raise AttributeError(
            "The 'markdown_v2' attribute is deprecated and has been removed. "
            """Please use 'markdown' instead, which now returns a MarkdownGenerationResult, with
            following properties:
            - raw_markdown: The raw markdown string
            - markdown_with_citations: The markdown string with citations
            - references_markdown: The markdown string with references
            - fit_markdown: The markdown string with fit text
            """
        )
    
    @property
    def fit_markdown(self):
        """
        Deprecated property that raises an AttributeError when accessed.
        """
        raise AttributeError(
            "The 'fit_markdown' attribute is deprecated and has been removed. "
            "Please use 'markdown.fit_markdown' instead."
        )

    @model_serializer(mode="wrap")
    def _serialize_markdown(self, handler, info):
        """
        Inject the ``_markdown`` private attribute into the serialized output as
        the ``markdown`` key, inside the core schema so it applies consistently
        to both ``model_dump()`` and ``model_dump_json()`` (Pydantic v2's
        ``model_dump_json()`` dispatches via the core-schema serializer and does
        NOT call ``model_dump()``, so a Python-level ``model_dump`` override is
        invisible to JSON serialization).

        This replaces the previous ``model_dump`` override, which operated
        outside the core schema with no access to the serializer's
        ``include``/``exclude``/``mode`` context — so ``model_dump(exclude=...)``
        ignored the caller's ``exclude`` for the injected ``markdown`` key, and
        ``model_dump_json()`` dropped ``markdown`` entirely.

        Future developers: When the ``_markdown``/property shim is retired and
        ``markdown`` becomes a standard field, this whole method can be removed;
        pydantic will then serialize ``markdown`` through the normal field path
        for both surfaces.
        """
        result = handler(self)
        if self.quotes is None:
            result.pop("quotes", None)
            result.pop("pixel_width", None)
        if self._markdown is not None:
            def _nested(spec, key):
                # Forward the sub-field spec only when the value is a dict
                # (nested form: {'markdown': {'fit_markdown'}}). The set-valued
                # flat form ({'markdown'}) means whole-field control and there
                # is nothing to forward to the inner model_dump.
                if spec is None or not isinstance(spec, dict) or key not in spec:
                    return None
                value = spec[key]
                return value if isinstance(value, (dict, set)) else None

            def _whole(spec, key):
                # True only when the spec names the whole field (set form).
                # A dict form ('markdown' in spec with a dict value) means
                # nested sub-field selection, NOT whole-field suppression.
                if spec is None:
                    return False
                if isinstance(spec, set):
                    return key in spec
                if key not in spec:
                    return False
                value = spec[key]
                return value is Ellipsis or value is True

            excluded = _whole(info.exclude, "markdown")
            included = info.include is None or "markdown" in info.include
            if included and not excluded:
                result["markdown"] = self._markdown.model_dump(
                    mode="json" if info.mode_is_json() else "python",
                    include=_nested(info.include, "markdown"),
                    exclude=_nested(info.exclude, "markdown"),
                    exclude_none=info.exclude_none,
                    exclude_defaults=info.exclude_defaults,
                    exclude_unset=info.exclude_unset,
                    by_alias=info.by_alias,
                    round_trip=info.round_trip,
                )
        return result

class StringCompatibleMarkdown(str):
    """A string subclass that also provides access to MarkdownGenerationResult attributes"""
    def __new__(cls, markdown_result):
        return super().__new__(cls, markdown_result.raw_markdown)
    
    def __init__(self, markdown_result):
        self._markdown_result = markdown_result
    
    def __getattr__(self, name):
        return getattr(self._markdown_result, name)

CrawlResultT = TypeVar('CrawlResultT', bound=CrawlResult)

class CrawlResultContainer(Generic[CrawlResultT]):
    def __init__(self, results: Union[CrawlResultT, List[CrawlResultT]]):
        # Normalize to a list
        if isinstance(results, list):
            self._results = results
        else:
            self._results = [results]

    def __iter__(self):
        return iter(self._results)

    async def __aiter__(self):
        for item in self._results:
            yield item

    def __getitem__(self, index):
        return self._results[index]

    def __len__(self):
        return len(self._results)

    def __getattr__(self, attr):
        # Delegate attribute access to the first element.
        if self._results:
            return getattr(self._results[0], attr)
        raise AttributeError(f"{self.__class__.__name__} object has no attribute '{attr}'")

    def __repr__(self):
        return f"{self.__class__.__name__}({self._results!r})"

RunManyReturn = Union[
    CrawlResultContainer[CrawlResultT],
    AsyncGenerator[CrawlResultT, None]
]


# END of backward compatibility code for markdown/markdown_v2.
# When removing this code in the future, make sure to:
# 1. Replace the private attribute and property with a standard field
# 2. Update any serialization logic that might depend on the current behavior

class AsyncCrawlResponse(BaseModel):
    html: str
    response_headers: Dict[str, str]
    js_execution_result: Optional[Dict[str, Any]] = None
    status_code: int
    screenshot: Optional[str] = None
    quotes: list[QuoteLocation] | None = Field(default=None, exclude=True)
    pdf_data: Optional[bytes] = None
    mhtml_data: Optional[str] = None
    get_delayed_content: Optional[Callable[[Optional[float]], Awaitable[str]]] = None
    downloaded_files: Optional[List[str]] = None
    placeholder_html: bool = False # True if html is a stand-in for the content, actual content is produced by the scraping strategy (eg. using PDFCrawlerStrategy)
    ssl_certificate: Optional[SSLCertificate] = None
    redirected_url: Optional[str] = None
    redirected_status_code: Optional[int] = None
    network_requests: Optional[List[Dict[str, Any]]] = None
    console_messages: Optional[List[Dict[str, Any]]] = None
    failure_telemetry: Optional[Dict[str, Any]] = Field(default=None, exclude=True)

    model_config = ConfigDict(arbitrary_types_allowed=True)

###############################
# Scraping Models
###############################
def _coerce_int(v):
    """Coerce to int or return None for non-numeric values like '100%' or 'auto'."""
    if v is None:
        return None
    try:
        return int(v)
    except (ValueError, TypeError):
        return None

class MediaItem(BaseModel):
    src: Optional[str] = ""
    data: Optional[str] = ""
    alt: Optional[str] = ""
    desc: Optional[str] = ""
    score: Optional[int] = 0
    type: str = "image"
    group_id: Optional[int] = 0
    format: Optional[str] = None
    width: Annotated[Optional[int], BeforeValidator(_coerce_int)] = None


class Link(BaseModel):
    href: Optional[str] = ""
    text: Optional[str] = ""
    title: Optional[str] = ""
    base_domain: Optional[str] = ""
    head_data: Optional[Dict[str, Any]] = None  # Head metadata extracted from link target
    head_extraction_status: Optional[str] = None  # "success", "failed", "skipped"
    head_extraction_error: Optional[str] = None  # Error message if extraction failed
    intrinsic_score: Optional[float] = None  # Quality score based on URL structure, text, and context
    contextual_score: Optional[float] = None  # BM25 relevance score based on query and head content
    total_score: Optional[float] = None  # Combined score from intrinsic and contextual scores


class Media(BaseModel):
    images: List[MediaItem] = []
    videos: List[
        MediaItem
    ] = []  # Using MediaItem model for now, can be extended with Video model if needed
    audios: List[
        MediaItem
    ] = []  # Using MediaItem model for now, can be extended with Audio model if needed
    tables: List[Dict] = []  # Table data extracted from HTML tables


class Links(BaseModel):
    internal: List[Link] = []
    external: List[Link] = []


class ScrapingResult(BaseModel):
    cleaned_html: str
    success: bool
    media: Media = Media()
    links: Links = Links()
    metadata: Dict[str, Any] = {}
