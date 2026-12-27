import asyncio

import pytest
from bs4 import BeautifulSoup

from crawl4ai import AsyncWebCrawler, CrawlerRunConfig
from crawl4ai.content_filter_strategy import PruningContentFilter
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator

PAGE = """<html><body><main>
<h1>Quarterly report</h1>
<p>Revenue grew in every region, with <a href="/emea">EMEA</a> leading the group.</p>
<div class="nav"><section class="keep"><p>Kept text</p></section><p>Sibling</p></div>
<div class="sidebar"><a href="/a">a</a><a href="/b">b</a></div>
<div><p>Malformed café <b>words<a href='/'>one</p><p>last</div>
</main></body></html>"""


class ExactPruningFilter(PruningContentFilter):
    """A subclass is never scored by the shortcut, so it is the full scorer."""


@pytest.mark.parametrize("threshold", [0.0, 0.3, 0.48, 0.7, 1.0])
@pytest.mark.parametrize("threshold_type", ["fixed", "dynamic"])
@pytest.mark.parametrize("minimum", [None, 3])
def test_pruning_keeps_the_same_blocks_as_the_full_scorer(threshold, threshold_type, minimum):
    options = dict(threshold=threshold, threshold_type=threshold_type,
                   min_word_threshold=minimum, preserve_classes=["keep"])

    assert (PruningContentFilter(**options).filter_content(PAGE)
            == ExactPruningFilter(**options).filter_content(PAGE))


def test_a_node_exactly_at_the_threshold_is_kept_and_just_above_it_is_removed():
    html = "<p>Threshold tie with enough text to retain.</p>"
    body = BeautifulSoup(html, "lxml").body
    scorer = PruningContentFilter()

    def exact(node):
        text = len(node.get_text(strip=True))
        tag = len(node.encode_contents().decode("utf-8"))
        metrics = {"node": node, "tag_name": node.name, "text_len": text,
                   "tag_len": tag, "link_text_len": 0}
        return scorer._compute_composite_score(metrics, text, tag, 0)

    lowest = min(exact(body), exact(body.p))

    assert "Threshold tie" in "".join(PruningContentFilter(threshold=lowest).filter_content(html))
    assert PruningContentFilter(threshold=max(exact(body), exact(body.p)) + 1e-9).filter_content(html) == []


def test_a_scorer_patched_onto_the_class_still_sees_the_real_markup_length(monkeypatch):
    monkeypatch.setattr(
        PruningContentFilter, "_compute_composite_score",
        lambda self, metrics, text_len, tag_len, link_text_len, min_word_threshold=None: 1.0 / (1 + tag_len),
    )

    assert PruningContentFilter(threshold=0.48).filter_content("<p>x</p>") == []


def _process(content_source="cleaned_html", **options):
    generator = DefaultMarkdownGenerator(
        content_source=content_source, content_filter=PruningContentFilter())
    return asyncio.run(AsyncWebCrawler().aprocess_html(
        url="https://example.com/", html=PAGE, extracted_content=None,
        config=CrawlerRunConfig(markdown_generator=generator),
        screenshot_data=None, pdf_data=None, verbose=False, **options,
    ))


def test_leaving_out_schema_html_changes_nothing_else():
    full, without = _process(), _process(include_schema_html=False)

    assert full.fit_html and without.fit_html is None
    assert (without.get_markdown_generation_result().model_dump()
            == full.get_markdown_generation_result().model_dump())
    assert "/emea" in without.get_markdown_generation_result().references_markdown
    assert without.links == full.links


def test_markdown_generated_from_schema_html_still_gets_it():
    assert _process("fit_html", include_schema_html=False).fit_html == _process("fit_html").fit_html
