import pytest

from crawl4ai.html_prefix import closed_prefix_length


@pytest.mark.parametrize(
    ("prefix", "kept"),
    [
        ("<p>" + "word " * 10 + "mid-sentence", "<p>" + "word " * 10 + "mid-sentence"),
        ("<p>kept</p><p cla", "<p>kept</p>"),
        ('<p>kept</p><a href="https://x/y', "<p>kept</p>"),
        ('<p>kept</p><a href="a>b" cla', "<p>kept</p>"),
        ("<p>kept</p><!-- unfinished comment", "<p>kept</p>"),
        ("<p>kept</p><![CDATA[ raw", "<p>kept</p>"),
        ("<p>kept</p><script>var tag = '<b>';", "<p>kept</p>"),
        ("<p>kept</p><style>p { color: red", "<p>kept</p>"),
        ("<p>kept</p><script>x</script><p>after", "<p>kept</p><script>x</script><p>after"),
        ("<p>a < b and </ c", "<p>a < b and </ c"),
    ],
)
def test_prefix_ends_outside_any_open_construct(prefix, kept):
    assert prefix[:closed_prefix_length(prefix)] == kept
