import pytest

from crawl4ai.html_prefix import bounded_prefix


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
        ("<p>ok</p><script>x</script", "<p>ok</p>"),
        ("<p>ok</p><script>x</script-example>y", "<p>ok</p>"),
        ('<p>ok</p><script type="text/plain"><!--<script></script>', '<p>ok</p>'),
        ('<script><!--<script></script> more</script>tail', '<script><!--<script></script> more</script>tail'),
        ('<script><!--<SCRIPT >x-->y</script>tail', '<script><!--<SCRIPT >x-->y</script>tail'),
        ("<p>ok</p><script/>x", "<p>ok</p>"),
        ("<p>ok</p><plaintext>x</plaintext>tail", "<p>ok</p>"),
        ("<p>ok</p><xmp>some text", "<p>ok</p>"),
        ("<p>ok&#65", "<p>ok"),
        ("<p>ok&#x1f6", "<p>ok"),
        ("<p>&amp; text &am", "<p>&amp; text "),
        ("<p>ok<", "<p>ok"),
        ("<p>a < b and </ c", "<p>a < b and </ c"),
    ],
)
def test_prefix_ends_outside_any_open_construct(prefix, kept):
    assert bounded_prefix(prefix + "more", len(prefix)) == (kept, len(prefix) + 4)
