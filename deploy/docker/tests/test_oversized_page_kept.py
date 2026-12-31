"""A page over the result budget only because of pasted-in files is stored, not lost."""

import base64
import os

import pytest

from utils import (
    MAX_SERIALIZED_RESULT_BYTES,
    ResultEncoding,
    decode_task_result,
    encode_page_result,
    encode_task_result,
    omit_inline_payloads,
)


def test_every_copy_of_a_pasted_in_file_goes_and_the_page_stays():
    picture = base64.b64encode(os.urandom(5 * 1024 * 1024)).decode("ascii")
    icon = "data:image/svg+xml;base64," + base64.b64encode(b"<svg/>").decode("ascii")

    def page(payload):
        return {
            "html": f'<img src="{icon}"><img src="data:image/png;base64,{payload}"><p>Our team</p>',
            "markdown": {"raw_markdown": f"![](data:image/png;base64,{payload}) Our team"},
            "links": {"external": [{"href": f"data:font/woff2;charset=utf-8;base64,{payload}", "text": "Font"}]},
            "status_code": 200,
        }

    encoded, trimmed = encode_page_result({"success": True, "results": [page(picture)]})
    assert trimmed is not None and trimmed.dimension == "serialized_bytes"
    stored = decode_task_result({"result": encoded, "result_encoding": "zlib"}, "task")
    assert stored == {"success": True, "results": [page("")]}


@pytest.mark.parametrize("header", ["data:image/png;base64,", "DATA:Image/PNG;BASE64,", "data:;base64,"])
def test_one_pasted_in_file_over_only_the_stored_limit_is_left_out(header):
    picture = base64.b64encode(os.urandom(5 * 1024 * 1024)).decode("ascii")
    assert len(picture) < MAX_SERIALIZED_RESULT_BYTES
    encoded, trimmed = encode_page_result({"html": f'<img src="{header}{picture}">Our team'})
    assert trimmed is not None and trimmed.dimension == "stored_bytes"
    assert decode_task_result({"result": encoded, "result_encoding": "zlib"}, "task") == {
        "html": f'<img src="{header}">Our team'
    }


def test_page_within_budget_keeps_its_pasted_in_files():
    page = {"html": f'<img src="data:image/png;base64,{"A" * 100_000}">'}
    assert encode_page_result(page) == (encode_task_result(page, ResultEncoding.ZLIB), None)


@pytest.mark.parametrize("text", [
    f"https://example.org/metadata:image/png;base64,{'A' * 5000}/report",
    f"data:image/png;base64,{'A' * 4000}%22%3E%3Cp%3EOur%20team{'A' * 4000}",
])
def test_text_that_only_resembles_a_pasted_in_file_is_untouched(text):
    assert omit_inline_payloads(text) == text
