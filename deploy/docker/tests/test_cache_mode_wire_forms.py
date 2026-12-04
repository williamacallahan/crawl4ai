"""An unknown cache_mode is a 400 on every crawl route, in both wire forms (upstream ae4a9b60)."""

import pytest
from auth import create_access_token

WIRE_FORMS = {
    "scalar": "nope",
    "typed-envelope": {"type": "CacheMode", "params": "nope"},
}


def _bearer() -> dict:
    return {"Authorization": f"Bearer {create_access_token({'sub': 'test@example.com'})}"}


@pytest.mark.parametrize("endpoint", ["/crawl", "/crawl/stream", "/crawl/job"])
@pytest.mark.parametrize("cache_mode", WIRE_FORMS.values(), ids=WIRE_FORMS.keys())
def test_unknown_cache_mode_is_a_client_error(stock_client, monkeypatch, endpoint, cache_mode):
    import api

    monkeypatch.setattr(api, "validate_url_destination", lambda _url: None)
    response = stock_client.post(
        endpoint,
        json={"urls": ["https://example.com"], "crawler_config": {"cache_mode": cache_mode}},
        headers=_bearer(),
    )
    assert response.status_code == 400, f"{endpoint}: {response.status_code} {response.text}"
