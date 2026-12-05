from urllib.parse import quote

import pytest
from aiohttp import encode_basic_auth
from yarl import URL

from crawl4ai.async_configs import ProxyConfig
from crawl4ai.async_crawler_strategy import AsyncHTTPCrawlerStrategy


@pytest.mark.parametrize("password", ["plainpass", "p@ss", "p#ss", "pa/ss", "p?ss", "p%41ss"])
def test_proxy_url_roundtrips_credentials(password):
    strategy = AsyncHTTPCrawlerStrategy()
    config = ProxyConfig(server="http://host:8080", username="us:er", password=password)
    url = URL(strategy._format_proxy_url(config))
    assert url.host == "host"
    assert url.port == 8080
    assert url.user == "us:er"
    assert url.password == password


@pytest.mark.parametrize("password", ["p@ss", "p%41ss", "pa/ss", "p#ss"])
def test_url_form_proxy_sends_same_basic_auth_as_raw_credentials(password):
    """A proxy URL carries percent-encoded userinfo; the Proxy-Authorization it yields must
    match the credentials typed raw, not an encoding of the encoding."""
    strategy = AsyncHTTPCrawlerStrategy()
    encoded = quote(password, safe="")
    from_url = ProxyConfig.from_string(f"http://user:{encoded}@proxy.example:8080")
    raw = ProxyConfig(server="http://proxy.example:8080", username="user", password=password)

    def sent_header(config):
        url = URL(strategy._format_proxy_url(config))
        return encode_basic_auth(url.user, url.password)

    assert sent_header(from_url) == encode_basic_auth("user", password)
    assert sent_header(raw) == encode_basic_auth("user", password)


def test_colon_form_proxy_credentials_are_not_decoded():
    config = ProxyConfig.from_string("proxy.example:8080:user:p%40ss")
    assert (config.username, config.password) == ("user", "p%40ss")
