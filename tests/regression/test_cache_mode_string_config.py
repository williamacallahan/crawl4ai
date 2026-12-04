"""A cache_mode string is converted, and an invalid one from an untrusted request is a 400 (upstream ae4a9b60)."""
import pytest

from crawl4ai import CacheMode, CrawlerRunConfig
from crawl4ai.async_configs import Provenance, UntrustedConfigError


def _load(cache_mode):
    return CrawlerRunConfig.load(
        {"type": "CrawlerRunConfig", "params": {"cache_mode": cache_mode}},
        provenance=Provenance.UNTRUSTED,
    )


def test_cache_mode_string_is_converted_to_the_enum():
    assert _load("Enabled").cache_mode is CacheMode.ENABLED


def test_invalid_cache_mode_is_refused_as_untrusted_config_error():
    with pytest.raises(UntrustedConfigError, match="cache_mode"):
        _load("nope")
