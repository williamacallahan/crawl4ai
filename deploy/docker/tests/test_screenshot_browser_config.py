"""Boundary tests ensuring /screenshot renders images/fonts/JS (text_mode=False)."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml
from starlette.requests import Request

from crawl4ai.async_configs import BrowserConfig
from crawl4ai.browser_manager import BrowserManager, ManagedBrowser


DOCKER_DIR = Path(__file__).resolve().parents[1]


def test_shipped_config_keeps_default_text_mode_and_disables_it_for_screenshots():
    shipped = yaml.safe_load((DOCKER_DIR / "config.yml").read_text())
    browser_cfg = shipped["crawler"]["browser"]
    assert browser_cfg["kwargs"]["text_mode"] is True
    assert browser_cfg["screenshot_kwargs"]["text_mode"] is False
    assert shipped["crawler"]["pool"]["watchdog"]["renderer_crash_limit"] == 2


def test_screenshot_browser_config_enables_rendering_while_keeping_egress(
    server_module,
):
    default_cfg = server_module.get_default_browser_config()
    shot_cfg = server_module.get_screenshot_browser_config()

    assert default_cfg.text_mode is True
    assert shot_cfg.text_mode is False
    assert shot_cfg.avoid_ads is True
    assert shot_cfg.viewport_width == 1440
    assert shot_cfg.viewport_height == 900
    assert shot_cfg.proxy_config == default_cfg.proxy_config
    assert shot_cfg.ignore_https_errors is False

    shot_flags = BrowserManager(browser_config=shot_cfg)._build_browser_args()["args"]
    managed_flags = ManagedBrowser.build_browser_flags(shot_cfg)
    for flags in (shot_flags, managed_flags):
        assert "--disable-javascript" not in flags
        assert "--disable-images" not in flags
        assert "--disable-remote-fonts" not in flags
        assert "--blink-settings=imagesEnabled=false" not in flags

    default_flags = BrowserManager(browser_config=default_cfg)._build_browser_args()[
        "args"
    ]
    assert "--blink-settings=imagesEnabled=false" in default_flags
    assert "--disable-javascript" in default_flags


@pytest.mark.asyncio
async def test_generate_screenshot_endpoint_uses_non_text_mode_browser(
    server_module, monkeypatch, tmp_path
):
    from schemas import ScreenshotRequest

    seen_configs: list[BrowserConfig] = []
    fake_result = SimpleNamespace(
        success=True,
        screenshot="cG5n",
        error_message=None,
        status_code=200,
    )
    fake_crawler = SimpleNamespace(arun=AsyncMock(return_value=[fake_result]))
    released: list[object] = []

    async def fake_validate(_url):
        return None

    async def fake_get_crawler(cfg):
        seen_configs.append(cfg)
        return fake_crawler

    async def fake_release_crawler(crawler):
        released.append(crawler)

    monkeypatch.setattr(server_module, "validate_url_scheme", fake_validate)
    monkeypatch.setattr(server_module, "get_crawler", fake_get_crawler)
    monkeypatch.setattr(server_module, "release_crawler", fake_release_crawler)
    monkeypatch.setattr(
        server_module,
        "_store_artifact",
        lambda fmt, raw: {"artifact_id": "shot-1", "url": f"/artifacts/shot-1.{fmt}"},
    )
    monkeypatch.setitem(
        server_module.config["crawler"]["browser"]["kwargs"], "text_mode", True
    )

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/screenshot",
        "headers": [],
    }
    request = Request(scope)
    body = ScreenshotRequest(url="https://example.com/")
    response = await server_module.generate_screenshot(request, body, _td={})

    assert response["success"] is True
    assert len(seen_configs) == 1
    assert seen_configs[0].text_mode is False
    assert released == [fake_crawler]
