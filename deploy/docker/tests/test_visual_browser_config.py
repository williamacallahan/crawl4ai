"""Behavioral and unit contract for crawl4ai visual vs default BrowserConfig."""

from types import SimpleNamespace


def test_visual_browser_config_enables_visual_rendering_without_mutating_defaults(
    monkeypatch,
    server_module,
):
    import egress_broker

    calls = []
    monkeypatch.setattr(egress_broker, "enforce_egress", lambda bc: calls.append(bc))
    kwargs_cfg = {"headless": True, "text_mode": True}
    monkeypatch.setitem(server_module.config["crawler"]["browser"], "kwargs", kwargs_cfg)
    monkeypatch.setattr(
        server_module,
        "get_browser_extra_args",
        lambda _cfg: ["--no-sandbox", "--disable-software-rasterizer", "--disable-gpu"],
    )

    visual_bc = server_module.get_visual_browser_config()
    assert server_module.config["crawler"]["browser"]["kwargs"]["text_mode"] is True

    default_bc = server_module.get_default_browser_config()
    assert default_bc.text_mode is True
    assert "--disable-software-rasterizer" in default_bc.extra_args

    assert visual_bc.text_mode is False
    assert "--disable-software-rasterizer" not in visual_bc.extra_args
    assert visual_bc.extra_args == ["--no-sandbox", "--disable-gpu"]
    assert visual_bc.headless is True
    assert calls == [visual_bc, default_bc]


def test_screenshot_and_pdf_route_visual_config_while_execute_js_keeps_default(
    monkeypatch,
    server_module,
    stock_client,
):
    captured = []

    async def fake_get_crawler(browser_config):
        captured.append((browser_config.text_mode, list(browser_config.extra_args)))
        return object()

    async def fake_release_crawler(_crawler):
        return None

    async def fake_arun(_crawler, _url, _cfg):
        return [
            SimpleNamespace(
                success=True,
                screenshot="iVBORw0KGgo=",
                pdf=b"%PDF-1.4",
                model_dump=lambda: {"success": True, "url": "https://example.com/"},
            )
        ]

    async def validate_scheme(_url, check_destination=False):
        return None

    monkeypatch.setattr(server_module, "get_crawler", fake_get_crawler)
    monkeypatch.setattr(server_module, "release_crawler", fake_release_crawler)
    monkeypatch.setattr(server_module, "_arun_before_deadline", fake_arun)
    monkeypatch.setattr(server_module, "_raise_for_crawl_failure", lambda _r: None)
    monkeypatch.setattr(
        server_module,
        "_store_artifact",
        lambda *_args, **_kwargs: {"artifact_id": "a1", "url": "/artifacts/a1"},
    )
    monkeypatch.setattr(server_module, "validate_webhook_url", lambda _u: None)
    monkeypatch.setattr(server_module, "validate_url_scheme", validate_scheme)
    monkeypatch.setattr(server_module, "EXECUTE_JS_ENABLED", True)
    monkeypatch.setitem(
        server_module.config["crawler"]["browser"],
        "kwargs",
        {"headless": True, "text_mode": True},
    )
    monkeypatch.setattr(
        server_module,
        "get_browser_extra_args",
        lambda _cfg: ["--no-sandbox", "--disable-software-rasterizer"],
    )

    from auth import create_access_token

    headers = {"Authorization": f"Bearer {create_access_token({'sub': 'test@example.com'}, scope='data')}"}
    screenshot_resp = stock_client.post("/screenshot", json={"url": "https://example.com/"}, headers=headers)
    pdf_resp = stock_client.post("/pdf", json={"url": "https://example.com/"}, headers=headers)
    js_resp = stock_client.post("/execute_js", json={"url": "https://example.com/", "scripts": ["1"]}, headers=headers)

    assert screenshot_resp.status_code == 200
    assert pdf_resp.status_code == 200
    assert js_resp.status_code == 200
    assert captured == [
        (False, ["--no-sandbox"]),
        (False, ["--no-sandbox"]),
        (True, ["--no-sandbox", "--disable-software-rasterizer"]),
    ]
