import pytest

import rollout_policy
import rollout_http
import rollout_tasks
from conftest import REVISION, health


def yaml_dump(value):
    import yaml

    return yaml.safe_dump(value)


def route(
    custom_definition=False,
    custom_reference=False,
    wrong_url=False,
    wrong_router=False,
):
    transport = {"serversTransport": "custom"} if custom_reference else {}
    config = {
        "http": {
            "routers": {
                "one": {
                    "rule": "Host(`crawler.example`)",
                    "service": "missing@internal" if wrong_router else "one",
                },
                "two": {
                    "rule": "Host(`crawler-alt.example`)",
                    "service": "two",
                },
            },
            "services": {
                key: {
                    "loadBalancer": {
                        "servers": [
                            {
                                "url": (
                                    "http://wrong:11235"
                                    if wrong_url
                                    else "http://crawl4ai:11235"
                                )
                            }
                        ],
                        **transport,
                    }
                }
                for key in ("one", "two")
            },
        }
    }
    if custom_definition:
        config["http"]["serversTransports"] = {"custom": {}}
    return yaml_dump(config)


@pytest.mark.parametrize(
    ("custom_definition", "custom_reference", "wrong_url", "wrong_router"),
    [
        (True, False, False, False),
        (False, True, False, False),
        (False, False, True, False),
        (False, False, False, True),
    ],
)
def test_route_rejects_non_stock_routing(
    monkeypatch, custom_definition, custom_reference, wrong_url, wrong_router
):
    monkeypatch.setattr(
        rollout_http,
        "_request_json",
        lambda *_args: route(
            custom_definition, custom_reference, wrong_url, wrong_router
        ),
    )
    with pytest.raises(ValueError):
        rollout_tasks.verify_route("https://dokploy", "key", "app", "crawl4ai")


def test_route_accepts_stock_dokploy_file(monkeypatch):
    monkeypatch.setattr(rollout_http, "_request_json", lambda *_args: route())
    rollout_tasks.verify_route("https://dokploy", "key", "app", "crawl4ai")


def test_public_proof_observes_every_authoritative_instance_in_any_order(monkeypatch):
    instances = ["one", "two", "three"]
    responses = {
        rollout_policy.health_urls()[0]: iter(["three", "one", "two"]),
        rollout_policy.health_urls()[1]: iter(["two", "three", "one"]),
    }

    def request(url, *_args):
        route_url = next(route for route in rollout_policy.health_urls() if url.startswith(route))
        return health(next(responses[route_url]))

    monkeypatch.setattr(rollout_http, "_request_json", request)
    assert rollout_tasks._verify_public(REVISION, instances) == {
        url: sorted(instances) for url in rollout_policy.health_urls()
    }


def test_public_proof_rejects_a_missing_healthy_backend(monkeypatch):
    monkeypatch.setattr(rollout_policy, "PUBLIC_PROOF_ATTEMPTS", 3)
    monkeypatch.setattr(rollout_http, "_request_json", lambda *_args: health("one"))
    with pytest.raises(RuntimeError, match="did not observe every authoritative task"):
        rollout_tasks._verify_public(REVISION, ["one", "two", "three"])


def test_public_proof_rejects_an_unknown_instance(monkeypatch):
    monkeypatch.setattr(rollout_http, "_request_json", lambda *_args: health("unknown"))
    with pytest.raises(RuntimeError, match="unknown task instance"):
        rollout_tasks._verify_public(REVISION, ["one", "two", "three"])


@pytest.mark.parametrize(
    "response",
    [
        health("one", revision="wrong"),
        {**health("one"), "status": "degraded"},
        {**health("one"), "components": {"api": "ready", "redis": "unavailable"}},
    ],
)
def test_public_proof_rejects_wrong_revision_or_unhealthy_response(monkeypatch, response):
    monkeypatch.setattr(rollout_http, "_request_json", lambda *_args: response)
    with pytest.raises(RuntimeError, match="unhealthy or wrong-revision"):
        rollout_tasks._verify_public(REVISION, ["one", "two", "three"])
