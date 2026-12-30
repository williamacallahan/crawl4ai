"""Shared constants, fixtures, and record builders for the rollout test files."""

import copy
import json
import subprocess

import pytest

import rollout_policy


BASELINE = "registry.example/crawl4ai@sha256:" + "b" * 64


CANDIDATE = "registry.example/crawl4ai@sha256:" + "c" * 64


REVISION = "a" * 40


# Allow a one-per-node cap to hold every replica plus one start-first batch.
ELIGIBLE_NODES = frozenset(
    f"node-{n}" for n in range(1, rollout_policy.REPLICAS + rollout_policy.PARALLELISM + 1)
)


@pytest.fixture(autouse=True)
def rollout_environment(monkeypatch):
    monkeypatch.setenv("CRAWL4AI_LLM_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("CRAWL4AI_HEALTH_URLS", "https://crawler.example/health, https://crawler-alt.example/health")


SLOTS = range(1, rollout_policy.REPLICAS + 1)


INSTANCES = [f"instance{slot}" for slot in SLOTS]


def application(image=BASELINE, revision="baseline", placement=rollout_policy.PLACEMENT):
    return {
        "applicationId": "app",
        "appName": "crawl4ai",
        "sourceType": "docker",
        "dockerImage": image,
        "labelsSwarm": rollout_policy._labels(revision),
        "env": (
            f"LLM_PROVIDER={rollout_policy.LLM_PROVIDER}\n"
            f"LLM_BASE_URL={rollout_policy.llm_base_url()}\n"
            "LLM_API_KEY=secret\nREDIS_HOST=shared-redis.example"
        ),
        "replicas": rollout_policy.REPLICAS,
        "healthCheckSwarm": copy.deepcopy(rollout_policy.HEALTHCHECK),
        "placementSwarm": copy.deepcopy(placement),
        "endpointSpecSwarm": {"Mode": "vip", "Ports": []},
        "updateConfigSwarm": {
            "Parallelism": rollout_policy.PARALLELISM,
            "Delay": rollout_policy.DELAY_NS,
            "FailureAction": "rollback",
            "Monitor": rollout_policy.DELAY_NS,
            "MaxFailureRatio": 0,
            "Order": "start-first",
        },
        "rollbackConfigSwarm": {
            "Parallelism": rollout_policy.PARALLELISM,
            "Delay": rollout_policy.DELAY_NS,
            "FailureAction": "pause",
            "Monitor": rollout_policy.DELAY_NS,
            "MaxFailureRatio": 0,
            "Order": "start-first",
        },
        "stopGracePeriodSwarm": rollout_policy.STOP_GRACE_NS,
        "cpuReservation": str(rollout_policy.RESOURCES["Reservations"]["NanoCPUs"]),
        "cpuLimit": str(rollout_policy.RESOURCES["Limits"]["NanoCPUs"]),
        "memoryReservation": str(rollout_policy.RESOURCES["Reservations"]["MemoryBytes"]),
        "memoryLimit": str(rollout_policy.RESOURCES["Limits"]["MemoryBytes"]),
    }


def service_spec(image=BASELINE, revision="baseline", placement=rollout_policy.PLACEMENT):
    return {
        "TaskTemplate": {
            "ContainerSpec": {
                "Image": image,
                "Labels": rollout_policy._labels(revision),
                "Env": [
                    f"LLM_PROVIDER={rollout_policy.LLM_PROVIDER}",
                    f"LLM_BASE_URL={rollout_policy.llm_base_url()}",
                    "LLM_API_KEY=secret",
                    "REDIS_HOST=shared-redis.example",
                ],
                "Healthcheck": copy.deepcopy(rollout_policy.HEALTHCHECK),
                "StopGracePeriod": rollout_policy.STOP_GRACE_NS,
            },
            "Placement": copy.deepcopy(placement),
            "Resources": copy.deepcopy(rollout_policy.RESOURCES),
        },
        "Mode": {"Replicated": {"Replicas": rollout_policy.REPLICAS}},
        "UpdateConfig": {
            "Parallelism": rollout_policy.PARALLELISM,
            "Delay": rollout_policy.DELAY_NS,
            "FailureAction": "rollback",
            "Monitor": rollout_policy.DELAY_NS,
            "MaxFailureRatio": 0,
            "Order": "start-first",
        },
        "RollbackConfig": {
            "Parallelism": rollout_policy.PARALLELISM,
            "Delay": rollout_policy.DELAY_NS,
            "FailureAction": "pause",
            "Monitor": rollout_policy.DELAY_NS,
            "MaxFailureRatio": 0,
            "Order": "start-first",
        },
        "EndpointSpec": {"Mode": "vip"},
    }


def health(instance="container123", revision=REVISION):
    return {
        "instance": instance,
        "revision": revision,
        "status": "ok",
        "components": {"api": "ready", "redis": "ready"},
    }


OVERLAY_TARGET = "crawl4ai-ingress-id"


def overlay_answer(command, network):
    """Answer the docker calls that resolve a service's own overlay network, else None.

    The service is attached only to OVERLAY_TARGET (not the shared default
    overlay); inspecting any other network name fails like docker would.
    """
    if command[1:3] == ["service", "inspect"] and command[-1] == "{{json .Spec.TaskTemplate.Networks}}":
        return subprocess.CompletedProcess(command, 0, json.dumps([{"Target": OVERLAY_TARGET}]) + "\n", "")
    if command[1:4] == ["network", "inspect", "--verbose"]:
        if command[4] != OVERLAY_TARGET:
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0, json.dumps(network), "")
    return None


def _deploy_env(monkeypatch):
    monkeypatch.setenv("DOKPLOY_URL", "https://dokploy")
    monkeypatch.setenv("DOKPLOY_API_KEY", "key")
    monkeypatch.setenv("APPLICATION_ID", "app")
    monkeypatch.setenv("IMAGE", "registry.example/crawl4ai")
    monkeypatch.setenv("IMAGE_DIGEST", CANDIDATE.split("@", 1)[1])
    monkeypatch.setenv("GITHUB_SHA", REVISION)
    monkeypatch.setenv("GITHUB_RUN_ID", "1")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
