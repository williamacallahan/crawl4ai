"""Read and verify live Swarm service, task, node, and public-route state."""

from __future__ import annotations

import os
import re
import time
import urllib.parse
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml
import rollout_http
import rollout_policy


MAINTENANCE_CONFIG = "crawl4ai-rollout-maintenance"
# While Swarm elects a leader nobody can read the cluster. On 2026-12-29 a returning manager caused one of 30 s.
_ELECTION_SECONDS = 90


def _read(
    base: str, api_key: str, operation: str, is_answer: Callable[[Any], bool] = bool, **params: str,
) -> Any:
    """Reads the cluster through Dokploy, which answers null when Docker could not, until it has an answer."""
    deadline = time.monotonic() + _ELECTION_SECONDS
    while True:
        try:
            answer = rollout_http._request_json(rollout_http._url(base, operation, **params), api_key)
        except rollout_http.CurlError:
            if time.monotonic() >= deadline:
                raise
        else:
            if is_answer(answer) or time.monotonic() >= deadline:
                return answer
        time.sleep(5)


def _inspect(base: str, api_key: str, name: str, *, may_be_absent: bool = False) -> dict[str, Any] | None:
    # Dokploy passes this identifier to Docker's CLI on the control plane.
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name):
        raise ValueError("invalid Swarm object identifier")
    obj = _read(base, api_key, "docker.getConfig", lambda answer: may_be_absent or answer is not None, containerId=name)
    if obj is not None and not isinstance(obj, dict):
        raise ValueError("invalid Swarm inspect response")
    return obj


def _service(base: str, api_key: str, app_name: str) -> dict[str, Any]:
    service = _inspect(base, api_key, app_name)
    if service is None or service.get("Spec", {}).get("Name") != app_name or not service.get("ID"):
        raise RuntimeError("Dokploy did not return the Crawl4AI Swarm service")
    return service


def _maintenance_held(base: str, api_key: str) -> bool:
    config = _inspect(base, api_key, MAINTENANCE_CONFIG, may_be_absent=True)
    if config is None:
        # An unreadable cluster gives the same null, so ask again once it is known to answer.
        _nodes(base, api_key)
        config = _inspect(base, api_key, MAINTENANCE_CONFIG, may_be_absent=True)
    if config is None:
        return False
    if config.get("Spec", {}).get("Name") != MAINTENANCE_CONFIG or not config.get("ID"):
        raise ValueError("invalid Swarm maintenance config response")
    return True


def _update_snapshot(service: dict[str, Any]) -> tuple[str, str, str]:
    status = service.get("UpdateStatus") or {}
    container = service["Spec"]["TaskTemplate"]["ContainerSpec"]
    return (
        status.get("State") or "",
        status.get("StartedAt") or "",
        (container.get("Labels") or {}).get("dokploy.deployment.id") or "",
    )


def _nodes(base: str, api_key: str) -> list[dict[str, Any]]:
    # A new leader calls every node Unknown until it has heard from it.
    nodes = _read(base, api_key, "swarm.getNodes",
                  lambda rows: bool(rows) and all(row["Status"] != "Unknown" for row in rows))
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("invalid Swarm node list")
    return nodes


def _eligible_nodes(base: str, api_key: str) -> frozenset[str]:
    ready = set()
    for row in _nodes(base, api_key):
        if (row["Status"], row["Availability"]) != ("Ready", "Active"):
            continue
        node = _read(base, api_key, "swarm.getNodeInfo", nodeId=row["ID"])
        if node["ID"] != row["ID"] or node["Description"]["Hostname"] != row["Hostname"]:
            raise RuntimeError("Swarm node identity changed during inspection")
        if (node["Status"]["State"], node["Spec"]["Availability"]) == ("ready", "active") and (
            (node["Spec"].get("Labels") or {}).get("crawl4ai-eligible") == "true"
        ):
            ready.add(row["Hostname"])
    return frozenset(ready)


def verify_route(base: str, api_key: str, application_id: str, app_name: str) -> None:
    route = rollout_http._request_json(
        rollout_http._url(base, "application.readTraefikConfig", applicationId=application_id),
        api_key,
    )
    config = yaml.safe_load(route)
    http = config.get("http", {}) if isinstance(config, dict) else {}
    if http.get("serversTransports"):
        raise ValueError("stock Crawl4AI route contains a custom transport")
    services = http.get("services") or {}
    routers = http.get("routers") or {}
    expected_url = f"http://{app_name}:11235"
    for service in services.values():
        load_balancer = service.get("loadBalancer", {})
        if load_balancer.get("servers") != [{"url": expected_url}]:
            raise ValueError("Dokploy route does not target the native Swarm VIP")
        if load_balancer.get("serversTransport"):
            raise ValueError("Dokploy route uses a custom transport")
    hosts = tuple(urllib.parse.urlparse(url).hostname for url in rollout_policy.health_urls())
    for router in routers.values():
        rule = str(router.get("rule"))
        if (
            not any(f"`{host}`" in rule for host in hosts)
            or router.get("service") not in services
        ):
            raise ValueError("Dokploy router is not bound to a native VIP service")
    if not services or not routers or any(
        not any(f"`{host}`" in str(router.get("rule")) for router in routers.values())
        for host in hosts
    ):
        raise ValueError("Dokploy does not own every configured Crawl4AI domain")


def _exact_health(health: Any, revision: str | None = None) -> bool:
    return (
        isinstance(health, dict)
        and bool(health.get("instance"))
        and (revision is None or health.get("revision") == revision)
        and health.get("status") == "ok"
        and health.get("components", {}).get("api") == "ready"
        and health.get("components", {}).get("redis") == "ready"
    )


def _task_rows(base: str, api_key: str, app_name: str) -> list[dict[str, Any]]:
    rows = _read(base, api_key, "docker.getServiceContainersByAppName", appName=app_name)
    if not isinstance(rows, list) or not rows:
        raise ValueError("invalid Swarm task list")
    return rows


def wait_for_predecessors(base: str, api_key: str, app_name: str, service_id: str, *, deadline: float) -> None:
    drain_deadline = min(deadline, time.monotonic() + rollout_policy.STOP_GRACE_NS / 1_000_000_000)
    while time.monotonic() < drain_deadline:
        # Dokploy's row state is desired state; Swarm can finish updating before a predecessor stops.
        draining = [row for row in _task_rows(base, api_key, app_name)
                    if row["state"] == "shutdown" and row["currentState"].startswith("Running ")]
        if not draining:
            return
        ready = {node["Hostname"] for node in _nodes(base, api_key) if node["Status"] == "Ready"}
        running = False
        for row in draining:
            if row["node"] not in ready:
                continue
            task = _inspect(base, api_key, row["containerId"])
            if task is None or task["ID"] != row["containerId"] or task["ServiceID"] != service_id:
                raise RuntimeError("Dokploy did not return the Crawl4AI predecessor task")
            running |= task["Status"]["State"] == "running"
        if not running:
            return
        time.sleep(max(0, min(5, drain_deadline - time.monotonic())))
    raise TimeoutError("Crawl4AI predecessor tasks did not drain before final proof")


def _verify_tasks(
    base: str, api_key: str, service: dict[str, Any], image: str, revision: str,
    ready: frozenset[str], placement: dict[str, Any],
) -> dict[str, list[str]]:
    rows = _task_rows(base, api_key, service["Spec"]["Name"])
    current = [row for row in rows if row["state"] == "running"]
    if len(current) != rollout_policy.REPLICAS:
        raise RuntimeError("Crawl4AI tasks did not converge")
    nodes = {row["node"] for row in current}
    if not nodes <= ready:
        raise RuntimeError("Crawl4AI tasks are not on Ready eligible nodes")
    if placement.get("MaxReplicas") == 1 and len(nodes) != rollout_policy.REPLICAS:
        raise RuntimeError("Crawl4AI tasks are not on distinct eligible nodes")
    tasks = set()
    slots = set()
    instances = set()
    labels = rollout_policy._labels(revision)
    stamp = _update_snapshot(service)[2]
    if stamp:
        labels["dokploy.deployment.id"] = stamp
    for row in current:
        task_id = row["containerId"]
        task = _inspect(base, api_key, task_id)
        if (
            task is None or task["ID"] != task_id or task["ServiceID"] != service["ID"]
            or task["DesiredState"] != "running" or task["Status"]["State"] != "running"
        ):
            raise RuntimeError("Crawl4AI tasks did not converge")
        container = task["Spec"]["ContainerSpec"]
        instance = task["Status"]["ContainerStatus"]["ContainerID"]
        if (
            not re.fullmatch(r"[0-9a-f]{64}", instance) or container["Image"] != image
            or not labels.items() <= (container.get("Labels") or {}).items()
        ):
            raise RuntimeError("Crawl4AI task identity drifted")
        tasks.add(task_id)
        slots.add(task["Slot"])
        instances.add(instance[:12])
    if min(len(tasks), len(slots), len(instances)) != rollout_policy.REPLICAS:
        raise RuntimeError("Crawl4AI task, slot, or instance identities are not unique")
    return {"tasks": sorted(tasks), "nodes": sorted(nodes), "instances": sorted(instances)}


def _verify_public(revision: str, instances: list[str]) -> dict[str, list[str]]:
    expected = set(instances)
    observed = {url: set() for url in rollout_policy.health_urls()}
    # Client connection churn alone does not control Traefik's upstream reuse;
    # the gate passes only after each route returns every authoritative identity.
    for url, seen in observed.items():
        for _ in range(rollout_policy.PUBLIC_PROOF_ATTEMPTS):
            health = rollout_http._request_json(f"{url}?verify={uuid.uuid4()}")
            if not _exact_health(health, revision):
                raise RuntimeError(
                    "public Crawl4AI returned unhealthy or wrong-revision health"
                )
            instance = str(health["instance"])
            if instance not in expected:
                raise RuntimeError("public Crawl4AI returned an unknown task instance")
            seen.add(instance)
            if seen == expected:
                break
        if seen != expected:
            raise RuntimeError("each public domain did not observe every authoritative task")
    return {url: sorted(seen) for url, seen in observed.items()}


def prove(
    base: str, api_key: str, application_id: str, service: dict[str, Any],
    image: str, revision: str, placement: dict[str, Any], *, spare_slots: int = 0,
) -> dict[str, Any]:
    app_name = service["Spec"]["Name"]
    rollout_policy._running_spec(service["Spec"], image, rollout_policy._labels(revision), placements=(placement,))
    ready = _eligible_nodes(base, api_key)
    if rollout_policy.placement_capacity(len(ready), placement) < rollout_policy.REPLICAS + spare_slots:
        raise RuntimeError("Crawl4AI lacks Ready eligible slots for the requested rollout")
    verify_route(base, api_key, application_id, app_name)
    tasks = _verify_tasks(base, api_key, service, image, revision, ready, placement)
    public_instances = _verify_public(revision, tasks["instances"])
    verify_route(base, api_key, application_id, app_name)
    if (
        _verify_tasks(base, api_key, service, image, revision, ready, placement) != tasks
        or _service(base, api_key, app_name)["Version"] != service["Version"]
    ):
        raise RuntimeError("Crawl4AI service or task census changed during public proof")
    return {**tasks, "publicInstances": public_instances}


def _task_proof_path() -> Path:
    return Path(f"{os.environ['ROLLOUT_MONITOR_PATH']}.tasks.json")
