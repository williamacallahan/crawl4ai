"""Privileged Crawl4AI coverage sampler with identity-free durable output."""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar

import rollout_policy
import rollout_http
import rollout_tasks
from swarm_overlay_collision import (
    CoverageDiagnostic,
    CoverageEpisodeLatch,
    NetworkDbFdbComparison,
    _fdb_comparison,
    _overlay_mac,
    count_overlay_ip_collisions,
)


DEFAULT_STATE_PATH = "/var/lib/crawl4ai-swarm-observer/episode.state"
DEFAULT_METRICS_PATH = "/var/lib/crawl4ai-swarm-observer/metrics.prom"
SAMPLE_DEADLINE_SECONDS = 45.0
_MAX_DIRECT_PROBE_WORKERS = 8
_MAX_TRANSIENT_PROBE_ERRORS = 2
_LOG_TOKEN_RE = re.compile(r"[^A-Za-z0-9_.:-]+")
logger = logging.getLogger(__name__)
_T = TypeVar("_T")
_R = TypeVar("_R")


class TaskCensusChangedError(RuntimeError):
    """Swarm task membership changed while sampling coverage."""


def _atomic_replace(
    path: str | Path, content: bytes, mode: int, *, durable: bool
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", dir=target.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            os.fchmod(output.fileno(), mode)
            output.write(content)
            if durable:
                output.flush()
                os.fsync(output.fileno())
        os.replace(temporary_path, target)
    finally:
        temporary_path.unlink(missing_ok=True)


def _validate_counts(
    authoritative_task_count: int,
    direct_healthy_count: int,
    public_covered_count: int,
) -> None:
    for name, count in (
        ("authoritative_task_count", authoritative_task_count),
        ("direct_healthy_count", direct_healthy_count),
        ("public_covered_count", public_covered_count),
    ):
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(f"{name} must be an integer")
        if count < 0:
            raise ValueError(f"{name} must not be negative")
    if direct_healthy_count > authoritative_task_count:
        raise ValueError("direct_healthy_count exceeds authoritative_task_count")
    if public_covered_count > direct_healthy_count:
        raise ValueError("public_covered_count exceeds direct_healthy_count")


@dataclass(frozen=True, slots=True)
class CoverageSnapshot:
    """One low-cardinality coverage sample."""

    authoritative_task_count: int
    direct_healthy_count: int
    public_covered_count: int
    # The service's own replica count, read live: an installed observer release
    # outlives replica-count changes, so a pinned count would go stale.
    desired_task_count: int
    updating: bool = False
    overlay_collision_count: int = 0
    census_ok: int = 1

    def __post_init__(self) -> None:
        _validate_counts(
            self.authoritative_task_count,
            self.direct_healthy_count,
            self.public_covered_count,
        )
        for name, value in (
            ("desired_task_count", self.desired_task_count),
            ("overlay_collision_count", self.overlay_collision_count),
            ("census_ok", self.census_ok),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < 0:
                raise ValueError(f"{name} must not be negative")
        if self.census_ok not in (0, 1):
            raise ValueError("census_ok must be 0 or 1")
        if not isinstance(self.updating, bool):
            raise TypeError("updating must be a bool")

    @property
    def unreachable_task_count(self) -> int:
        return self.authoritative_task_count - self.direct_healthy_count

    @property
    def complete(self) -> int:
        if self.desired_task_count <= 0 or self.census_ok != 1 or self.overlay_collision_count > 0:
            return 0
        if self.updating:
            return 0
        return int(
            self.authoritative_task_count == self.desired_task_count
            == self.direct_healthy_count
            == self.public_covered_count
        )

    def metrics_text(self, sampled_at: float) -> str:
        """Return the fixed, unlabeled Prometheus samples for one producer run."""
        return (
            f"crawl4ai_authoritative_task_count {self.authoritative_task_count}\n"
            f"crawl4ai_direct_healthy_task_count {self.direct_healthy_count}\n"
            f"crawl4ai_public_covered_task_count {self.public_covered_count}\n"
            f"crawl4ai_coverage_complete {self.complete}\n"
            f"crawl4ai_coverage_sample_timestamp_seconds {sampled_at}\n"
            f"crawl4ai_overlay_ip_collision_count {self.overlay_collision_count}\n"
            f"crawl4ai_unreachable_task_count {self.unreachable_task_count}\n"
            f"crawl4ai_census_ok {self.census_ok}\n"
        )


def _run_bounded_parallel(
    fn: Callable[[_T], _R], items: Sequence[_T], *, max_workers: int, deadline: float
) -> list[_R]:
    if not items:
        return []
    if time.monotonic() >= deadline:
        raise TimeoutError("coverage sampling deadline expired")
    executor = ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(items))))
    timed_out = False
    try:
        futures = [executor.submit(fn, item) for item in items]
        remaining = max(0.0, deadline - time.monotonic())
        _, not_done = wait(futures, timeout=remaining)
        if not_done:
            timed_out = True
            for future in not_done:
                future.cancel()
            raise TimeoutError("coverage sampling deadline expired")
        return [future.result() for future in futures]
    finally:
        executor.shutdown(wait=not timed_out, cancel_futures=timed_out)


def _probe_error_detail(error: Exception) -> str: return f" curl_exit={error.curl_exit}" if isinstance(error, rollout_http.CurlError) else ""
def _probe_public_route(
    route_item: tuple[int, str], direct_instance: dict[str, str], deadline: float
) -> set[str]:
    route_index, url = route_item
    seen: set[str] = set()
    rejected_reasons: dict[str, int] = {}
    probe_errors = consecutive_errors = attempts_made = 0
    attempts = max(rollout_policy.PUBLIC_PROOF_ATTEMPTS, len(direct_instance) * 8) if len(direct_instance) > rollout_policy.REPLICAS else rollout_policy.PUBLIC_PROOF_ATTEMPTS
    for _ in range(attempts):
        if time.monotonic() >= deadline:
            raise TimeoutError("coverage sampling deadline expired")
        attempts_made += 1
        try:
            health = rollout_http._request_json(f"{url}?observer={uuid.uuid4()}")
        except Exception as error:
            probe_errors += 1
            consecutive_errors += 1
            logger.warning("crawl4ai public health probe failed: route=%s attempt=%s reason=%s%s", route_index, attempts_made, type(error).__name__, _probe_error_detail(error))
            if probe_errors > _MAX_TRANSIENT_PROBE_ERRORS or consecutive_errors >= _MAX_TRANSIENT_PROBE_ERRORS:
                break
            continue
        consecutive_errors = 0
        instance = str(health.get("instance", "")) if isinstance(health, dict) else ""
        if isinstance(health, dict) and isinstance(health.get("components", {}), dict) and instance in direct_instance and rollout_tasks._exact_health(health, direct_instance[instance]):
            seen.add(instance)
        else:
            reason = (
                "invalid_payload" if not isinstance(health, dict) or not instance or not isinstance(health.get("components", {}), dict)
                else "unknown_instance" if instance not in direct_instance
                else "revision_mismatch" if health.get("revision") != direct_instance[instance]
                else "component_not_ready"
            )
            rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1
        if len(seen) == len(direct_instance):
            break
    if len(seen) < len(direct_instance):
        missing = ",".join(sorted(_LOG_TOKEN_RE.sub("", inst[:12]) for inst in direct_instance if inst not in seen))
        rejected = ",".join(f"{k}:{v}" for k, v in sorted(rejected_reasons.items())) or "none"
        logger.warning("crawl4ai public coverage incomplete: route=%s seen=%s/%s attempts=%s missing=%s probe_errors=%s rejected_reasons=%s", route_index, len(seen), len(direct_instance), attempts_made, missing, probe_errors, rejected)
    return seen


def _public_coverage(direct_instance: dict[str, str], deadline: float) -> int:
    if not direct_instance:
        return 0
    urls = list(enumerate(rollout_policy.health_urls()))
    # Probe routes sequentially so concurrent requests cannot phase-lock on VIP round-robin.
    observed = _run_bounded_parallel(
        lambda item: _probe_public_route(item, direct_instance, deadline),
        urls,
        max_workers=1,
        deadline=deadline,
    )
    return len(set.intersection(*observed))


def _service_spec(app_name: str) -> dict[str, Any]:
    result = subprocess.run(
        ["docker", "service", "inspect", app_name, "--format", "{{json .Spec}}"],
        check=True, capture_output=True, text=True, timeout=20,
    )
    return json.loads(result.stdout)


def _service_overlay_network(app_name: str) -> dict[str, Any]:
    """Inspect, verbosely, the one overlay network the service itself is attached to."""
    spec = subprocess.run(
        [
            "docker", "service", "inspect", app_name,
            "--format", "{{json .Spec.TaskTemplate.Networks}}",
        ],
        check=True, capture_output=True, text=True, timeout=20,
    )
    targets = [
        attachment.get("Target") for attachment in json.loads(spec.stdout) or []
    ]
    if len(targets) != 1 or not targets[0]:
        raise RuntimeError(
            f"service {app_name} must attach to exactly one overlay network, "
            f"found {len(targets)}: {targets}"
        )
    inspected = subprocess.run(
        ["docker", "network", "inspect", "--verbose", targets[0]],
        check=True, capture_output=True, text=True, timeout=15,
    )
    details = json.loads(inspected.stdout)
    if len(details) != 1 or not isinstance(details[0], dict):
        raise ValueError("invalid overlay network response")
    return details[0]


def _update_state(app_name: str) -> str:
    result = subprocess.run(
        ["docker", "service", "inspect", app_name, "--format", "{{json .UpdateStatus}}"],
        check=True, capture_output=True, text=True, timeout=20,
    )
    return (json.loads(result.stdout) or {}).get("State", "")


def _task_runtime(task_id: str, network_id: str) -> dict[str, Any]:
    result = subprocess.run(
        [
            "docker", "inspect", task_id, "--format",
            "{{if .Status.ContainerStatus}}{{json .Status.ContainerStatus.ContainerID}}"
            '{{else}}""{{end}}\t{{json .Spec.ContainerSpec.Labels}}\t'
            "{{json .Spec.ContainerSpec.Image}}\t{{json .NetworksAttachments}}",
        ],
        check=True, capture_output=True, text=True, timeout=20,
    )
    container, labels, image, attachments = result.stdout.rstrip("\n").split("\t", 3)
    addresses = {
        address.split("/", 1)[0]
        for attachment in json.loads(attachments) or []
        if attachment.get("Network", {}).get("ID") == network_id
        for address in attachment.get("Addresses", [])
    }
    return {
        "container": json.loads(container)[:12],
        "labels": json.loads(labels) or {},
        "image": json.loads(image),
        "addresses": addresses,
    }


def _service_tasks(app_name: str) -> list[dict[str, Any]]:
    listed = subprocess.run(
        ["docker", "service", "ps", "--no-trunc", "--format", "{{json .}}", app_name],
        check=True,
        capture_output=True,
        text=True,
    )
    return [json.loads(line) for line in listed.stdout.splitlines() if line]


def _verify_ingress_container() -> str:
    ingress = subprocess.run(
        [
            "docker",
            "ps",
            "--no-trunc",
            "--filter",
            "name=^/dokploy-traefik$",
            "--filter",
            "status=running",
            "--format",
            "{{.ID}}",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    container = ingress.stdout.splitlines()
    if len(container) != 1:
        raise RuntimeError("rollout verifier is not running on the public ingress host")
    return container[0]


def _verify_ingress_host() -> int:
    container = _verify_ingress_container()
    inspected = subprocess.run(
        ["docker", "inspect", container, "--format", "{{.State.Pid}}"],
        check=True,
        capture_output=True,
        text=True,
    )
    try:
        pid = int(inspected.stdout.strip())
    except ValueError as error:
        raise RuntimeError("public ingress network namespace PID is invalid") from error
    if pid <= 0:
        raise RuntimeError("public ingress network namespace PID is invalid")
    return pid


def _request_ingress_health(url: str, ingress_pid: int) -> Any:
    response = subprocess.run(
        ["nsenter", f"--net=/proc/{ingress_pid}/ns/net", "curl", "--silent", "--show-error", "--fail",
         "--connect-timeout", "5", "--max-time", "15", "--max-filesize", "65536", url],
        capture_output=True, text=True, timeout=20,
    )
    if response.returncode:
        raise rollout_http.CurlError(
            f"HTTP request failed: curl exit {response.returncode}: {response.stderr.strip()[:200]}",
            response.returncode,
        )
    return json.loads(response.stdout)


def _verify_ingress_namespace(ingress_pid: int) -> None:
    """Fail before task probes when the ingress namespace is inaccessible."""
    result = subprocess.run(
        ["nsenter", f"--net=/proc/{ingress_pid}/ns/net", "/bin/true"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.returncode:
        raise RuntimeError(
            f"cannot enter ingress network namespace for pid {ingress_pid}: "
            f"{(result.stderr or '').strip()[:200]}"
        )


def _task_slot(row: dict[str, Any], index: int) -> str:
    raw = str(row.get("Name") or "").strip()
    cleaned = _LOG_TOKEN_RE.sub("", raw) if raw else ""
    return cleaned[:64] if cleaned else f"slot_{index}"


def _probe_task(
    indexed_row: tuple[int, dict[str, Any]], network_id: str, ingress_pid: int, deadline: float
) -> tuple[str, dict[str, Any] | None, tuple[str, str] | None]:
    index, row = indexed_row
    if time.monotonic() >= deadline:
        raise TimeoutError("coverage sampling deadline expired")
    task_id = str(row["ID"])
    slot = _task_slot(row, index)
    runtime: dict[str, Any] | None = None
    try:
        runtime = _task_runtime(task_id[:12], network_id)
        address = runtime["addresses"]
        revision = str(runtime["labels"].get("otel.service.version", ""))
        if len(address) != 1:
            logger.warning("crawl4ai direct health probe skipped: slot=%s reason=unexpected_address_count address_count=%s", slot, len(address))
            return task_id, runtime, None
        health = _request_ingress_health(f"http://{next(iter(address))}:11235/health", ingress_pid)
        if rollout_tasks._exact_health(health, revision) and health["instance"] == runtime["container"]:
            return task_id, runtime, (runtime["container"], revision)
        logger.warning("crawl4ai direct health probe failed: slot=%s reason=unhealthy_or_revision_mismatch", slot)
        return task_id, runtime, None
    except TimeoutError:
        raise
    except Exception as error:
        logger.warning("crawl4ai direct health probe failed: slot=%s reason=%s%s", slot, type(error).__name__, _probe_error_detail(error))
        return task_id, runtime, None


def sample(service_name: str) -> tuple[CoverageSnapshot, NetworkDbFdbComparison]:
    """Compare the observer’s local overlay census with public health."""
    deadline = time.monotonic() + SAMPLE_DEADLINE_SECONDS
    desired_task_count = int(_service_spec(service_name)["Mode"]["Replicated"]["Replicas"])
    ingress_pid = _verify_ingress_host()
    _verify_ingress_namespace(ingress_pid)
    before = _service_tasks(service_name)
    current = [row for row in before if str(row.get("DesiredState", "")).lower() == "running"]
    authoritative_task_count = len(current)
    network = _service_overlay_network(service_name)
    data_path_by_task = {
        str(task.get("Name", "")).rsplit(".", 1)[-1]: str((task.get("Info") or {}).get("Host IP", ""))
        for task in (network.get("Services") or {}).get(service_name, {}).get("Tasks", [])
        if (task.get("Info") or {}).get("Host IP")
    }
    running_rows = [(i, row) for i, row in enumerate(current) if str(row.get("CurrentState", "")).startswith("Running ")]
    network_id = str(network["Id"])
    probed = _run_bounded_parallel(
        lambda item: _probe_task(item, network_id, ingress_pid, deadline),
        running_rows,
        max_workers=_MAX_DIRECT_PROBE_WORKERS,
        deadline=deadline,
    )
    runtime_by_task = {tid: rt for tid, rt, _ in probed if rt is not None}
    direct_instance = {healthy[0]: healthy[1] for _, _, healthy in probed if healthy is not None}
    updating = False
    if authoritative_task_count > desired_task_count:
        updating = _update_state(service_name) == "updating"
    task_addresses = {
        addr for rt in runtime_by_task.values() for addr in rt.get("addresses", ())
    }
    collision_count = count_overlay_ip_collisions(network, service_name, task_addresses)
    snapshot = CoverageSnapshot(
        authoritative_task_count, len(direct_instance),
        _public_coverage(direct_instance, deadline), desired_task_count,
        updating=updating, overlay_collision_count=collision_count, census_ok=1,
    )
    if snapshot.complete or len(runtime_by_task) != authoritative_task_count:
        comparison = NetworkDbFdbComparison.INCONCLUSIVE
    else:
        try:
            comparison = _fdb_comparison(network_id, current, runtime_by_task, data_path_by_task)
        except Exception:
            comparison = NetworkDbFdbComparison.INCONCLUSIVE
    after_ids = {
        str(row["ID"]) for row in _service_tasks(service_name)
        if str(row.get("DesiredState", "")).lower() == "running"
    }
    if after_ids != {str(row["ID"]) for row in current}:
        raise TaskCensusChangedError("Crawl4AI task census changed during coverage sampling")
    return snapshot, comparison


def _write_metrics(path: str | Path, metrics: str) -> None:
    _atomic_replace(path, metrics.encode(), 0o644, durable=False)


def write_sample() -> None:
    latch = CoverageEpisodeLatch(os.environ.get("CRAWL4AI_OBSERVER_STATE_PATH", DEFAULT_STATE_PATH))
    service_name = os.environ["CRAWL4AI_SWARM_SERVICE"]
    for attempt in range(2):
        try:
            snapshot, comparison = sample(service_name)
            break
        except Exception as error:
            if attempt == 0 and isinstance(error, TaskCensusChangedError):
                continue
            snapshot = CoverageSnapshot(0, 0, 0, 0, overlay_collision_count=0, census_ok=0)
            comparison = NetworkDbFdbComparison.INCONCLUSIVE
            print(f"crawl4ai coverage sampling failed: {type(error).__name__}", flush=True)
            break
    diagnostic = latch.observe(snapshot, comparison)
    if diagnostic is not None:
        print(diagnostic.text(), flush=True)
        latch.acknowledge()
    _write_metrics(
        os.environ.get("CRAWL4AI_OBSERVER_METRICS_PATH", DEFAULT_METRICS_PATH),
        snapshot.metrics_text(time.time()),
    )


if __name__ == "__main__":
    write_sample()
