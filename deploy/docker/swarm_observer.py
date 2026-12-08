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


DEFAULT_STATE_PATH = "/var/lib/crawl4ai-swarm-observer/episode.state"
DEFAULT_METRICS_PATH = "/var/lib/crawl4ai-swarm-observer/metrics.prom"
SAMPLE_DEADLINE_SECONDS = 45.0
_MAX_DIRECT_PROBE_WORKERS = 8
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

    def __post_init__(self) -> None:
        _validate_counts(
            self.authoritative_task_count,
            self.direct_healthy_count,
            self.public_covered_count,
        )
        if isinstance(self.desired_task_count, bool) or not isinstance(self.desired_task_count, int):
            raise TypeError("desired_task_count must be an integer")
        if self.desired_task_count < 0:
            raise ValueError("desired_task_count must not be negative")
        if not isinstance(self.updating, bool):
            raise TypeError("updating must be a bool")

    @property
    def complete(self) -> int:
        if self.desired_task_count <= 0:
            return 0
        if self.updating:
            return int(
                self.authoritative_task_count >= self.desired_task_count
                and self.direct_healthy_count >= self.desired_task_count
                and self.public_covered_count >= self.desired_task_count
            )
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
        )


class NetworkDbFdbComparison(str, Enum):
    """Bounded NetworkDB and ingress-FDB comparison outcomes."""

    CONSISTENT = "consistent"
    DESTINATION_MISMATCH = "destination_mismatch"
    MISSING = "missing"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class CoverageDiagnostic:
    """The one redacted diagnostic emitted for an incomplete episode."""

    authoritative_task_count: int
    direct_healthy_count: int
    public_covered_count: int
    networkdb_fdb_comparison: NetworkDbFdbComparison

    def __post_init__(self) -> None:
        _validate_counts(
            self.authoritative_task_count,
            self.direct_healthy_count,
            self.public_covered_count,
        )
        if not isinstance(self.networkdb_fdb_comparison, NetworkDbFdbComparison):
            raise TypeError("networkdb_fdb_comparison must be a NetworkDbFdbComparison")

    @classmethod
    def from_snapshot(
        cls,
        snapshot: CoverageSnapshot,
        networkdb_fdb_comparison: NetworkDbFdbComparison,
    ) -> CoverageDiagnostic:
        if not isinstance(snapshot, CoverageSnapshot):
            raise TypeError("snapshot must be a CoverageSnapshot")
        return cls(
            snapshot.authoritative_task_count,
            snapshot.direct_healthy_count,
            snapshot.public_covered_count,
            networkdb_fdb_comparison,
        )

    def text(self) -> str:
        return (
            "crawl4ai coverage incomplete: "
            f"authoritative_tasks={self.authoritative_task_count} "
            f"direct_healthy={self.direct_healthy_count} "
            f"public_covered={self.public_covered_count} "
            f"networkdb_fdb={self.networkdb_fdb_comparison.value}"
        )


class CoverageEpisodeLatch:
    """Persist whether the current incomplete-coverage episode was reported."""

    _OPEN = b"open\n"
    _PENDING = b"pending\n"
    _CLOSED = b"closed\n"

    def __init__(self, state_path: str | Path) -> None:
        self._state_path = Path(state_path)
        if not self._state_path.name:
            raise ValueError("state_path must name a file")
        self._state = self._load()

    def observe(
        self,
        snapshot: CoverageSnapshot,
        networkdb_fdb_comparison: NetworkDbFdbComparison,
    ) -> CoverageDiagnostic | None:
        """Return one diagnostic per incomplete episode and persist the latch."""
        if not isinstance(snapshot, CoverageSnapshot):
            raise TypeError("snapshot must be a CoverageSnapshot")
        if not isinstance(networkdb_fdb_comparison, NetworkDbFdbComparison):
            raise TypeError("networkdb_fdb_comparison must be a NetworkDbFdbComparison")
        if snapshot.complete:
            if self._state != self._CLOSED:
                self._persist(self._CLOSED)
                self._state = self._CLOSED
            return None
        if self._state == self._OPEN:
            return None
        if self._state == self._CLOSED:
            self._persist(self._PENDING)
            self._state = self._PENDING
        return CoverageDiagnostic.from_snapshot(snapshot, networkdb_fdb_comparison)

    def acknowledge(self) -> None:
        if self._state != self._PENDING:
            raise RuntimeError("coverage diagnostic is not pending")
        self._persist(self._OPEN)
        self._state = self._OPEN

    def _load(self) -> bytes:
        try:
            state = self._state_path.read_bytes()
        except FileNotFoundError:
            return self._CLOSED
        if state in {self._OPEN, self._PENDING, self._CLOSED}:
            return state
        raise ValueError("coverage episode state is invalid")

    def _persist(self, state: bytes) -> None:
        _atomic_replace(self._state_path, state, 0o600, durable=True)


def _network_details() -> dict[str, Any]:
    inspected = subprocess.run(
        ["docker", "network", "inspect", "--verbose", "dokploy-network"],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    details = json.loads(inspected.stdout)
    if len(details) != 1 or not isinstance(details[0], dict):
        raise ValueError("invalid overlay network response")
    return details[0]


def _overlay_mac(address: str) -> str:
    octet = ipaddress.IPv4Address(address).packed
    return "02:42:" + ":".join(f"{part:02x}" for part in octet)


def _fdb_comparison(
    network_id: str,
    task: list[dict[str, Any]],
    runtime_by_task: dict[str, dict[str, Any]],
    data_path_by_task: dict[str, str],
) -> NetworkDbFdbComparison:
    expected = {}
    for row in task:
        task_id = str(row["ID"])
        address = runtime_by_task[task_id]["addresses"]
        if len(address) != 1 or task_id not in data_path_by_task:
            return NetworkDbFdbComparison.INCONCLUSIVE
        expected[_overlay_mac(next(iter(address)))] = data_path_by_task[task_id]
    namespace = Path("/var/run/docker/netns") / f"1-{network_id[:12]}"
    result = subprocess.run(
        ["nsenter", f"--net={namespace}", "bridge", "fdb", "show", "dev", "vxlan0"],
        check=True, capture_output=True, text=True, timeout=15,
    )
    observed = {}
    seen_mac = set()
    for line in result.stdout.splitlines():
        part = line.split()
        if not part or part[0].lower() not in expected:
            continue
        seen_mac.add(part[0].lower())
        if len(part) >= 4 and "dst" in part:
            observed.setdefault(part[0].lower(), set()).add(part[part.index("dst") + 1])
    if any(mac in seen_mac and mac not in observed for mac in expected):
        return NetworkDbFdbComparison.INCONCLUSIVE
    if any(mac not in observed for mac in expected):
        return NetworkDbFdbComparison.MISSING
    if any(observed[mac] != {expected[mac]} for mac in expected):
        return NetworkDbFdbComparison.DESTINATION_MISMATCH
    return NetworkDbFdbComparison.CONSISTENT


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


def _probe_public_route(
    route_item: tuple[int, str], direct_instance: dict[str, str], deadline: float
) -> set[str]:
    route_index, url = route_item
    seen: set[str] = set()
    attempts = (
        max(rollout_policy.PUBLIC_PROOF_ATTEMPTS, len(direct_instance) * 8)
        if len(direct_instance) > rollout_policy.REPLICAS
        else rollout_policy.PUBLIC_PROOF_ATTEMPTS
    )
    for _ in range(attempts):
        if time.monotonic() >= deadline:
            raise TimeoutError("coverage sampling deadline expired")
        try:
            health = rollout_http._request_json(f"{url}?observer={uuid.uuid4()}")
        except Exception as error:
            logger.warning("crawl4ai public health probe failed: route=%s reason=%s", route_index, type(error).__name__)
            break
        instance = str(health.get("instance", "")) if isinstance(health, dict) else ""
        if instance in direct_instance and rollout_tasks._exact_health(
            health, direct_instance[instance]
        ):
            seen.add(instance)
        if len(seen) == len(direct_instance):
            break
    return seen


def _public_coverage(direct_instance: dict[str, str], deadline: float) -> int:
    if not direct_instance:
        return 0
    urls = list(enumerate(rollout_policy.health_urls()))
    observed = _run_bounded_parallel(
        lambda item: _probe_public_route(item, direct_instance, deadline),
        urls,
        max_workers=len(urls),
        deadline=deadline,
    )
    return len(set.intersection(*observed))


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
        runtime = rollout_tasks._task_runtime(task_id[:12], network_id)
        address = runtime["addresses"]
        revision = str(runtime["labels"].get("otel.service.version", ""))
        if len(address) != 1:
            logger.warning("crawl4ai direct health probe skipped: slot=%s reason=unexpected_address_count address_count=%s", slot, len(address))
            return task_id, runtime, None
        health = rollout_http._request_json(f"http://{next(iter(address))}:11235/health", network_namespace_pid=ingress_pid)
        if rollout_tasks._exact_health(health, revision) and health["instance"] == runtime["container"]:
            return task_id, runtime, (runtime["container"], revision)
        logger.warning("crawl4ai direct health probe failed: slot=%s reason=unhealthy_or_revision_mismatch", slot)
        return task_id, runtime, None
    except TimeoutError:
        raise
    except Exception as error:
        extra = f" curl_exit={error.curl_exit}" if isinstance(error, rollout_http.CurlError) else ""
        logger.warning("crawl4ai direct health probe failed: slot=%s reason=%s%s", slot, type(error).__name__, extra)
        return task_id, runtime, None


def sample(service_name: str) -> tuple[CoverageSnapshot, NetworkDbFdbComparison]:
    """Reuse the rollout verifier's task and health owners for one stable sample."""
    deadline = time.monotonic() + SAMPLE_DEADLINE_SECONDS
    desired_task_count = int(rollout_tasks._service_spec(service_name)["Mode"]["Replicated"]["Replicas"])
    ingress_pid = rollout_tasks._verify_ingress_host()
    _verify_ingress_namespace(ingress_pid)
    before = rollout_tasks._service_tasks(service_name)
    current = [row for row in before if str(row.get("DesiredState", "")).lower() == "running"]
    authoritative_task_count = len(current)
    network = _network_details()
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
        update_state, _ = rollout_tasks._update_state(service_name)
        updating = update_state == "updating"
    snapshot = CoverageSnapshot(
        authoritative_task_count, len(direct_instance),
        _public_coverage(direct_instance, deadline), desired_task_count, updating=updating,
    )
    if snapshot.complete or len(runtime_by_task) != authoritative_task_count:
        comparison = NetworkDbFdbComparison.INCONCLUSIVE
    else:
        try:
            comparison = _fdb_comparison(network_id, current, runtime_by_task, data_path_by_task)
        except Exception:
            comparison = NetworkDbFdbComparison.INCONCLUSIVE
    after_ids = {
        str(row["ID"]) for row in rollout_tasks._service_tasks(service_name)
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
            is_census_change = isinstance(error, TaskCensusChangedError) or (
                isinstance(error, RuntimeError)
                and "task census changed during coverage sampling" in str(error)
            )
            if attempt == 0 and is_census_change:
                continue
            snapshot = CoverageSnapshot(0, 0, 0, 0)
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
