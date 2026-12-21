"""Identity-free Swarm overlay IP collision, FDB comparison, and episode latching."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
import ipaddress
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any


def atomic_replace(path: str | Path, content: bytes, mode: int, *, durable: bool) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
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


def validate_counts(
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
    overlay_collision_count: int = 0
    census_ok: int = 1

    def __post_init__(self) -> None:
        validate_counts(
            self.authoritative_task_count,
            self.direct_healthy_count,
            self.public_covered_count,
        )
        if not isinstance(self.networkdb_fdb_comparison, NetworkDbFdbComparison):
            raise TypeError("networkdb_fdb_comparison must be a NetworkDbFdbComparison")

    @classmethod
    def from_snapshot(cls, snapshot: Any, networkdb_fdb_comparison: NetworkDbFdbComparison) -> CoverageDiagnostic:
        if type(snapshot).__name__ != "CoverageSnapshot":
            raise TypeError("snapshot must be a CoverageSnapshot")
        return cls(
            snapshot.authoritative_task_count,
            snapshot.direct_healthy_count,
            snapshot.public_covered_count,
            networkdb_fdb_comparison,
            snapshot.overlay_collision_count,
            snapshot.census_ok,
        )

    def text(self) -> str:
        unreachable = self.authoritative_task_count - self.direct_healthy_count
        return (
            "crawl4ai coverage incomplete: "
            f"authoritative_tasks={self.authoritative_task_count} "
            f"direct_healthy={self.direct_healthy_count} "
            f"public_covered={self.public_covered_count} "
            f"networkdb_fdb={self.networkdb_fdb_comparison.value} "
            f"overlay_ip_collisions={self.overlay_collision_count} "
            f"unreachable_tasks={unreachable} "
            f"census_ok={self.census_ok}"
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

    def observe(self, snapshot: Any, networkdb_fdb_comparison: NetworkDbFdbComparison) -> CoverageDiagnostic | None:
        """Return one diagnostic per incomplete episode and persist the latch."""
        if type(snapshot).__name__ != "CoverageSnapshot":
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
        atomic_replace(self._state_path, state, 0o600, durable=True)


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


def _strip_prefix(address: str) -> str:
    return address.split("/", 1)[0].strip()


def count_overlay_ip_collisions(
    network: Mapping[str, Any],
    service_name: str,
    task_addresses: set[str],
) -> int:
    """Count service task IPv4 addresses claimed by another overlay endpoint."""
    endpoints_by_ip: dict[str, set[str]] = {}
    other_endpoints_by_ip: dict[str, set[str]] = {}
    service_task_ips: dict[str, set[str]] = {}

    containers = network.get("Containers")
    if isinstance(containers, Mapping):
        for entry in containers.values():
            if not isinstance(entry, Mapping):
                continue
            ip = _strip_prefix(str(entry.get("IPv4Address") or ""))
            endpoint_id = str(entry.get("EndpointID") or "").strip()
            if ip and endpoint_id:
                endpoints_by_ip.setdefault(ip, set()).add(endpoint_id)
                other_endpoints_by_ip.setdefault(ip, set()).add(endpoint_id)

    services = network.get("Services")
    if isinstance(services, Mapping):
        for svc_name, svc_entry in services.items():
            if not isinstance(svc_entry, Mapping):
                continue
            tasks = svc_entry.get("Tasks")
            if not isinstance(tasks, list):
                continue
            for task in tasks:
                if not isinstance(task, Mapping):
                    continue
                ip = _strip_prefix(str(task.get("EndpointIP") or ""))
                endpoint_id = str(task.get("EndpointID") or "").strip()
                if not ip or not endpoint_id:
                    continue
                endpoints_by_ip.setdefault(ip, set()).add(endpoint_id)
                if svc_name == service_name:
                    service_task_ips.setdefault(ip, set()).add(endpoint_id)
                else:
                    other_endpoints_by_ip.setdefault(ip, set()).add(endpoint_id)

    collisions = 0
    for raw_ip in sorted(task_addresses):
        ip = _strip_prefix(raw_ip)
        if not ip:
            continue
        if len(endpoints_by_ip.get(ip, set())) > 1:
            collisions += 1
            continue
        own_eps = service_task_ips.get(ip, set())
        other_eps = other_endpoints_by_ip.get(ip, set())
        if other_eps and (not own_eps or bool(other_eps - own_eps)):
            collisions += 1
    return collisions
