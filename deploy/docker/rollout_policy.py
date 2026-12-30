"""The fixed Crawl4AI rollout policy and the checks that hold Dokploy and Swarm to it."""

from __future__ import annotations

import math
import os
import re
from ipaddress import ip_address
from pathlib import Path
from socket import inet_aton
from typing import Any

import yaml


REPLICAS = 6
# Two tasks per start-first batch keep a six-replica rollout inside the window
# three replicas took one at a time; each batch needs two spare placement slots.
PARALLELISM = 2
# Placement needs at least three Ready eligible nodes before any rollout.
MIN_READY_NODES = 3
_CONFIG = yaml.safe_load(Path(__file__).with_name("config.yml").read_text())
LLM_PROVIDER = _CONFIG["llm"]["provider"]
HEALTHCHECK = {
    # A Redis outage must not restart every app replica and its browsers.
    "Test": ["CMD", "curl", "-f", "http://localhost:11235/health/live"],
    "Interval": 10_000_000_000,
    "Timeout": 5_000_000_000,
    "StartPeriod": 120_000_000_000,
    "Retries": 5,
}
NODE_CONSTRAINT = "node.labels.crawl4ai-eligible==true"


# Placement belongs to Dokploy. Accept the native hostname spread and optional
# one-per-node cap, but preserve the exact baseline policy during image updates.
PLACEMENT = {"Constraints": [NODE_CONSTRAINT]}
_CAPPED_PLACEMENT = {**PLACEMENT, "MaxReplicas": 1}
_SPREAD_PLACEMENT = {
    **PLACEMENT,
    "Preferences": [{"Spread": {"SpreadDescriptor": "node.hostname"}}],
}
PLACEMENTS = (
    PLACEMENT, _CAPPED_PLACEMENT, _SPREAD_PLACEMENT,
    {**_SPREAD_PLACEMENT, "MaxReplicas": 1},
    {**_SPREAD_PLACEMENT, "MaxReplicas": 2},
    {**_SPREAD_PLACEMENT, "MaxReplicas": 3},
)
RESOURCES = {
    "Reservations": {"NanoCPUs": 500_000_000, "MemoryBytes": 1_073_741_824},
    "Limits": {"NanoCPUs": 4_000_000_000, "MemoryBytes": 4_294_967_296},
}
DELAY_NS = 400_000_000_000
STOP_GRACE_NS = 390_000_000_000
TIMEOUT_SECONDS = 4_000
PUBLIC_PROOF_ATTEMPTS = REPLICAS * 8


def immutable_image(image: object) -> bool:
    return isinstance(image, str) and re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", image) is not None


def llm_base_url() -> str:
    url = os.environ.get("CRAWL4AI_LLM_BASE_URL", "").strip()
    if not url:
        raise ValueError("CRAWL4AI_LLM_BASE_URL is required")
    return url


def health_urls() -> tuple[str, ...]:
    urls = tuple(url.strip() for url in os.environ.get("CRAWL4AI_HEALTH_URLS", "").split(","))
    if not all(urls) or len(set(urls)) < 2:
        raise ValueError(
            "CRAWL4AI_HEALTH_URLS must contain at least two distinct comma-separated health URLs"
        )
    return urls


MIN_REDIS_SENTINELS = 3
_MASKED_SECRET_VALUES = frozenset({"[redacted]", "********", "REDACTED"})


def parse_sentinel_endpoints(raw: str) -> tuple[tuple[str, int], ...]:
    """Parse comma-separated host:port (or [ipv6]:port) Sentinel endpoints using stdlib only."""
    endpoints: list[tuple[str, int]] = []
    for entry in raw.split(","):
        item = entry.strip()
        if not item:
            continue
        if item.startswith("["):
            host, sep, rest = item[1:].partition("]")
            if not sep or not rest.startswith(":"):
                raise ValueError(f"Invalid REDIS_SENTINELS endpoint {item!r}")
            port_text = rest[1:]
        else:
            host, sep, port_text = item.rpartition(":")
            if not sep:
                raise ValueError(f"Invalid REDIS_SENTINELS endpoint {item!r}")
        host = host.strip()
        if not host or any(ch.isspace() for ch in host):
            raise ValueError(f"Invalid REDIS_SENTINELS host in {item!r}")
        try:
            port = int(port_text)
        except ValueError as exc:
            raise ValueError(f"Invalid REDIS_SENTINELS port in {item!r}") from exc
        if not (1 <= port <= 65535):
            raise ValueError(f"REDIS_SENTINELS port out of range in {item!r}")
        endpoints.append((host, port))
    return tuple(endpoints)


def _external_redis_host(host: str) -> bool:
    try:
        address = ip_address(host.removeprefix("[").removesuffix("]"))
    except ValueError:
        # The resolver also accepts shortened and nondecimal IPv4 literals.
        try:
            address = ip_address(inet_aton(host))
        except OSError:
            name = host.lower().rstrip(".")
            return bool(re.fullmatch(r"[a-z0-9_-]+(?:\.[a-z0-9_-]+)*", name)) and not (
                name == "localhost" or name.endswith(".localhost")
            )
    address = getattr(address, "ipv4_mapped", None) or address
    return not (address.is_loopback or address.is_unspecified)


RedisTarget = tuple[str, int, int] | tuple[frozenset[tuple[str, int]], str, int]


def redis_target(environment: str | list[str]) -> RedisTarget:
    values = _environment_values(environment)
    defaults = _CONFIG["redis"]
    raw_db = values.get("REDIS_DB", "")
    try:
        database = int(raw_db or defaults["db"])
    except ValueError as exc:
        raise ValueError("REDIS_DB must be a nonnegative integer") from exc
    if database < 0 or raw_db != raw_db.strip():
        raise ValueError("REDIS_DB must be a nonnegative integer")

    raw_sentinels = values.get("REDIS_SENTINELS", "").strip()
    master_name = values.get("REDIS_SENTINEL_MASTER", "").strip()
    redis_host = values.get("REDIS_HOST", "")
    if not raw_sentinels and not master_name:
        if not _external_redis_host(redis_host):
            raise ValueError("Crawl4AI requires a shared Redis target: configure Sentinel or an external REDIS_HOST")
        try:
            port = int(values.get("REDIS_PORT") or defaults["port"])
        except ValueError as exc:
            raise ValueError("REDIS_PORT must be a valid port") from exc
        if not 1 <= port <= 65535:
            raise ValueError("REDIS_PORT must be a valid port")
        return redis_host, port, database
    if not raw_sentinels or not master_name:
        raise ValueError("REDIS_SENTINELS and REDIS_SENTINEL_MASTER must be set together")
    endpoints = frozenset(parse_sentinel_endpoints(raw_sentinels))
    if len(endpoints) < MIN_REDIS_SENTINELS:
        raise ValueError("REDIS_SENTINELS must list at least three distinct host:port endpoints")
    if not all(_external_redis_host(host) for host, _ in endpoints):
        raise ValueError("REDIS_SENTINELS must name external hosts for a shared Redis target")
    if redis_host and redis_host not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("REDIS_HOST must not be set alongside REDIS_SENTINELS")
    password = values.get("REDIS_PASSWORD", "").strip()
    if not password or password in _MASKED_SECRET_VALUES:
        raise ValueError("REDIS_PASSWORD is missing or masked")
    return endpoints, master_name, database


def placement_capacity(ready_nodes: int, placement: dict[str, Any]) -> float:
    """Tasks the Ready eligible nodes can hold under the placement's per-node cap."""
    if ready_nodes < MIN_READY_NODES:
        return 0
    cap = placement.get("MaxReplicas")
    return ready_nodes * cap if cap else math.inf


def _labels(revision: str) -> dict[str, str]:
    return {
        "otel.logs.enabled": "true",
        "otel.service.name": "crawl4ai",
        "otel.deployment.environment.name": "production",
        "otel.service.version": revision,
    }


_REDIS_KEYS = {
    "REDIS_SENTINELS", "REDIS_SENTINEL_MASTER", "REDIS_HOST", "REDIS_PORT", "REDIS_DB",
    "REDIS_USERNAME", "REDIS_PASSWORD", "REDIS_SENTINEL_USERNAME", "REDIS_SENTINEL_PASSWORD",
}
_PROTECTED_KEYS = _REDIS_KEYS | {"LLM_PROVIDER", "LLM_BASE_URL", "LLM_API_KEY"}
_SAVED_REDIS_KEY = re.compile(r"[\s\ufeff]*(?:export[\s\ufeff]+)?(REDIS_[A-Z_]+)(?=[\s\ufeff=:]|$)")
_SAVED_QUOTED_VALUE = re.compile(
    r"""^[\s\ufeff]*(?:export[\s\ufeff]+)?[A-Za-z0-9_.-]+[\s\ufeff]*(?:=|:[\s\ufeff]+)[\s\ufeff]*"""
    r"""(['"`])(?:\\\1|(?!\1).)*\1""", re.MULTILINE | re.DOTALL,
)


def _environment_values(environment: Any) -> dict[str, str]:
    saved = isinstance(environment, str)
    if saved:
        text = environment.replace("\r\n", "\n").replace("\r", "\n")
        # A Redis-looking line inside someone else's quoted value is not an assignment.
        for quoted in _SAVED_QUOTED_VALUE.finditer(text):
            if any((match := _SAVED_REDIS_KEY.match(line)) and match[1] in _REDIS_KEYS
                   for line in quoted[0].split("\n")[1:]):
                raise ValueError("saved Redis settings must be outside quoted values on a plain KEY=value line")
        lines = text.split("\n")
    elif isinstance(environment, list) and all(isinstance(line, str) for line in environment):
        lines = environment
    else:
        raise ValueError("Crawl4AI environment is not configured")
    values = {}
    for line in lines:
        key, separator, value = line.partition("=")
        if saved:
            # Dokploy accepts export, whitespace and quoting. Refuse those spellings
            # for protected Redis settings rather than interpreting them differently.
            spelling = _SAVED_REDIS_KEY.match(line)
            if spelling and spelling[1] in _REDIS_KEYS and (
                key != spelling[1] or not separator or value != value.strip()
                or value.startswith(("'", '"', "`")) or "#" in value or "\ufeff" in value
            ):
                raise ValueError(f"{spelling[1]} must use a plain KEY=value line in the saved environment")
        if separator:
            if key in _PROTECTED_KEYS and key in values:
                raise ValueError(f"duplicate {key}")
            values[key] = value
    return values


def _verify_llm_environment(environment: Any) -> None:
    values = _environment_values(environment)
    if values.get("LLM_PROVIDER") != LLM_PROVIDER:
        raise ValueError("LLM_PROVIDER drifted")
    if values.get("LLM_BASE_URL") != llm_base_url():
        raise ValueError("LLM_BASE_URL drifted")
    if not values.get("LLM_API_KEY", "").strip():
        raise ValueError("LLM_API_KEY is empty")


def _rollout_policy(failure_action: str) -> dict[str, Any]:
    return {
        "Parallelism": PARALLELISM,
        "Delay": DELAY_NS,
        "FailureAction": failure_action,
        "Monitor": DELAY_NS,
        "MaxFailureRatio": 0,
        "Order": "start-first",
    }


_SLEEP_UNITS = {"s": 1, "m": 60, "h": 3_600, "d": 86_400}


# GNU sleep uses strtod: leading ASCII whitespace, decimal/exponent or hex
# numbers, optional lower-case unit, but no trailing whitespace. Infinite
# intervals parse but cannot fit a finite stop grace and are rejected below.
_SLEEP_INTERVAL = re.compile(
    r"[ \t\n\r\v\f]*([+-]?(?:"
    r"0[xX](?:[0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?|\.[0-9a-fA-F]+)(?:[pP][+-]?[0-9]+)?"
    r"|(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
    r"|[iI][nN][fF](?:[iI][nN][iI][tT][yY])?))([smhd])?"
)


def _parse_sleep_seconds(value: str) -> float:
    """Parse a finite GNU sleep interval, preserving fractional seconds.

    entrypoint.sh runs ``sleep "${CRAWL4AI_DRAIN_DELAY_SECONDS:-2}"``, so the
    deployed value reaches ``sleep`` as a single quoted argument. GNU sleep
    skips leading whitespace (a strtod artifact), then accepts one (optionally
    fractional) number with an optional single ``s``/``m``/``h``/``d`` suffix;
    trailing whitespace it rejects. Anything ``sleep`` would reject is rejected
    here too so the deploy fails loudly rather than silently falling back to the
    entrypoint literal. Falling back when the operator has set a value would
    undermeasure the real shutdown and let a rolling update SIGKILL a task
    mid-drain — the exact data-loss class the STOP_GRACE_NS gate exists to
    prevent.
    """
    # A bare leading '-' is parsed by sleep as an option, even for -0.
    match = None if value.startswith("-") else _SLEEP_INTERVAL.fullmatch(value)
    if match is None:
        raise ValueError(
            "CRAWL4AI_DRAIN_DELAY_SECONDS must be a number bash sleep accepts"
            f" (a number with an optional s/m/h/d suffix); got {value!r}"
        )
    number = match.group(1)
    try:
        seconds = (float.fromhex(number) if "0x" in number.lower() else float(number))
    except OverflowError as error:
        raise ValueError("CRAWL4AI_DRAIN_DELAY_SECONDS exceeds a finite drain budget") from error
    seconds *= _SLEEP_UNITS[match.group(2) or "s"]
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("CRAWL4AI_DRAIN_DELAY_SECONDS must have a finite nonnegative drain budget")
    return seconds


def _drain_budget_ns(environment: Any) -> int:
    """What PID 1 needs to shut down cleanly, read from the sources that own it.

    Swarm SIGKILLs a task the moment StopGracePeriod expires, so a stop grace
    shorter than supervisord's stop wait plus the entrypoint's pre-termination
    delay truncates the drain. Nothing tied STOP_GRACE_NS to either number.

    The delay is read from the deployed environment when it sets one: the
    literal in entrypoint.sh is only the fallback, and reading it alone would
    miss a value raised in the Dokploy console. The deployed value is parsed
    as the single GNU sleep interval the container's ``sleep`` honors — a
    number with an optional ``s``/``m``/``h``/``d`` suffix, fractional or not —
    so a value the container actually sleeps (``1m`` or ``31.5``) is what is
    measured, and a value that is set but unparseable fails the deploy loudly
    instead of being masked by the fallback literal.
    """
    here = Path(__file__).resolve().parent
    # The slowest program in the group bounds supervisord's own shutdown.
    stop_waits = re.findall(
        r"^stopwaitsecs=(\d+)\s*$", (here / "supervisord.conf").read_text(), re.MULTILINE
    )
    fallback = re.search(
        r"CRAWL4AI_DRAIN_DELAY_SECONDS:-(\d+)", (here / "entrypoint.sh").read_text()
    )
    if not stop_waits or not fallback:
        raise ValueError("container drain budget is no longer readable from its own sources")
    raw = _environment_values(environment).get("CRAWL4AI_DRAIN_DELAY_SECONDS", "")
    # Bash's ${VAR:-2} falls back only for unset or empty, not whitespace.
    if raw == "":
        drain = int(fallback.group(1))
    else:
        drain = _parse_sleep_seconds(raw)
    return max(int(value) for value in stop_waits) * 1_000_000_000 + math.ceil(drain * 1_000_000_000)


def _policy(application: dict[str, Any]) -> RedisTarget:
    if application.get("sourceType") != "docker":
        raise ValueError("Crawl4AI must remain a stock Dokploy Docker-image app")
    _verify_llm_environment(application.get("env"))
    target = redis_target(application.get("env") or "")
    if application.get("replicas") != REPLICAS:
        raise ValueError(f"Crawl4AI must keep {REPLICAS} replicas")
    if application.get("healthCheckSwarm") != HEALTHCHECK:
        raise ValueError("Crawl4AI admission healthcheck drifted")
    if application.get("placementSwarm") not in PLACEMENTS:
        raise ValueError("Crawl4AI placement drifted")
    if application.get("endpointSpecSwarm") != {"Mode": "vip", "Ports": []}:
        raise ValueError("Crawl4AI must use the native Swarm VIP")
    for field, action in (("updateConfigSwarm", "rollback"), ("rollbackConfigSwarm", "pause")):
        if application.get(field) != _rollout_policy(action):
            raise ValueError(f"{field} drifted")
    # Strictly greater: a grace equal to the budget leaves no room for the
    # SIGTERM itself to be delivered and observed.
    if STOP_GRACE_NS <= _drain_budget_ns(application.get("env")):
        raise ValueError("Crawl4AI stop grace no longer covers the container drain budget")
    if int(application.get("stopGracePeriodSwarm") or 0) != STOP_GRACE_NS:
        raise ValueError("Crawl4AI stop grace drifted")
    for field, expected in (
        ("cpuReservation", str(RESOURCES["Reservations"]["NanoCPUs"])),
        ("cpuLimit", str(RESOURCES["Limits"]["NanoCPUs"])),
        ("memoryReservation", str(RESOURCES["Reservations"]["MemoryBytes"])),
        ("memoryLimit", str(RESOURCES["Limits"]["MemoryBytes"])),
    ):
        if application.get(field) != expected:
            raise ValueError(f"Crawl4AI {field} drifted")
    return target


def _running_spec(
    spec: dict[str, Any],
    image: str,
    labels: dict[str, str],
    placements: tuple[dict[str, Any], ...] = PLACEMENTS,
) -> None:
    task = spec.get("TaskTemplate") or {}
    container = task.get("ContainerSpec") or {}
    # The record owns its labels; Dokploy stamps its own (dokploy.deployment.id
    # since the 2026-09-01 control-plane build) beside them, so require the
    # record's labels rather than exact equality.
    if container.get("Image") != image or not (
        labels.items() <= (container.get("Labels") or {}).items()
    ):
        raise ValueError("running artifact or labels differ from Dokploy")
    _verify_llm_environment(container.get("Env"))
    redis_target(container.get("Env") or [])
    if container.get("Healthcheck") != HEALTHCHECK:
        raise ValueError("running healthcheck drifted")
    if task.get("Placement") not in placements:
        raise ValueError("running placement drifted")
    if task.get("Resources") != RESOURCES:
        raise ValueError("running resources drifted")
    if container.get("StopGracePeriod", 0) != STOP_GRACE_NS:
        raise ValueError("running stop grace drifted")
    if spec.get("Mode") != {"Replicated": {"Replicas": REPLICAS}}:
        raise ValueError("running replica count drifted")
    for field, action in (("UpdateConfig", "rollback"), ("RollbackConfig", "pause")):
        if spec.get(field) != _rollout_policy(action):
            raise ValueError(f"running {field} drifted")
    endpoint = spec.get("EndpointSpec") or {}
    if endpoint.get("Mode") != "vip" or endpoint.get("Ports") not in (None, []):
        raise ValueError("running endpoint mode drifted")
