"""Public rollout monitor and final replica evidence for one deployment."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import uuid
from pathlib import Path
from threading import Event
from typing import Any

import rollout_http
import rollout_policy
import rollout_tasks


MAX_CONSECUTIVE_READINESS_FAILURES = 3
MAX_READINESS_FAILURE_RATE = 0.001


def _admitted_miss(sample: dict[str, Any]) -> bool:
    """A readiness miss is an HTTP 503 whose own payload names a revision and
    instance, with a verified probe echo. Timeouts and every other status are
    not readiness evidence."""
    return (
        sample.get("http_status") == 503
        and not sample.get("correlation_error")
        and not sample.get("timing_error")
        and bool(sample.get("revision"))
        and bool(sample.get("instance"))
    )


def assess_samples(samples: list[dict[str, Any]]) -> tuple[int, int]:
    """Return (successes, admitted misses); fail on any other non-ok sample, on
    three consecutive misses from one route, or on more than 0.1% misses."""
    streaks: dict[str, int] = {}
    misses = 0
    for sample in samples:
        key = str(sample.get("url"))
        if sample.get("ok"):
            streaks[key] = 0
            continue
        if not _admitted_miss(sample):
            raise RuntimeError("public rollout monitor recorded a non-readiness failure")
        misses += 1
        streaks[key] = streaks.get(key, 0) + 1
        if streaks[key] >= MAX_CONSECUTIVE_READINESS_FAILURES:
            raise RuntimeError(
                f"public rollout monitor recorded {streaks[key]} consecutive readiness failures"
            )
    if misses > len(samples) * MAX_READINESS_FAILURE_RATE:
        raise RuntimeError(f"public rollout monitor recorded {misses} failures in {len(samples)} samples")
    return len(samples) - misses, misses


def monitor(armed: Event, stop: Event, revision: str | None) -> None:
    health_urls = rollout_policy.health_urls()
    evidence = Path(os.environ["ROLLOUT_MONITOR_PATH"])
    evidence.parent.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    first_round = True
    with evidence.open("w", encoding="utf-8") as output:
        while not stop.is_set():
            for url in health_urls:
                probe_id = str(uuid.uuid4())
                started_at = time.time()
                started_monotonic = time.monotonic()
                probe: dict[str, Any] = {"probe_id": probe_id}
                try:
                    health = rollout_http._request_json(f"{url}?rollout={probe_id}", probe=probe)
                    if (
                        health.get("revision") == revision
                        and not probe.get("correlation_verified")
                    ):
                        probe.setdefault("correlation_error", "candidate probe echo missing")
                    sample = {
                        "ok": (
                            rollout_tasks._exact_health(health)
                            and not probe.get("correlation_error")
                            and not probe.get("timing_error")
                        ),
                        "revision": health.get("revision"),
                        "instance": health.get("instance"),
                    }
                except rollout_http.HttpStatusError as error:
                    payload = error.payload if isinstance(error.payload, dict) else {}
                    if payload.get("revision") == revision and not probe.get("correlation_verified"):
                        probe.setdefault("correlation_error", "candidate probe echo missing")
                    sample = {
                        "ok": False,
                        "error": "HttpStatusError",
                        "curl_exit": 22,
                        "http_status": error.status,
                        "revision": payload.get("revision"),
                        "instance": payload.get("instance"),
                    }
                except subprocess.TimeoutExpired:
                    sample = {
                        "ok": False,
                        "error": "TimeoutExpired: curl wrapper exceeded 20 seconds",
                        "curl_exit": None,
                    }
                except Exception as error:
                    sample = {
                        "ok": False,
                        "error": (
                            re.sub(r"https?://\S+", "<url>", f"CurlError: {error}")[:300]
                            if isinstance(error, rollout_http.CurlError)
                            else type(error).__name__
                        ),
                        "curl_exit": getattr(error, "curl_exit", None),
                    }
                sample.update({
                    "url": url,
                    "started_at": started_at,
                    "started_monotonic": started_monotonic,
                    "timestamp": time.time(),
                    "elapsed_ms": round((time.monotonic() - started_monotonic) * 1_000, 3),
                    **probe,
                })
                samples.append(sample)
                output.write(json.dumps(sample, separators=(",", ":")) + "\n")
                output.flush()
            if first_round:
                if any(not row["ok"] for row in samples):
                    raise RuntimeError("public rollout baseline is not ready")
                armed.set()
                first_round = False
            stop.wait(0.5)
    assess_samples(samples)


def evidence(proof: dict[str, Any]) -> None:
    health_urls = set(rollout_policy.health_urls())
    rows = [
        json.loads(line)
        for line in Path(os.environ["ROLLOUT_MONITOR_PATH"]).read_text(encoding="utf-8").splitlines()
    ]
    if not rows:
        raise RuntimeError("public rollout evidence contains no samples")
    successes, misses = assess_samples(rows)
    revision, baseline = proof["revision"], proof["baselineRevision"]
    expected = set(proof["instances"])
    predecessors = set(proof["baselineInstances"])
    observed_urls = set()
    for row in rows:
        observed_revision = row.get("revision")
        instance = row.get("instance")
        if observed_revision not in {baseline, revision}:
            raise RuntimeError("public rollout evidence contains a foreign revision")
        if observed_revision == baseline and instance in predecessors and (baseline != revision or instance not in expected):
            # A recycle serves the same revision from both task generations.
            if row["started_monotonic"] >= proof["finalProofStarted"]:
                raise RuntimeError("public rollout monitor reached a predecessor after final proof started")
            continue
        if proof["deploymentId"] is None and observed_revision == revision and row["started_monotonic"] < proof["finalProofStarted"]:
            # A rerun submits nothing; until the last predecessor drained, ingress could still reach it.
            continue
        if observed_revision != revision or instance not in expected:
            raise RuntimeError("public rollout evidence contains an unknown task instance")
        if row.get("ok") and row.get("correlation_verified"):
            observed_urls.add(row.get("url"))
    if not health_urls <= observed_urls:
        raise RuntimeError("each public domain must observe the candidate revision in the rollout monitor")
    print(json.dumps({"publicSuccesses": successes, "publicFailures": misses, **proof}), flush=True)
