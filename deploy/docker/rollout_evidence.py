"""Public rollout monitor and final replica evidence for one deployment."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import rollout_withdrawals as withdrawals
import rollout_dokploy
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


def monitor() -> None:
    health_urls = rollout_policy.health_urls()
    evidence = Path(os.environ["ROLLOUT_MONITOR_PATH"])
    armed = Path(os.environ["ROLLOUT_MONITOR_ARMED_PATH"])
    stop = Path(os.environ["ROLLOUT_MONITOR_STOP_PATH"])
    evidence.parent.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    first_round = True
    with evidence.open("a") as output:
        while not stop.exists():
            for url in health_urls:
                probe_id = str(uuid.uuid4())
                started_at = time.time()
                started_monotonic = time.monotonic()
                probe: dict[str, Any] = {"probe_id": probe_id}
                try:
                    health = rollout_http._request_json(f"{url}?rollout={probe_id}", probe=probe)
                    if (
                        health.get("revision") == os.environ.get("GITHUB_SHA")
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
                    if payload.get("revision") == os.environ.get("GITHUB_SHA") and not probe.get("correlation_verified"):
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
                armed.touch()
                first_round = False
            time.sleep(0.5)
    assess_samples(samples)


def evidence() -> None:
    health_urls = set(rollout_policy.health_urls())
    rollout_policy.llm_base_url()
    rows = [
        json.loads(line)
        for line in Path(os.environ["ROLLOUT_MONITOR_PATH"])
        .read_text()
        .splitlines()
        if line
    ]
    if not rows:
        raise RuntimeError("public rollout evidence contains a failure")
    successes, misses = assess_samples(rows)
    revision = os.environ["GITHUB_SHA"]
    task_proof = json.loads(rollout_tasks._task_proof_path().read_text())
    expected = set(task_proof.get("instances", []))
    public_instances = task_proof.get("publicInstances") or {}
    baseline_revision = task_proof.get("baselineRevision")
    if (
        task_proof.get("revision") != revision
        or not isinstance(baseline_revision, str)
        or not baseline_revision
        or len(expected) != rollout_policy.REPLICAS
    ):
        raise RuntimeError("authoritative task proof does not match the candidate")
    if set(public_instances) != health_urls or any(
        set(public_instances.get(url, [])) != expected for url in health_urls
    ):
        raise RuntimeError("each public domain must observe every authoritative task")
    base = os.environ["DOKPLOY_URL"]
    api_key = os.environ["DOKPLOY_API_KEY"]
    application_id = os.environ["APPLICATION_ID"]
    application = rollout_dokploy._application(base, api_key, application_id)
    rollout_policy._policy(application)
    image = str(task_proof.get("image", ""))
    placement = task_proof.get("placement")
    if not rollout_dokploy._record_converged(application, image, revision, placement):
        raise RuntimeError("candidate metadata changed before final evidence")
    app_name = str(application["appName"])
    rollout_policy._running_spec(
        rollout_tasks._service_spec(app_name), image, rollout_policy._labels(revision), placements=(placement,)
    )
    rollout_tasks.verify_route(base, api_key, application_id, app_name)
    eligibility = rollout_tasks._eligible_nodes()
    recorded_task_proof = {
        key: task_proof.get(key) for key in ("tasks", "nodes", "instances")
    }
    # The proof file's baselineRevision records whether this run was a no-op
    # rerun (candidate already the baseline, so baselineRevision == revision)
    # or a real start-first rollout (a different baseline). Only a real rollout
    # owes the strict converged proof; a no-op re-proves the live SHA in place.
    converged = task_proof.get("rolloutSubmitted", baseline_revision != revision)
    if converged:
        journal = task_proof.get("withdrawals")
        if not isinstance(journal, dict):
            raise RuntimeError("real rollout has no exact withdrawal journal")
        current_census = withdrawals.census(app_name)
        withdrawals.validate(journal, app_name, task_proof.get("baselineTasks"), current_census)
        if (
            sorted(task["task"][:12] for task in current_census) != sorted(task_proof["tasks"])
            or sorted(task["container"][:12] for task in current_census) != sorted(task_proof["instances"])
            or set(withdrawals.ready_nodes()) != set(journal["nodes"])
        ):
            raise RuntimeError("saved withdrawal journal differs from the candidate census")
    if rollout_tasks._verify_tasks(
        app_name, image, revision, eligibility, converged, placement
    ) != recorded_task_proof:
        raise RuntimeError("Crawl4AI task census changed before final evidence")
    current_public_instances = rollout_tasks._verify_public(revision, sorted(expected))
    rollout_tasks.verify_route(base, api_key, application_id, app_name)
    if rollout_tasks._verify_tasks(
        app_name, image, revision, eligibility, converged, placement
    ) != recorded_task_proof:
        raise RuntimeError("Crawl4AI task census changed during final evidence")
    observed_urls = set()
    for row in rows:
        observed_revision = row.get("revision")
        if observed_revision not in {baseline_revision, revision}:
            raise RuntimeError("public rollout evidence contains a foreign revision")
        if observed_revision != revision:
            continue
        if row.get("instance") not in expected:
            raise RuntimeError("public rollout evidence contains an unknown candidate instance")
        if row.get("ok"):
            observed_urls.add(row.get("url"))
    if not health_urls <= observed_urls:
        raise RuntimeError("each public domain must observe the candidate revision")
    print(
        json.dumps(
            {
                "publicSuccesses": successes,
                "publicFailures": misses,
                "publicInstances": current_public_instances,
            },
            separators=(",", ":"),
        )
    )
