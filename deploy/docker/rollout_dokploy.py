"""Read and drive the stock Dokploy application record and its deployments."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import rollout_http
import rollout_policy


_TERMINAL_DEPLOYMENT_STATES = {"done", "error", "cancelled"}


def _deployments_idle(deployments: list[dict[str, Any]]) -> bool:
    return all(row["status"] in _TERMINAL_DEPLOYMENT_STATES for row in deployments)


def _queue_busy(base: str, api_key: str, application_id: str) -> bool:
    jobs = rollout_http._request_json(rollout_http._url(base, "deployment.queueList"), api_key)
    if not isinstance(jobs, list):
        raise ValueError("invalid Dokploy deployment queue response")
    return any(
        job["data"].get("applicationId") == application_id and job["state"] in {"waiting", "active"}
        for job in jobs
    )


def _write_release(
    base: str, api_key: str, application_id: str, application: dict[str, Any], image: str, revision: str,
) -> dict[str, Any]:
    labels = rollout_policy._labels(revision)
    rollout_http._post_json(
        f"{base.rstrip('/')}/api/application.update", api_key,
        {"applicationId": application_id, "dockerImage": image, "labelsSwarm": labels,
         "expectedDockerImage": application["dockerImage"], "expectedLabelsSwarm": application["labelsSwarm"]},
    )
    # Compare against what we wrote, not a fresh snapshot that may include an operator edit.
    return {**application, "dockerImage": image, "labelsSwarm": labels}


def _application(base: str, api_key: str, application_id: str) -> dict[str, Any]:
    application = rollout_http._request_json(
        rollout_http._url(base, "application.one", applicationId=application_id), api_key
    )
    if not isinstance(application, dict):
        raise ValueError("invalid application response")
    return application


def _deployments(base: str, api_key: str, application_id: str) -> list[dict[str, Any]]:
    for attempt in range(3):
        try:
            deployments = rollout_http._request_json(
                rollout_http._url(base, "deployment.all", applicationId=application_id), api_key
            )
            break
        except rollout_http.CurlError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    if not isinstance(deployments, list):
        raise ValueError("invalid deployment response")
    return deployments


def _wait_deployment(
    base: str,
    api_key: str,
    application_id: str,
    prior_ids: set[str],
    deployment_id: str,
    title: str,
    description: str,
    observe_update: Callable[[], object],
    *,
    deadline: float,
) -> dict[str, Any]:
    admitted = False
    while time.monotonic() < deadline:
        # Swarm can start (and erase the forward spec on rollback) before the
        # provider row is readable or terminal.
        try:
            observe_update()
            rows = _deployments(base, api_key, application_id)
        except rollout_http.CurlError:
            # The control plane returns 502 under load, and outlasting the
            # short read retry used to abandon a deployment that was already
            # running. The deadline above still bounds this wait, and an
            # unreadable deployment stays unproven either way.
            time.sleep(5)
            continue
        new = [row for row in rows if row.get("deploymentId") not in prior_ids]
        if new:
            owned = new[0]
            if len(new) != 1 or (owned.get("deploymentId"), owned.get("title"), owned.get("description")) != (
                deployment_id, title, description,
            ):
                raise RuntimeError("deployment submission is ambiguous; no second submission is allowed")
            if not admitted:
                admitted = True
                print("stock Dokploy deployment was admitted; waiting for processing", flush=True)
            if owned.get("status") in _TERMINAL_DEPLOYMENT_STATES:
                return owned
        time.sleep(5)
    if admitted:
        raise TimeoutError("stock Dokploy deployment did not finish after queue admission")
    raise TimeoutError("stock Dokploy deployment was not admitted from the queue")


def _record_converged(
    app: dict[str, Any], candidate: str, revision: str, placement: dict[str, Any]
) -> bool:
    return (
        app.get("dockerImage") == candidate
        and app.get("labelsSwarm") == rollout_policy._labels(revision)
        and app.get("placementSwarm") == placement
    )
