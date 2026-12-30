"""Deploy or recycle one immutable Crawl4AI image through Dokploy."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from threading import Event

import rollout_dokploy
import rollout_evidence
import rollout_http
import rollout_policy
import rollout_tasks


JOB_TIMEOUT_MINUTES = 75


class RolloutStateError(RuntimeError):
    def __init__(self, state: str):
        super().__init__(f"Crawl4AI rollout ended in {state}")
        self.state = state


def _wait_idle(base, api_key, application_id, app_name, deadline, *, recycle, census=None):
    waiting_for = None
    while True:
        held = rollout_tasks._maintenance_held(base, api_key)
        if not held and census is not None and time.monotonic() < deadline:
            try:
                census()
            except (ValueError, RuntimeError):
                # A drain can invalidate a read in progress. Discard that pass only while maintenance is held.
                held = rollout_tasks._maintenance_held(base, api_key)
                if not held:
                    raise
        reason = "fleet maintenance"
        if not held:
            # Dokploy also returns an empty inspect for daemon errors. Require a
            # readable service before treating the maintenance lookup as clear.
            service = rollout_tasks._service(base, api_key, app_name)
            state, _, _ = rollout_tasks._update_snapshot(service)
            active = state in {"updating", "rollback_started"}
            if recycle and state in {"updating", "rollback_started", "paused", "rollback_paused"}:
                raise RuntimeError("Crawl4AI cannot recycle while a Swarm update is active or paused")
            if not active and state not in {"", "completed", "paused", "rollback_paused", "rollback_completed"}:
                raise RuntimeError("Crawl4AI Swarm update state is not recognized")
            reason = "prior Swarm update"
            if not active:
                # Unkeyed jobs enter the provider queue before they have a deployment row.
                queued = rollout_dokploy._queue_busy(base, api_key, application_id)
                deployments = rollout_dokploy._deployments(base, api_key, application_id)
                if not queued and rollout_dokploy._deployments_idle(deployments):
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Crawl4AI rollout budget expired before submission")
                    if not rollout_tasks._maintenance_held(base, api_key):
                        return service, deployments
                    held = True
                    reason = "fleet maintenance"
                else:
                    if recycle:
                        raise RuntimeError("Crawl4AI cannot recycle while a Dokploy deployment is queued or active")
                    reason = "prior Dokploy deployment"
        if time.monotonic() >= deadline:
            if held:
                raise TimeoutError("Crawl4AI fleet maintenance did not release its config before the rollout deadline")
            raise TimeoutError("prior Crawl4AI deployment or Swarm update did not finish")
        if reason != waiting_for:
            print(f"Waiting for {reason} before the Crawl4AI rollout.", flush=True)
            waiting_for = reason
        time.sleep(5)


def _submit(base, api_key, application_id, prior_ids, prior_started_at, baseline, candidate, revision, app_name, deadline):
    key = f"crawl4ai-{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    deployment_id = f"application-{application_id}-{key}"
    title = f"{key}-{revision}"
    description = f"candidate={candidate};baseline={baseline}"
    try:
        reply = rollout_http._post_json(
            f"{base.rstrip('/')}/api/application.deploy", api_key,
            {"applicationId": application_id, "title": title, "description": description,
             "idempotencyKey": key, "expectedDockerImage": candidate,
             "expectedLabelsSwarm": rollout_policy._labels(revision)},
        )
    except (rollout_http.CurlError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
        # 409 is the image or label condition, checked before Dokploy records a deployment: no row will ever come.
        if isinstance(error, rollout_http.HttpStatusError) and error.status == 409:
            raise RuntimeError("Crawl4AI image or labels changed before submission") from error
        print(f"Dokploy deploy response did not confirm submission ({type(error).__name__}); checking the deployment row",
              flush=True)
    else:
        if not isinstance(reply, dict) or reply.get("deploymentId") != deployment_id:
            raise RuntimeError("Dokploy did not return the expected deployment ID")

    forward_starts: dict[str, str] = {}

    def observe_update() -> tuple[str, str, str]:
        snapshot = rollout_tasks._update_snapshot(rollout_tasks._service(base, api_key, app_name))
        state, started_at, stamp = snapshot
        if state in {"updating", "completed"} and stamp and started_at and started_at != prior_started_at:
            forward_starts.setdefault(stamp, started_at)
        return snapshot

    deployment = rollout_dokploy._wait_deployment(
        base, api_key, application_id, prior_ids, deployment_id, title, description, observe_update, deadline=deadline,
    )
    provider_status = deployment["status"]
    while True:
        state, started_at, stamp = observe_update()
        fresh = bool(started_at and started_at != prior_started_at)
        owned = fresh and forward_starts.get(deployment_id) == started_at and (
            stamp == deployment_id or state.startswith("rollback_")
        )
        if fresh and state in {"paused", "rollback_paused", "rollback_completed"}:
            raise RolloutStateError(state)
        if fresh and state == "completed":
            if not owned:
                raise RuntimeError("terminal Swarm update did not match the submitted deployment")
            if provider_status == "done":
                return deployment_id, started_at
        if provider_status != "done" and not (owned and state in {"updating", "rollback_started"}):
            raise RolloutStateError(provider_status)
        if time.monotonic() >= deadline:
            raise TimeoutError("Swarm update did not reach completed")
        time.sleep(5)


def _deploy(base, api_key, application_id, service, prior_rows, deadline, *, admission_deadline, recycle: bool) -> dict:
    app = rollout_dokploy._application(base, api_key, application_id)
    app_name = service["Spec"]["Name"]
    if app["appName"] != app_name:
        raise RuntimeError("Crawl4AI application changed its Swarm service identity")
    saved_redis = rollout_policy._policy(app)
    placement = app["placementSwarm"]
    running = service["Spec"]["TaskTemplate"]["ContainerSpec"]
    baseline_redis = rollout_policy.redis_target(running["Env"])
    if saved_redis != baseline_redis:
        raise RuntimeError("Crawl4AI saved Redis target differs from the running service")
    baseline = running["Image"]
    baseline_revision = running["Labels"]["otel.service.version"]
    if not rollout_policy.immutable_image(baseline) or not rollout_policy.immutable_image(app.get("dockerImage")):
        raise ValueError("Crawl4AI baseline image is not immutable")
    if not isinstance(baseline_revision, str) or not baseline_revision:
        raise ValueError("Crawl4AI baseline has no revision")
    candidate = baseline if recycle else f"{os.environ['IMAGE']}@{os.environ['IMAGE_DIGEST']}"
    revision = baseline_revision if recycle else os.environ["GITHUB_SHA"]
    if not rollout_policy.immutable_image(candidate) or not revision:
        raise ValueError("Crawl4AI candidate has no immutable image or revision")
    converged = rollout_dokploy._record_converged(app, baseline, baseline_revision, placement)
    if recycle and not converged:
        raise RuntimeError("Crawl4AI cannot recycle while its application record differs from the running release")
    submit = recycle or (baseline, baseline_revision) != (candidate, revision)
    prior_ids = {row["deploymentId"] for row in prior_rows}

    def recheck(expected, *, census=None):
        while True:
            before, rows = _wait_idle(base, api_key, application_id, app_name, admission_deadline,
                                      recycle=recycle, census=census)
            if (before["ID"], before["Version"]) != (service["ID"], service["Version"]) or {
                row["deploymentId"] for row in rows
            } != prior_ids:
                raise RuntimeError("Crawl4AI deployment or service changed before submission")
            current = rollout_dokploy._application(base, api_key, application_id)
            # Both write endpoints already compare image and labels atomically.
            if current | {key: expected[key] for key in ("dockerImage", "labelsSwarm")} != expected:
                raise RuntimeError("Crawl4AI metadata changed before submission")
            if not rollout_tasks._maintenance_held(base, api_key):
                if time.monotonic() >= admission_deadline:
                    raise TimeoutError("Crawl4AI rollout budget expired before submission")
                return before

    baseline_proof: dict = {}
    if submit or not converged:
        baseline_proof = rollout_tasks.prove(base, api_key, application_id, service, baseline, baseline_revision,
                                             placement, spare_slots=rollout_policy.PARALLELISM if submit else 0)
    if not recycle and not converged:
        recheck(app)
        print("Healing the idle application record to the running release.", flush=True)
        app = rollout_dokploy._write_release(base, api_key, application_id, app, baseline, baseline_revision)
    deployment_id = None
    if submit:
        if not recycle:
            recheck(app)
            app = rollout_dokploy._write_release(base, api_key, application_id, app, candidate, revision)

        def admission_census():
            ready = rollout_tasks._eligible_nodes(base, api_key)
            if rollout_policy.placement_capacity(len(ready), placement) < rollout_policy.REPLICAS + rollout_policy.PARALLELISM:
                raise RuntimeError("Crawl4AI lacks spare Ready eligible slots for start-first")
            before_tasks = rollout_tasks._verify_tasks(base, api_key, service, baseline, baseline_revision, ready, placement)
            if any(baseline_proof[key] != observed for key, observed in before_tasks.items()):
                raise RuntimeError("Crawl4AI baseline tasks changed before submission")
            rollout_tasks.verify_route(base, api_key, application_id, app_name)

        before = recheck(app, census=admission_census)
        _, prior_started_at, _ = rollout_tasks._update_snapshot(before)
        deployment_id, started_at = _submit(
            base, api_key, application_id, prior_ids, prior_started_at, baseline, candidate, revision, app_name, deadline,
        )
        service = rollout_tasks._service(base, api_key, app_name)
        if rollout_tasks._update_snapshot(service) != ("completed", started_at, deployment_id):
            raise RuntimeError("Crawl4AI Swarm update changed before final proof")
    rollout_tasks.wait_for_predecessors(base, api_key, app_name, service["ID"], deadline=deadline)
    final_proof_started = time.monotonic()
    task_proof = rollout_tasks.prove(base, api_key, application_id, service, candidate, revision, placement)
    if submit and set(task_proof["tasks"]) & set(baseline_proof["tasks"]):
        raise RuntimeError("Crawl4AI did not replace every baseline task")
    final = rollout_dokploy._application(base, api_key, application_id)
    final_redis = rollout_policy._policy(final)
    if not rollout_dokploy._record_converged(final, candidate, revision, placement):
        raise RuntimeError("foreign application metadata replaced the candidate")
    if final_redis != baseline_redis or rollout_policy.redis_target(
        service["Spec"]["TaskTemplate"]["ContainerSpec"]["Env"]
    ) != baseline_redis:
        raise RuntimeError("Crawl4AI final Redis target differs from the original service")
    proof = {
        "deploymentId": deployment_id, "image": candidate, "revision": revision,
        "baselineRevision": baseline_revision, "baselineInstances": (baseline_proof or task_proof)["instances"],
        "finalProofStarted": final_proof_started, **task_proof,
    }
    rollout_tasks._task_proof_path().write_text(json.dumps(proof), encoding="utf-8")
    return proof


def _run(*, recycle: bool) -> None:
    rollout_policy.health_urls()
    rollout_policy.llm_base_url()
    base = os.environ["DOKPLOY_URL"]
    api_key = os.environ["DOKPLOY_API_KEY"]
    application_id = os.environ["APPLICATION_ID"]
    # The runner timeout includes setup; reserve time for the monitor to finish and print evidence.
    job_remaining = int(os.environ["ROLLOUT_JOB_STARTED_AT"]) + JOB_TIMEOUT_MINUTES * 60 - time.time()
    deadline = time.monotonic() + job_remaining - 45
    admission_deadline = deadline - rollout_policy.TIMEOUT_SECONDS
    app = rollout_dokploy._application(base, api_key, application_id)
    service, prior_rows = _wait_idle(base, api_key, application_id, app["appName"], admission_deadline, recycle=recycle)
    armed, stop = Event(), Event()
    with ThreadPoolExecutor(max_workers=1) as worker:
        monitor = worker.submit(rollout_evidence.monitor, armed, stop, None if recycle else os.environ.get("GITHUB_SHA"))
        try:
            monitor_start_deadline = min(admission_deadline, time.monotonic() + 45)
            while not armed.wait(0.5):
                if monitor.done():
                    monitor.result()
                if time.monotonic() >= monitor_start_deadline:
                    raise TimeoutError("Crawl4AI public rollout monitor did not start")
            proof = _deploy(base, api_key, application_id, service, prior_rows, deadline,
                            admission_deadline=admission_deadline, recycle=recycle)
        finally:
            stop.set()
        monitor.result()
    rollout_evidence.evidence(proof)


def _public_failure(command: str, error: Exception) -> str:
    """Name the failing check without publishing private diagnostics."""
    frames = traceback.extract_tb(error.__traceback__)
    own = [frame for frame in frames if Path(frame.filename).parent == Path(__file__).parent]
    fields = [f"command={command}", f"check={own[-1].name if own else 'unknown'}", f"error={type(error).__name__}"]
    if isinstance(error, RolloutStateError):
        fields.append(f"state={error.state}")
    if isinstance(error, rollout_http.CurlError):
        fields.append(f"exit={error.curl_exit}")
    message = json.dumps(str(error))
    if own and own[-1] is frames[-1] and message in Path(frames[-1].filename).read_text():
        fields.append(f"reason={message}")
    return "rollout failure: " + " ".join(fields)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("deploy", "recycle"))
    command = parser.parse_args().command
    try:
        with redirect_stdout(sys.stderr):
            _run(recycle=command == "recycle")
    except Exception as error:
        try:
            line = _public_failure(command, error)
        except Exception:
            line = f"rollout failure: command={command} error={type(error).__name__}"
        print(line, flush=True)
        raise


if __name__ == "__main__":
    main()
