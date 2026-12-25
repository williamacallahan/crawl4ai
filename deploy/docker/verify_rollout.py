"""Deploy one immutable Crawl4AI image through stock Dokploy and Swarm."""

from __future__ import annotations

import json
import argparse
import os
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

import rollout_withdrawals as withdrawals
import rollout_dokploy
import rollout_evidence
import rollout_http
import rollout_policy
import rollout_tasks


def _deploy() -> None:
    health_urls = rollout_policy.health_urls()
    rollout_policy.llm_base_url()
    base = os.environ["DOKPLOY_URL"]
    api_key = os.environ["DOKPLOY_API_KEY"]
    application_id = os.environ["APPLICATION_ID"]
    revision = os.environ["GITHUB_SHA"]
    candidate = f"{os.environ['IMAGE']}@{os.environ['IMAGE_DIGEST']}"
    application = rollout_dokploy._application(base, api_key, application_id)
    app_name = str(application["appName"])
    # A native environment reload can outlive the CI build. Join its bounded
    # wait before capturing the baseline; never submit a competing update.
    deadline = time.monotonic() + rollout_policy.TIMEOUT_SECONDS
    state, _ = rollout_tasks._update_state(app_name)
    waited = False
    while state not in {"", "completed"}:
        if state not in {"updating", "rollback_started"}:
            if state in {"paused", "rollback_paused", "rollback_completed"}:
                print(f"prior Crawl4AI Swarm update ended in {state}; proving the running baseline", flush=True)
                break
            raise withdrawals.StateError(f"prior Crawl4AI Swarm update ended in {state}", state)
        if time.monotonic() >= deadline:
            raise TimeoutError("prior Crawl4AI Swarm update did not finish")
        if not waited:
            print("waiting for the prior native Crawl4AI Swarm update", flush=True)
            waited = True
        time.sleep(5)
        state, _ = rollout_tasks._update_state(app_name)
    if waited:
        application = rollout_dokploy._application(base, api_key, application_id)
    rollout_policy._policy(application)
    baseline = str(application.get("dockerImage", ""))
    baseline_labels = application.get("labelsSwarm")
    if "@sha256:" not in baseline or not isinstance(baseline_labels, dict):
        raise ValueError("stock Dokploy baseline is not immutable")
    baseline_revision = baseline_labels.get("otel.service.version")
    if not isinstance(baseline_revision, str) or not baseline_revision:
        raise ValueError("stock Dokploy baseline has no revision")
    # Nothing is in flight now, so a record that disagrees with the service is a
    # previous run's stranded candidate, not a live deploy. Repair it here.
    application = rollout_dokploy._heal_stranded_record(base, api_key, application_id, app_name, application)
    baseline = str(application.get("dockerImage", ""))
    baseline_labels = application.get("labelsSwarm")
    baseline_revision = (baseline_labels or {}).get("otel.service.version")
    if not isinstance(baseline_revision, str) or not baseline_revision:
        raise ValueError("stock Dokploy baseline has no revision")
    placement = application["placementSwarm"]
    running_spec = rollout_tasks._service_spec(app_name)
    rollout_policy._running_spec(running_spec, baseline, baseline_labels, placements=(placement,))
    rollout_dokploy._ensure_rollback_source(
        str(running_spec["TaskTemplate"]["ContainerSpec"]["Image"])
    )
    rollout_tasks._verify_redis(application.get("env"))
    rollout_tasks.verify_route(base, api_key, application_id, app_name)
    # Captured adjacent to its use: this snapshot decides which unconfirmable
    # predecessors the baseline may excuse.
    eligibility = rollout_tasks._eligible_nodes()
    eligible, ready = eligibility
    already_deployed = rollout_dokploy._record_converged(application, candidate, revision, placement)
    census = (
        f"{rollout_policy.REPLICAS} replicas, {len(ready)} Ready ({', '.join(sorted(ready)) or 'none'}), "
        f"not Ready: {', '.join(sorted(eligible - ready)) or 'none'}"
    )
    capacity = rollout_policy.placement_capacity(len(ready), placement)
    if not already_deployed and capacity < rollout_policy.REPLICAS:
        raise RuntimeError(f"not enough Ready eligible nodes to place every replica: {census}")
    # A per-node cap makes each start-first batch need its own spare slots.
    if not already_deployed and capacity < rollout_policy.REPLICAS + rollout_policy.PARALLELISM:
        raise RuntimeError(f"start-first needs a spare eligible node: {census}")
    baseline_proof = rollout_tasks._verify_tasks(
        app_name, baseline, baseline_revision, eligibility, False, placement
    )
    for url in health_urls:
        if not rollout_tasks._exact_health(rollout_http._request_json(f"{url}?baseline={uuid.uuid4()}"), baseline_revision):
            raise RuntimeError("public Crawl4AI baseline is not ready")
    while True:
        prior_deployments = rollout_dokploy._deployments(base, api_key, application_id)
        if all(
            row.get("status") in {"done", "error", "cancelled"}
            for row in prior_deployments
        ):
            break
        if not waited:
            raise RuntimeError("Crawl4AI already has a nonterminal Dokploy deployment")
        if time.monotonic() >= deadline:
            raise TimeoutError("prior Crawl4AI Dokploy deployment did not finish")
        time.sleep(5)
    # A rerun of an already-deployed revision has nothing to submit: Dokploy
    # makes no spec change for an image the record already carries, so it opens
    # no deployment row and the wait below would time out on a row that never
    # appears. The baseline proof above already ran against this same candidate,
    # so the proof below is the whole remaining job.
    deployment_id = None
    withdrawal_proof = None
    collector = None
    original_census = None
    if already_deployed:
        print("candidate is already deployed; proving it in place", flush=True)
    else:
        prior_ids = {str(row.get("deploymentId")) for row in prior_deployments}
        title = f"crawl4ai-{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}-{revision}"
        description = f"candidate={candidate};baseline={baseline}"
        current = rollout_dokploy._application(base, api_key, application_id)
        rollout_policy._policy(current)
        if (
            current.get("dockerImage") != baseline
            or current.get("labelsSwarm") != baseline_labels
            or current.get("placementSwarm") != placement
        ):
            raise RuntimeError("baseline metadata changed before submission")
        rollout_tasks.verify_route(base, api_key, application_id, app_name)
        original_census = withdrawals.census(app_name)
        collector = withdrawals.Withdrawals(
            app_name, baseline, Path(f"{rollout_tasks._task_proof_path()}.withdrawals.json"), rollout_policy.TIMEOUT_SECONDS
        )
        if collector.start() != original_census:
            raise RuntimeError("baseline task identity changed while arming withdrawal proof")
        rollout_policy._running_spec(rollout_tasks._service_spec(app_name), baseline, baseline_labels, placements=(placement,))
        if rollout_tasks._verify_tasks(app_name, baseline, baseline_revision, eligibility, False, placement) != baseline_proof:
            raise RuntimeError("baseline readiness changed while arming withdrawal proof")
        if withdrawals.ready_nodes() != collector.nodes:
            raise RuntimeError("eligible node coverage changed before candidate submission")
        current = rollout_dokploy._application(base, api_key, application_id)
        rollout_policy._policy(current)
        if (current.get("dockerImage") != baseline
                or current.get("labelsSwarm") != baseline_labels
                or current.get("placementSwarm") != placement):
            raise RuntimeError("baseline metadata changed while arming withdrawal proof")
        rollout_tasks.verify_route(base, api_key, application_id, app_name)
        _, prior_started_at = rollout_tasks._update_state(app_name)
        rollout_http._post_json(
            f"{base.rstrip('/')}/api/application.update",
            api_key,
            {
                "applicationId": application_id,
                "dockerImage": candidate,
                "labelsSwarm": rollout_policy._labels(revision),
                "placementSwarm": placement,
            },
        )
        updated = rollout_dokploy._application(base, api_key, application_id)
        rollout_policy._policy(updated)
        if not rollout_dokploy._record_converged(updated, candidate, revision, placement):
            raise RuntimeError("candidate metadata did not converge; no deploy was submitted")
        rollout_tasks.verify_route(base, api_key, application_id, app_name)
        # A failed response does not prove Dokploy did not accept the deployment.
        pending = Path(f"{os.environ['ROLLOUT_MONITOR_PATH']}.submission")
        pending.write_text(json.dumps({
            "title": title, "description": description, "priorStartedAt": prior_started_at,
        }), encoding="utf-8")
        try:
            rollout_http._post_json(
                f"{base.rstrip('/')}/api/application.deploy",
                api_key,
                {"applicationId": application_id, "title": title, "description": description},
            )
        except rollout_http.CurlError as error:
            print(f"Dokploy deploy response did not confirm submission: {error}; checking the deployment row", flush=True)

        forward_starts: dict[str, str] = {}

        def observe_update() -> tuple[str, str, str]:
            snapshot = rollout_tasks._update_snapshot(app_name)
            state, started_at, stamp = snapshot
            # Automatic rollback restores the old Spec and clears PreviousSpec,
            # but retains the forward update's exact StartedAt.
            if state in {"updating", "completed"} and stamp and started_at and started_at != prior_started_at:
                forward_starts.setdefault(stamp, started_at)
            return snapshot

        deployment = rollout_dokploy._wait_deployment(
            base, api_key, application_id, prior_ids, title, description, observe_update
        )
        deployment_id, provider_status = deployment["deploymentId"], deployment["status"]
        deadline = time.monotonic() + rollout_policy.TIMEOUT_SECONDS
        while True:
            state, started_at, stamp = observe_update()
            current_update = bool(started_at and started_at != prior_started_at)
            owned_update = current_update and forward_starts.get(deployment_id) == started_at and (
                stamp == deployment_id or state in {"rollback_started", "rollback_completed"}
            )
            if current_update and state in {"completed", "rollback_completed"}:
                if not owned_update:
                    raise RuntimeError("terminal Swarm update did not match the submitted deployment")
                pending.unlink()
                if state == "completed" and provider_status == "done":
                    break
            if provider_status != "done" and not (owned_update and state in {"updating", "rollback_started"}):
                raise withdrawals.StateError(f"stock Dokploy deployment ended in {provider_status}", provider_status)
            if current_update and state in {"paused", "rollback_paused", "rollback_completed"}:
                raise withdrawals.StateError(
                    f"Swarm update ended in {state}; manual reconciliation required", state
                )
            if time.monotonic() >= deadline:
                raise TimeoutError("Swarm update did not reach completed")
            time.sleep(5)
    final = rollout_dokploy._application(base, api_key, application_id)
    rollout_policy._policy(final)
    if not rollout_dokploy._record_converged(final, candidate, revision, placement):
        raise RuntimeError("foreign application metadata replaced the candidate")
    rollout_policy._running_spec(
        rollout_tasks._service_spec(app_name), candidate, rollout_policy._labels(revision), placements=(placement,)
    )
    eligibility = rollout_tasks._eligible_nodes()
    _, ready = eligibility
    if rollout_policy.placement_capacity(len(ready), placement) < rollout_policy.REPLICAS:
        raise RuntimeError("not enough Ready eligible nodes to place every replica")
    # Real rollouts require clean predecessor withdrawals. A no-op rerun
    # proves the live revision without attributing older withdrawals to this run.
    converged = not already_deployed
    drain_deadline = min(
        deadline,
        time.monotonic() + (rollout_policy.STOP_GRACE_NS / 1_000_000_000) + 30.0,
    )
    while True:
        try:
            task_proof = rollout_tasks._verify_tasks(
                app_name, candidate, revision, eligibility, converged, placement
            )
            break
        except rollout_tasks.PredecessorDrainPendingError:
            if not converged or time.monotonic() >= drain_deadline:
                raise
            time.sleep(5)
            eligibility = rollout_tasks._eligible_nodes()
            _, ready = eligibility
            if rollout_policy.placement_capacity(len(ready), placement) < rollout_policy.REPLICAS:
                raise RuntimeError("not enough Ready eligible nodes to place every replica")
    rollout_tasks.verify_route(base, api_key, application_id, app_name)
    public_instances = rollout_tasks._verify_public(revision, task_proof["instances"])
    post_public = rollout_dokploy._application(base, api_key, application_id)
    rollout_policy._policy(post_public)
    if not rollout_dokploy._record_converged(post_public, candidate, revision, placement):
        raise RuntimeError("candidate metadata changed during public proof")
    rollout_policy._running_spec(
        rollout_tasks._service_spec(app_name), candidate, rollout_policy._labels(revision), placements=(placement,)
    )
    rollout_tasks.verify_route(base, api_key, application_id, app_name)
    if rollout_tasks._verify_tasks(
        app_name, candidate, revision, eligibility, converged, placement
    ) != task_proof:
        raise RuntimeError("Crawl4AI task census changed during public proof")
    if collector is not None:
        withdrawal_proof = collector.finish(withdrawals.census(app_name))
    proof = {
        "revision": revision,
        "image": candidate,
        "baselineRevision": baseline_revision,
        "placement": placement,
        **task_proof,
        "publicInstances": public_instances,
        "withdrawals": withdrawal_proof,
        "baselineTasks": original_census,
        "rolloutSubmitted": not already_deployed,
    }
    rollout_tasks._task_proof_path().write_text(json.dumps(proof, separators=(",", ":")))
    print(
        json.dumps(
            {
                "deploymentId": deployment_id,
                **proof,
            },
            separators=(",", ":"),
        )
    )


def deploy() -> None:
    try:
        _deploy()
    finally:
        if "ROLLOUT_MONITOR_PATH" in os.environ:
            cleanup_withdrawals()


def cleanup_withdrawals() -> None:
    withdrawals.cleanup(Path(f"{rollout_tasks._task_proof_path()}.withdrawals.json"))


def _public_failure(command: str, error: Exception) -> str:
    """Name the failure class for the public CI log without estate data.

    The verifier check is the innermost frame of this package. The message is
    shown only when it appears verbatim as a source literal: an interpolated
    message can carry node names, image digests, or curl's host diagnosis.
    """
    frames = traceback.extract_tb(error.__traceback__)
    own = [frame for frame in frames if Path(frame.filename).parent == Path(__file__).parent]
    fields = [
        f"command={command}",
        f"check={own[-1].name if own else 'unknown'}",
        f"error={type(error).__name__}",
    ]
    if isinstance(error, withdrawals.StateError):
        fields.append(f"state={error.state}")
    exit_code = (
        error.curl_exit if isinstance(error, rollout_http.CurlError)
        else error.returncode if isinstance(error, subprocess.CalledProcessError)
        else error.exit_code if isinstance(error, (withdrawals.StateError, withdrawals.DockerCommandError))
        else None
    )
    if exit_code is not None:
        fields.append(f"exit={exit_code}")
    message = json.dumps(str(error))
    raised_here = bool(own) and own[-1] is frames[-1]
    if raised_here and message in Path(frames[-1].filename).read_text():
        fields.append(f"reason={message}")
    return "rollout failure: " + " ".join(fields)


def main() -> None:
    commands = {
        "deploy": deploy, "monitor": rollout_evidence.monitor,
        "evidence": rollout_evidence.evidence, "cleanup-withdrawals": cleanup_withdrawals,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name in commands:
        subcommands.add_parser(name)
    command = parser.parse_args().command
    try:
        commands[command]()
    except Exception as error:
        if isinstance(error, subprocess.CalledProcessError):
            # The workflow retains this log privately and publishes only the
            # summary below. repr keeps captured newlines out of that prefix.
            print(f"subprocess stdout={error.stdout!r} stderr={error.stderr!r}", file=sys.stderr)
        try:
            line = _public_failure(command, error)
        except Exception:
            line = f"rollout failure: command={command} error={type(error).__name__}"
        print(line, file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    main()
