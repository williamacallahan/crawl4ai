import copy
import json

import pytest

import rollout_policy
import rollout_http
import rollout_tasks
import rollout_dokploy
import verify_rollout as rollout
from conftest import BASELINE, CANDIDATE, ELIGIBLE_NODES, INSTANCES, REVISION, _deploy_env, application, health, service_spec, task_proof


PRIOR_UPDATE_STARTED = "2026-10-21T10:00:00.123456789Z"
CURRENT_UPDATE_STARTED = "2026-10-21T10:00:01.123456789Z"


def test_deploy_treats_an_absent_update_status_as_terminal(monkeypatch):
    # Docker reports no UpdateStatus for a service that was never updated or
    # was recreated. Refusing there strands every later deploy.
    _deploy_env(monkeypatch)
    monkeypatch.setattr(rollout_dokploy, "_application", lambda *_args: application())
    monkeypatch.setattr(rollout_tasks, "_service_spec", lambda _name: service_spec())
    monkeypatch.setattr(rollout_http, "_post_json", lambda *_args: pytest.fail("no write may happen"))
    monkeypatch.setattr(
        rollout_tasks, "_verify_redis", lambda *_args: (_ for _ in ()).throw(SystemExit("gate passed"))
    )

    monkeypatch.setattr(rollout_tasks, "_update_state", lambda _name: ("", ""))
    with pytest.raises(SystemExit, match="gate passed"):
        rollout.deploy()


@pytest.mark.parametrize("active_state", ["updating", "rollback_started"])
def test_deploy_waits_for_a_prior_native_update_before_reading_baseline(monkeypatch, active_state):
    _deploy_env(monkeypatch)
    states = iter([(state, PRIOR_UPDATE_STARTED) for state in [active_state, active_state, "completed"]])
    snapshots = iter([{"appName": application()["appName"]}, application()])
    monkeypatch.setattr(rollout_dokploy, "_application", lambda *_args: next(snapshots))
    monkeypatch.setattr(rollout_tasks, "_service_spec", lambda _name: service_spec())
    monkeypatch.setattr(rollout_http, "_post_json", lambda *_args: pytest.fail("no write may happen"))
    monkeypatch.setattr(rollout_tasks, "_update_state", lambda _name: next(states))
    monkeypatch.setattr(rollout.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        rollout_tasks, "_verify_redis", lambda *_args: (_ for _ in ()).throw(SystemExit("baseline accepted"))
    )
    with pytest.raises(SystemExit, match="baseline accepted"):
        rollout.deploy()


@pytest.mark.parametrize("active_state", ["updating", "rollback_started"])
def test_deploy_times_out_a_prior_native_update_without_writing(monkeypatch, capsys, active_state):
    _deploy_env(monkeypatch)
    clock = iter([0, 0, 11])
    monkeypatch.setattr(rollout_policy, "TIMEOUT_SECONDS", 10)
    monkeypatch.setattr(rollout_dokploy, "_application", lambda *_args: application())
    monkeypatch.setattr(rollout_http, "_post_json", lambda *_args: pytest.fail("no write may happen"))
    monkeypatch.setattr(rollout_tasks, "_update_state", lambda _name: (active_state, PRIOR_UPDATE_STARTED))
    monkeypatch.setattr(rollout.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(rollout.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(rollout.sys, "argv", ["verify_rollout.py", "deploy"])
    with pytest.raises(TimeoutError, match="prior Crawl4AI Swarm update did not finish"):
        rollout.main()
    assert capsys.readouterr().err == (
        "rollout failure: command=deploy check=_deploy error=TimeoutError "
        'reason="prior Crawl4AI Swarm update did not finish"\n'
    )


def _wire_update_outcome(monkeypatch, tmp_path, prior_state="completed"):
    state = application()
    events = []
    submitted = {"value": False}
    _deploy_env(monkeypatch)
    monkeypatch.setenv("ROLLOUT_MONITOR_PATH", str(tmp_path / "monitor.jsonl"))
    monkeypatch.setattr(rollout_dokploy, "_application", lambda *_args: copy.deepcopy(state))

    def deployments(*_args):
        rows = [{"deploymentId": "old", "status": "done"}]
        if submitted["value"]:
            rows.append({"deploymentId": "new", "status": "done", **submitted})
        return rows

    def post(url, _key, payload):
        events.append(url.rsplit("/", 1)[-1])
        if url.endswith("application.update"):
            for field in ("dockerImage", "labelsSwarm", "placementSwarm"):
                state[field] = payload[field]
        elif url.endswith("application.deploy"):
            submitted.update(payload, value=True)

    monkeypatch.setattr(rollout_dokploy, "_deployments", deployments)
    monkeypatch.setattr(rollout_http, "_post_json", post)
    monkeypatch.setattr(
        rollout_tasks, "_update_state", lambda _name: (prior_state, PRIOR_UPDATE_STARTED)
    )
    monkeypatch.setattr(
        rollout_tasks, "_update_snapshot", lambda _name: (prior_state, PRIOR_UPDATE_STARTED, "old")
    )
    monkeypatch.setattr(rollout_tasks, "_eligible_nodes", lambda: (ELIGIBLE_NODES, ELIGIBLE_NODES))
    monkeypatch.setattr(
        rollout_tasks, "_service_spec",
        lambda _name: service_spec(state["dockerImage"], state["labelsSwarm"]["otel.service.version"]),
    )
    monkeypatch.setattr(rollout_tasks, "_verify_redis", lambda *_args: None)
    monkeypatch.setattr(rollout_tasks, "verify_route", lambda *_args: None)

    def verify_tasks(_app, image, *_args):
        events.append(("tasks", image))
        return task_proof()

    monkeypatch.setattr(rollout_tasks, "_verify_tasks", verify_tasks)
    monkeypatch.setattr(
        rollout_tasks, "_verify_public",
        lambda _revision, instances: {url: instances for url in rollout_policy.health_urls()},
    )

    def request_json(url, *_args):
        events.append(("health", url.split("?", 1)[0]))
        return health(revision="baseline" if "baseline=" in url else REVISION)

    monkeypatch.setattr(rollout_http, "_request_json", request_json)
    return submitted, events


@pytest.mark.parametrize("state", ["paused", "rollback_paused", "rollback_completed"])
def test_deploy_proves_baseline_after_a_terminal_prior_update(monkeypatch, tmp_path, state):
    _submitted, events = _wire_update_outcome(monkeypatch, tmp_path, state)

    def baseline_proved(*_args):
        raise SystemExit("baseline proved")

    monkeypatch.setattr(rollout_dokploy, "_deployments", baseline_proved)
    monkeypatch.setattr(rollout_http, "_post_json", lambda *_args: pytest.fail("no write may happen"))

    with pytest.raises(SystemExit, match="baseline proved"):
        rollout.deploy()

    assert ("tasks", BASELINE) in events
    assert all(("health", url) in events for url in rollout_policy.health_urls())


@pytest.mark.parametrize("state", ["paused", "rollback_paused"])
def test_deploy_rejects_a_new_failed_native_update(monkeypatch, tmp_path, capsys, state):
    _submitted, events = _wire_update_outcome(monkeypatch, tmp_path)
    monkeypatch.setattr(
        rollout_tasks, "_update_snapshot", lambda _name: (state, CURRENT_UPDATE_STARTED, "new")
    )
    monkeypatch.setattr(rollout.sys, "argv", ["verify_rollout.py", "deploy"])

    with pytest.raises(rollout.withdrawals.StateError, match=f"Swarm update ended in {state}") as failure:
        rollout.main()

    assert failure.value.state == state
    assert "application.deploy" in events
    assert ("tasks", CANDIDATE) not in events
    assert capsys.readouterr().err == (
        f"rollout failure: command=deploy check=_deploy error=StateError state={state}\n"
    )


@pytest.mark.parametrize("stale_state", ["completed", "paused", "rollback_paused", "rollback_completed"])
def test_deploy_waits_past_stale_terminal_until_a_new_completed_update(
    monkeypatch, tmp_path, capsys, stale_state
):
    _submitted, events = _wire_update_outcome(monkeypatch, tmp_path)
    progressed = {"value": False}

    def update_snapshot(_name):
        if not progressed["value"]:
            return stale_state, PRIOR_UPDATE_STARTED, "old"
        return "completed", CURRENT_UPDATE_STARTED, "new"

    def advance_update(_seconds):
        events.append("waited for current update")
        progressed["value"] = True

    monkeypatch.setattr(rollout_tasks, "_update_snapshot", update_snapshot)
    monkeypatch.setattr(rollout.time, "sleep", advance_update)

    rollout.deploy()

    receipt = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert receipt["deploymentId"] == "new"
    assert receipt["image"] == CANDIDATE
    assert receipt["publicInstances"] == {
        url: INSTANCES for url in rollout_policy.health_urls()
    }
    assert events.index("application.deploy") < events.index("waited for current update")
    assert events.index("waited for current update") < events.index(("tasks", CANDIDATE))
    assert not (tmp_path / "monitor.jsonl.submission").exists()


@pytest.mark.parametrize("accepted", [False, True])
def test_deploy_reconciles_lost_submit_reply_without_replaying_post(monkeypatch, tmp_path, capsys, accepted):
    _submitted, events = _wire_update_outcome(monkeypatch, tmp_path)
    original_post = rollout_http._post_json
    pending = tmp_path / "monitor.jsonl.submission"
    clock = [0]

    def post(url, key, payload):
        if url.endswith("application.deploy"):
            assert json.loads(pending.read_text()) == {
                "title": payload["title"],
                "description": payload["description"],
                "priorStartedAt": PRIOR_UPDATE_STARTED,
            }
            if accepted:
                original_post(url, key, payload)
            else:
                events.append("application.deploy")
            raise rollout_http.CurlError("deployment response was lost", 28)
        return original_post(url, key, payload)

    def advance(seconds):
        clock[0] += seconds

    monkeypatch.setattr(rollout_http, "_post_json", post)
    monkeypatch.setattr(rollout_policy, "TIMEOUT_SECONDS", 10)
    monkeypatch.setattr(rollout.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(rollout.time, "sleep", advance)
    if accepted:
        monkeypatch.setattr(
            rollout_tasks, "_update_snapshot", lambda _name: ("completed", CURRENT_UPDATE_STARTED, "new")
        )
        rollout.deploy()
        assert json.loads(capsys.readouterr().out.splitlines()[-1])["deploymentId"] == "new"
        assert not pending.exists()
    else:
        with pytest.raises(TimeoutError, match="was not admitted from the queue"):
            rollout.deploy()
        assert json.loads(pending.read_text())["priorStartedAt"] == PRIOR_UPDATE_STARTED
    assert [event for event in events if event == "application.deploy"] == ["application.deploy"]


@pytest.mark.parametrize("row_first,forward_stamp,rollback_start,clears", [
    ("unreadable", "new", CURRENT_UPDATE_STARTED, True),
    ("error", "new", CURRENT_UPDATE_STARTED, True),
    ("running", "foreign", CURRENT_UPDATE_STARTED, False),
    ("running", "new", "2026-10-21T10:00:01.123456788Z", False),
])
def test_deploy_releases_failed_submission_only_for_observed_owned_rollback(
    monkeypatch, tmp_path, row_first, forward_stamp, rollback_start, clears,
):
    submitted, _events = _wire_update_outcome(monkeypatch, tmp_path)
    provider_statuses = iter([row_first, "error"])

    def deployments(*_args):
        if not submitted["value"]:
            return []
        status = next(provider_statuses)
        if status == "unreadable":
            raise rollout_http.CurlError("Dokploy read failed", 22)
        return [{"deploymentId": "new", "status": status, **submitted}]

    forward = ("updating", CURRENT_UPDATE_STARTED, forward_stamp)
    snapshots = iter([forward] * (2 if row_first == "error" else 1) + [
        ("rollback_started", rollback_start, "old"),
        ("rollback_completed", rollback_start, "old"),
    ])
    monkeypatch.setattr(rollout_dokploy, "_deployments", deployments)
    monkeypatch.setattr(rollout_tasks, "_update_snapshot", lambda _name: next(snapshots))
    monkeypatch.setattr(rollout.time, "sleep", lambda _seconds: None)

    with pytest.raises(RuntimeError, match="ended in error" if clears else "did not match"):
        rollout.deploy()
    assert (tmp_path / "monitor.jsonl.submission").exists() is not clears


def test_deploy_accepts_a_new_completed_update_when_prior_status_was_absent(
    monkeypatch, tmp_path, capsys
):
    _submitted, events = _wire_update_outcome(monkeypatch, tmp_path)
    monkeypatch.setattr(rollout_tasks, "_update_state", lambda _name: ("", ""))
    monkeypatch.setattr(
        rollout_tasks, "_update_snapshot", lambda _name: ("completed", CURRENT_UPDATE_STARTED, "new")
    )

    rollout.deploy()

    receipt = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert receipt["deploymentId"] == "new"
    assert receipt["image"] == CANDIDATE
    assert ("tasks", CANDIDATE) in events
    assert receipt["publicInstances"] == {
        url: INSTANCES for url in rollout_policy.health_urls()
    }


@pytest.mark.parametrize("stale_state", ["completed", "paused", "rollback_paused", "rollback_completed"])
def test_deploy_times_out_when_only_stale_terminal_update_status_remains(
    monkeypatch, tmp_path, stale_state
):
    _submitted, events = _wire_update_outcome(monkeypatch, tmp_path)
    clock = {"seconds": 0}
    monkeypatch.setattr(rollout_policy, "TIMEOUT_SECONDS", 10)
    monkeypatch.setattr(rollout.time, "monotonic", lambda: clock["seconds"])

    def advance_clock(seconds):
        clock["seconds"] += seconds

    monkeypatch.setattr(rollout.time, "sleep", advance_clock)
    monkeypatch.setattr(
        rollout_tasks, "_update_snapshot", lambda _name: (stale_state, PRIOR_UPDATE_STARTED, "old"),
    )

    with pytest.raises(TimeoutError, match="Swarm update did not reach completed"):
        rollout.deploy()

    assert "application.deploy" in events
    assert ("tasks", CANDIDATE) not in events
    assert not rollout_tasks._task_proof_path().exists()


def test_deploy_waits_for_prior_dokploy_row_to_settle_after_swarm_update(
    monkeypatch, tmp_path, capsys
):
    _submitted, events = _wire_update_outcome(monkeypatch, tmp_path)
    states = iter([("updating", PRIOR_UPDATE_STARTED), ("completed", PRIOR_UPDATE_STARTED)])
    prior_rows = iter([
        [{"deploymentId": "old", "status": "running"}],
        [{"deploymentId": "old", "status": "done"}],
    ])
    orig_deployments = rollout_dokploy._deployments
    settled = {"done": False}

    def deployments(*args):
        if not settled["done"]:
            rows = next(prior_rows)
            if all(row["status"] == "done" for row in rows):
                settled["done"] = True
            return rows
        return orig_deployments(*args)

    monkeypatch.setattr(
        rollout_tasks,
        "_update_state",
        lambda _name: next(states, ("completed", PRIOR_UPDATE_STARTED)),
    )
    monkeypatch.setattr(rollout_dokploy, "_deployments", deployments)
    monkeypatch.setattr(rollout.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(
        rollout_tasks, "_update_snapshot", lambda _name: ("completed", CURRENT_UPDATE_STARTED, "new")
    )

    rollout.deploy()

    receipt = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert receipt["deploymentId"] == "new"
    assert ("tasks", CANDIDATE) in events


def test_deploy_times_out_when_prior_dokploy_row_never_settles(monkeypatch, tmp_path):
    _submitted, events = _wire_update_outcome(monkeypatch, tmp_path)
    clock = {"seconds": 0}
    states = iter([("updating", PRIOR_UPDATE_STARTED), ("completed", PRIOR_UPDATE_STARTED)])
    monkeypatch.setattr(rollout_policy, "TIMEOUT_SECONDS", 10)
    monkeypatch.setattr(
        rollout_tasks,
        "_update_state",
        lambda _name: next(states, ("completed", PRIOR_UPDATE_STARTED)),
    )
    monkeypatch.setattr(
        rollout_dokploy,
        "_deployments",
        lambda *_args: [{"deploymentId": "prior", "status": "running"}],
    )
    monkeypatch.setattr(rollout.time, "monotonic", lambda: clock["seconds"])
    monkeypatch.setattr(
        rollout.time,
        "sleep",
        lambda seconds: clock.__setitem__("seconds", clock["seconds"] + seconds),
    )

    with pytest.raises(TimeoutError, match="prior Crawl4AI Dokploy deployment did not finish"):
        rollout.deploy()

    assert "application.deploy" not in events
