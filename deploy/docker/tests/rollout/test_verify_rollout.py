import copy
import json
from types import SimpleNamespace

import pytest

import rollout_dokploy
import rollout_http
import rollout_policy
import rollout_tasks
import verify_rollout as rollout
from conftest import BASELINE, CANDIDATE, ELIGIBLE_NODES, REVISION, _deploy_env, application
from fake_dokploy import NEW_DEPLOYMENT, Dokploy


@pytest.fixture
def provider(monkeypatch, tmp_path):
    _deploy_env(monkeypatch)
    monkeypatch.setenv("ROLLOUT_MONITOR_PATH", str(tmp_path / "monitor.jsonl"))
    dokploy = Dokploy()
    monkeypatch.setattr(rollout_http, "_request_json", dokploy.get)
    monkeypatch.setattr(rollout_http, "_post_json", dokploy.post)
    clock = SimpleNamespace(monotonic=lambda: dokploy.clock, sleep=dokploy.sleep)
    clock.time = clock.monotonic
    monkeypatch.setattr(rollout, "time", clock)
    monkeypatch.setattr(rollout_dokploy, "time", clock)
    monkeypatch.setattr(rollout_tasks, "time", clock)
    monkeypatch.setattr(rollout.rollout_evidence, "time", clock)
    monkeypatch.setenv("ROLLOUT_JOB_STARTED_AT", "0")
    return dokploy


@pytest.mark.parametrize("recycle", [False, True])
def test_command_monitors_past_startup_deadline(provider, capsys, recycle):
    provider.outcome = "slow"
    rollout._run(recycle=recycle)
    proof = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert proof["deploymentId"] == NEW_DEPLOYMENT
    assert provider.clock == 90
    assert set(proof["instances"]).isdisjoint(proof["baselineInstances"])


@pytest.mark.parametrize("recycle", [False, True])
def test_command_refuses_a_mutation_when_the_job_is_already_old(provider, recycle):
    provider.clock = 600
    with pytest.raises(TimeoutError, match="budget expired before submission"):
        rollout._run(recycle=recycle)
    assert not provider.posts


def test_next_runner_does_not_replace_an_accepted_job_without_a_deployment_row(provider):
    provider.queue = [{"id": "queued-first", "state": "waiting", "data": {"applicationId": "app"}}]
    with pytest.raises(RuntimeError, match="cannot recycle"):
        provider.deploy(recycle=True)
    assert not provider.posts

    def finish_first_job():
        assert not provider.posts
        provider.queue.clear()
        provider.app = application(CANDIDATE, REVISION)
        provider.spec = provider._service(CANDIDATE, REVISION, "first", "first-start", 2)
        provider.rows.insert(0, {"deploymentId": "first", "status": "done"})

    provider.after_sleep = finish_first_job
    assert provider.deploy()["deploymentId"] is None
    assert not provider.posts


def test_record_edit_during_baseline_proof_aborts_before_healing_or_writing(provider):
    provider.app.update(dockerImage=CANDIDATE)
    placement = {**rollout_policy.PLACEMENT, "MaxReplicas": 1}
    provider.during_baseline = lambda: provider.app.update(placementSwarm=placement)
    with pytest.raises(RuntimeError, match="metadata changed"):
        provider.deploy()
    assert not provider.posts
    assert provider.app["placementSwarm"] == placement


@pytest.mark.parametrize("stranded", [False, True])
def test_provider_compare_and_set_preserves_release_changed_at_write_boundary(provider, stranded):
    if stranded:
        provider.app["dockerImage"] = CANDIDATE
    operator_labels = rollout_policy._labels("operator")
    provider.before_update = lambda: provider.app.update(labelsSwarm=operator_labels)
    with pytest.raises(rollout_http.CurlError, match="metadata no longer matches"):
        provider.deploy()
    assert provider.app["labelsSwarm"] == operator_labels
    assert all(operation != "application.deploy" for operation, _ in provider.posts)


def test_queue_is_rechecked_after_staging_the_candidate(provider):
    job = {"id": "another-job", "state": "active", "data": {"applicationId": "app"}}
    provider.before_update = lambda: provider.queue.append(job)
    with pytest.raises(TimeoutError, match="prior Crawl4AI deployment"):
        provider.deploy()
    assert [operation for operation, _ in provider.posts] == ["application.update"]


@pytest.mark.parametrize("staged", ["REDIS_DB=2", ""])
def test_recycle_does_not_apply_staged_redis_database_or_remove_sentinel(provider, staged):
    sentinel = (
        "REDIS_SENTINELS=sentinel-a:26379,sentinel-b:26379,sentinel-c:26379\n"
        "REDIS_SENTINEL_MASTER=crawler\nREDIS_PASSWORD=secret\n"
    )
    running_env = provider.spec["Spec"]["TaskTemplate"]["ContainerSpec"]["Env"]
    running_env.pop()
    running_env.extend((sentinel + "REDIS_DB=1").splitlines())
    if staged:
        provider.app["env"] = provider.app["env"].rsplit("\n", 1)[0] + "\n" + sentinel + staged
    with pytest.raises(RuntimeError, match="Redis target differs"):
        provider.deploy(recycle=True)
    assert not provider.posts


@pytest.mark.parametrize("drains", [False, True])
@pytest.mark.parametrize("rerun", [False, True])
def test_final_census_waits_for_a_running_predecessor(provider, drains, rerun):
    if rerun:
        provider.app = application(CANDIDATE, REVISION)
        provider.spec = provider._service(CANDIDATE, REVISION, "old", "old-start", 2)
        provider.predecessor = {"ID": "previous-task", "ServiceID": "service-id",
                                "Status": {"State": "running"}}
    provider.predecessor_until = 10 if drains else 1000
    if drains:
        proof = provider.deploy()
        assert (proof["deploymentId"] is None) == rerun
        assert proof["finalProofStarted"] == provider.clock == 10
    else:
        with pytest.raises(TimeoutError, match="predecessor tasks did not drain"):
            provider.deploy()
        assert not rollout_tasks._task_proof_path().exists()
    if rerun:
        assert not provider.posts


@pytest.mark.parametrize("starts", [0, 30, 60])
def test_a_rollout_outlasts_a_leader_election(provider, capsys, starts):
    provider.outcome = "slow"
    provider.leaderless, provider.unheard = range(starts, starts + 31), range(starts + 31, starts + 45)
    rollout._run(recycle=False)
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["deploymentId"] == NEW_DEPLOYMENT
    assert [operation for operation, _ in provider.posts] == ["application.update", "application.deploy"]


def test_an_unreadable_cluster_is_not_free_of_maintenance(provider):
    provider.active_config, provider.leaderless = True, range(0, 31)
    assert rollout_tasks._maintenance_held("https://dokploy", "key")


def test_a_cluster_that_never_answers_stops_the_rollout(provider):
    provider.leaderless = range(0, 10_000)
    with pytest.raises((RuntimeError, ValueError)):
        provider.deploy()
    assert not provider.posts
    assert provider.clock < 200


def test_a_refused_submission_fails_at_once_instead_of_waiting_for_a_row(provider):
    provider.refused = True
    with pytest.raises(RuntimeError, match="changed before submission"):
        provider.deploy()
    assert provider.clock == 0
    assert [operation for operation, _ in provider.posts] == ["application.update", "application.deploy"]


@pytest.mark.parametrize("recycle", [False, True])
def test_worker_refuses_an_intervening_image_edit(provider, recycle):
    provider.before_worker = lambda: provider.app.update(dockerImage=BASELINE if not recycle else CANDIDATE)
    with pytest.raises(rollout.RolloutStateError, match="ended in error"):
        provider.deploy(recycle=recycle)
    assert provider.spec["UpdateStatus"]["StartedAt"] == "old-start"
    assert not rollout_tasks._task_proof_path().exists()


@pytest.mark.parametrize("host", ["", "REDIS_HOST=localhost\n"])
def test_deploy_refuses_to_lose_shared_redis_when_sentinel_settings_are_removed(provider, host):
    provider.app["env"] = provider.app["env"].rsplit("\n", 1)[0] + "\n" + host + "REDIS_PASSWORD=fixture"
    running_env = provider.spec["Spec"]["TaskTemplate"]["ContainerSpec"]["Env"]
    running_env.pop()
    running_env.extend([
        "REDIS_SENTINELS=sentinel-a:26379,sentinel-b:26379,sentinel-c:26379",
        "REDIS_SENTINEL_MASTER=crawler", "REDIS_PASSWORD=fixture",
    ])
    with pytest.raises(ValueError, match="shared Redis target"):
        provider.deploy()
    assert not provider.posts


@pytest.mark.parametrize("recycle", [False, True])
def test_final_proof_rejects_redis_db_changed_by_the_queued_worker(provider, recycle):
    provider.app["env"] += "\nREDIS_DB=1"
    provider.spec["Spec"]["TaskTemplate"]["ContainerSpec"]["Env"].append("REDIS_DB=1")
    provider.before_worker = lambda: provider.app.update(env=provider.app["env"].replace("REDIS_DB=1", "REDIS_DB=2"))
    with pytest.raises(RuntimeError, match="Redis target differs"):
        provider.deploy(recycle=recycle)
    assert "REDIS_DB=2" in provider.spec["Spec"]["TaskTemplate"]["ContainerSpec"]["Env"]
    assert not rollout_tasks._task_proof_path().exists()


@pytest.mark.parametrize("saved", [
    "REDIS_DB=1\nREDIS_DB = 2", "REDIS_DB=1\nexport REDIS_DB=2", "REDIS_DB=1\nREDIS_DB: 2",
    'REDIS_DB="1"', 'UNRELATED="line one\nREDIS_DB=1\nline three"',
])
def test_recycle_rejects_nonplain_saved_redis_assignment_before_submission(provider, saved):
    provider.app["env"] += "\n" + saved
    provider.spec["Spec"]["TaskTemplate"]["ContainerSpec"]["Env"].append("REDIS_DB=1")
    with pytest.raises(ValueError, match="plain KEY=value"):
        provider.deploy(recycle=True)
    assert not provider.posts


def test_deploy_writes_candidate_and_proves_all_new_replicas(provider):
    proof = provider.deploy()
    assert [path for path, _ in provider.posts] == ["application.update", "application.deploy"]
    assert provider.app["dockerImage"] == proof["image"] == CANDIDATE
    assert proof["deploymentId"] == NEW_DEPLOYMENT
    assert proof["revision"] == REVISION
    assert set(proof["baselineInstances"]).isdisjoint(proof["instances"])
    assert {url: sorted(instances) for url, instances in proof["publicInstances"].items()} == {
        url: proof["instances"] for url in rollout_policy.health_urls()
    }
    assert json.loads(rollout_tasks._task_proof_path().read_text()) == proof


def test_recycle_uses_running_revision_and_never_edits_record(provider, monkeypatch):
    monkeypatch.delenv("IMAGE")
    monkeypatch.delenv("IMAGE_DIGEST")
    app_before = copy.deepcopy(provider.app)
    proof = provider.deploy(recycle=True)
    assert provider.app == app_before
    assert [path for path, _ in provider.posts] == ["application.deploy"]
    assert (proof["image"], proof["revision"], proof["deploymentId"]) == (BASELINE, "baseline", NEW_DEPLOYMENT)
    assert set(proof["baselineInstances"]).isdisjoint(proof["instances"])


def test_noop_deploy_proves_already_running_candidate_at_the_cli(provider, capsys):
    provider.app = application(CANDIDATE, REVISION)
    provider.spec = provider._service(CANDIDATE, REVISION, "old", "old-start", 1)
    rollout._run(recycle=False)
    proof = json.loads(capsys.readouterr().out)
    assert proof["publicFailures"] == 0
    assert len(proof["instances"]) == rollout_policy.REPLICAS
    assert proof["deploymentId"] is None
    assert not provider.posts


def test_deploy_heals_stranded_metadata_but_recycle_refuses_it(provider):
    provider.app.update(dockerImage=CANDIDATE, labelsSwarm=rollout_policy._labels(REVISION))
    with pytest.raises(RuntimeError, match="application record differs"):
        provider.deploy(recycle=True)
    assert not provider.posts
    provider.deploy()
    assert [payload.get("dockerImage") for _, payload in provider.posts] == [BASELINE, CANDIDATE, None]


def test_deploy_does_not_compensate_for_an_uncertain_record_write(provider):
    provider.update_error = True
    with pytest.raises(rollout_http.CurlError, match="uncertain update"):
        provider.deploy()
    assert [path for path, _ in provider.posts] == ["application.update"]


@pytest.mark.parametrize("outcome", ["completed", "no-row"])
def test_uncertain_deploy_reply_is_reconciled_without_replaying(provider, outcome):
    provider.lost_response = True
    provider.outcome = outcome
    if outcome == "completed":
        assert provider.deploy()["deploymentId"] == NEW_DEPLOYMENT
    else:
        with pytest.raises(TimeoutError, match="not admitted"):
            provider.deploy()
    assert [path for path, _ in provider.posts] == ["application.update", "application.deploy"]


@pytest.mark.parametrize("outcome", ["paused", "rollback_paused", "rollback_completed", "stale", "foreign", "changed-start"])
def test_recycle_rejects_bad_or_unattributed_swarm_terminal_state(provider, outcome):
    provider.outcome = outcome
    expected = {
        "paused": (rollout.RolloutStateError, "paused"),
        "rollback_paused": (rollout.RolloutStateError, "rollback_paused"),
        "rollback_completed": (rollout.RolloutStateError, "rollback_completed"),
        "stale": (TimeoutError, "did not reach completed"),
        "foreign": (RuntimeError, "did not match"),
        "changed-start": (RuntimeError, "did not match"),
    }[outcome]
    with pytest.raises(expected[0], match=expected[1]):
        provider.deploy(recycle=True)
    assert not rollout_tasks._task_proof_path().exists()
    assert [path for path, _ in provider.posts] == ["application.deploy"]


@pytest.mark.parametrize("recycle", [False, True])
def test_held_maintenance_config_times_out_without_writing(provider, recycle):
    provider.active_config = True
    with pytest.raises(TimeoutError, match="maintenance did not release"):
        provider.deploy(recycle=recycle)
    assert provider.clock == 30
    assert not provider.posts


def test_maintenance_admitted_after_candidate_write_delays_submission(provider):
    provider.wait_for_maintenance_after_update = True
    proof = provider.deploy()
    assert proof["deploymentId"] == NEW_DEPLOYMENT
    assert provider.clock == 5


def test_released_maintenance_requires_fresh_spare_capacity_before_submission(provider):
    provider.app["placementSwarm"] = rollout_policy._CAPPED_PLACEMENT
    provider.spec = provider._service(BASELINE, "baseline", "old", "old-start", 1)

    def hold_maintenance():
        provider.active_config = True

        def finish_drain():
            provider.ready.remove(max(ELIGIBLE_NODES))
            provider.active_config = False

        provider.after_sleep = finish_drain

    provider.during_admission_route = hold_maintenance
    with pytest.raises(RuntimeError, match="lacks spare Ready eligible slots"):
        provider.deploy()
    assert [operation for operation, _ in provider.posts] == ["application.update"]
    assert provider.spec["Version"]["Index"] == 1


@pytest.mark.parametrize("using_rows", [False, True])
def test_recycle_refuses_active_updates_and_deploy_waits_for_them(provider, using_rows):
    if using_rows:
        lifecycle, key, active, idle = provider.rows[0], "status", "running", "done"
    else:
        lifecycle, key, active, idle = provider.spec["UpdateStatus"], "State", "updating", "completed"
    lifecycle[key] = active
    with pytest.raises(RuntimeError, match="cannot recycle"):
        provider.deploy(recycle=True)
    assert not provider.posts
    provider.after_sleep = lambda: lifecycle.update({key: idle})
    assert provider.deploy()["deploymentId"] == NEW_DEPLOYMENT
    assert provider.clock == 5


@pytest.mark.parametrize("capped", [False, True])
def test_capacity_refuses_unready_or_unlabelled_replacements(provider, capped):
    if capped:
        provider.app["placementSwarm"] = {**rollout_policy.PLACEMENT, "MaxReplicas": 1}
        provider.spec = provider._service(BASELINE, "baseline", "old", "old-start", 1)
        provider.ready.discard(max(ELIGIBLE_NODES))
    else:
        provider.ready = set(sorted(ELIGIBLE_NODES)[:rollout_policy.MIN_READY_NODES])
        provider.labeled.remove(min(ELIGIBLE_NODES))
    with pytest.raises(RuntimeError, match="lacks Ready eligible slots"):
        provider.deploy()
    assert not provider.posts


@pytest.mark.parametrize("drift, message", [
    (lambda task: task["Status"].update(State="starting"), "did not converge"),
    (lambda task: task.update(ServiceID="foreign-service"), "did not converge"),
    (lambda task: task["Spec"]["ContainerSpec"].update(Image=CANDIDATE), "identity drifted"),
    (lambda task: task["Spec"]["ContainerSpec"]["Labels"].update({"dokploy.deployment.id": "foreign"}), "identity drifted"),
    (lambda task: task.update(Slot=2), "identities are not unique"),
])
def test_dokploy_task_identity_is_authoritative_for_ingress_proof(provider, drift, message):
    provider.task_drift = drift
    with pytest.raises(RuntimeError, match=message):
        provider.deploy()
    assert not provider.posts


def test_baseline_must_be_reachable_through_public_ingress_on_every_replica(provider):
    provider.healthy_slots -= 1
    with pytest.raises(RuntimeError, match="did not observe every authoritative task"):
        provider.deploy()
    assert not provider.posts
