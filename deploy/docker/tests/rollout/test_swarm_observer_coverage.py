import subprocess
from dataclasses import fields

import pytest

import rollout_http
import rollout_policy
import rollout_tasks
import swarm_observer as observer
from conftest import OVERLAY_TARGET, REVISION, health, overlay_answer


OBSERVER_MISMATCH = observer.NetworkDbFdbComparison.DESTINATION_MISMATCH


OBSERVER_COMPLETE = observer.CoverageSnapshot(
    rollout_policy.REPLICAS, rollout_policy.REPLICAS, rollout_policy.REPLICAS, rollout_policy.REPLICAS
)


OBSERVER_INCOMPLETE = observer.CoverageSnapshot(3, 2, 1, 3)


def test_initial_incomplete_is_reported_once_until_full_recovery(tmp_path):
    latch = observer.CoverageEpisodeLatch(tmp_path / "coverage-state")

    assert latch.observe(
        OBSERVER_INCOMPLETE, OBSERVER_MISMATCH
    ) == observer.CoverageDiagnostic(3, 2, 1, OBSERVER_MISMATCH)
    latch.acknowledge()
    assert (
        latch.observe(OBSERVER_INCOMPLETE, observer.NetworkDbFdbComparison.MISSING)
        is None
    )
    assert (
        latch.observe(OBSERVER_COMPLETE, observer.NetworkDbFdbComparison.CONSISTENT)
        is None
    )
    assert latch.observe(
        OBSERVER_INCOMPLETE, observer.NetworkDbFdbComparison.MISSING
    ) == observer.CoverageDiagnostic(3, 2, 1, observer.NetworkDbFdbComparison.MISSING)


def test_full_to_incomplete_is_reported_once_until_recovery(tmp_path):
    latch = observer.CoverageEpisodeLatch(tmp_path / "coverage-state")

    assert (
        latch.observe(OBSERVER_COMPLETE, observer.NetworkDbFdbComparison.CONSISTENT)
        is None
    )
    assert latch.observe(
        OBSERVER_INCOMPLETE, OBSERVER_MISMATCH
    ) == observer.CoverageDiagnostic(3, 2, 1, OBSERVER_MISMATCH)
    latch.acknowledge()
    assert (
        latch.observe(OBSERVER_INCOMPLETE, observer.NetworkDbFdbComparison.INCONCLUSIVE)
        is None
    )
    assert (
        latch.observe(OBSERVER_COMPLETE, observer.NetworkDbFdbComparison.CONSISTENT)
        is None
    )


def test_latch_state_survives_a_restart_and_resets_after_recovery(tmp_path):
    state_path = tmp_path / "coverage-state"
    first = observer.CoverageEpisodeLatch(state_path)

    assert first.observe(OBSERVER_INCOMPLETE, OBSERVER_MISMATCH) is not None
    assert state_path.read_bytes() == b"pending\n"
    restarted = observer.CoverageEpisodeLatch(state_path)
    assert restarted.observe(OBSERVER_INCOMPLETE, OBSERVER_MISMATCH) is not None
    restarted.acknowledge()
    assert state_path.read_bytes() == b"open\n"
    emitted = observer.CoverageEpisodeLatch(state_path)
    assert emitted.observe(OBSERVER_INCOMPLETE, OBSERVER_MISMATCH) is None
    assert (
        emitted.observe(OBSERVER_COMPLETE, observer.NetworkDbFdbComparison.CONSISTENT)
        is None
    )
    assert state_path.read_bytes() == b"closed\n"
    recovered = observer.CoverageEpisodeLatch(state_path)
    assert recovered.observe(OBSERVER_INCOMPLETE, OBSERVER_MISMATCH) is not None


def test_coverage_metrics_are_fixed_unlabeled_and_zero_is_incomplete():
    snapshot = observer.CoverageSnapshot(3, 2, 1, 3)

    assert snapshot.complete == 0
    assert snapshot.metrics_text(1789000000.125) == (
        "crawl4ai_authoritative_task_count 3\n"
        "crawl4ai_direct_healthy_task_count 2\n"
        "crawl4ai_public_covered_task_count 1\n"
        "crawl4ai_coverage_complete 0\n"
        "crawl4ai_coverage_sample_timestamp_seconds 1789000000.125\n"
        "crawl4ai_overlay_ip_collision_count 0\n"
        "crawl4ai_unreachable_task_count 1\n"
        "crawl4ai_census_ok 1\n"
    )
    empty = observer.CoverageSnapshot(0, 0, 0, 0)
    assert empty.complete == 0
    assert "crawl4ai_coverage_complete 0\n" in empty.metrics_text(1789000000.125)
    assert OBSERVER_COMPLETE.complete == 1
    one_task_short = rollout_policy.REPLICAS - 1
    assert observer.CoverageSnapshot(
        one_task_short, one_task_short, one_task_short, rollout_policy.REPLICAS
    ).complete == 0
    # Completeness follows the live service, not the pinned policy count.
    assert observer.CoverageSnapshot(4, 4, 4, 4).complete == 1
    assert observer.CoverageSnapshot(3, 3, 3, 6).complete == 0
    # Start-first overlap during a Swarm update is complete once desired replicas are healthy and covered.
    assert observer.CoverageSnapshot(8, 6, 6, 6, updating=True).complete == 1
    assert observer.CoverageSnapshot(8, 8, 8, 6, updating=True).complete == 1
    assert observer.CoverageSnapshot(8, 5, 5, 6, updating=True).complete == 0
    assert observer.CoverageSnapshot(8, 6, 6, 6, updating=False).complete == 0
    with pytest.raises(ValueError, match="exceeds direct_healthy_count"):
        observer.CoverageSnapshot(3, 1, 2, 3)


def test_public_coverage_values_are_redacted_aggregate_counts(tmp_path):
    diagnostic = observer.CoverageEpisodeLatch(tmp_path / "coverage-state").observe(
        OBSERVER_INCOMPLETE, OBSERVER_MISMATCH
    )

    assert diagnostic is not None
    assert [field.name for field in fields(observer.CoverageSnapshot)] == [
        "authoritative_task_count",
        "direct_healthy_count",
        "public_covered_count",
        "desired_task_count",
        "updating",
        "overlay_collision_count",
        "census_ok",
    ]
    assert [field.name for field in fields(observer.CoverageDiagnostic)] == [
        "authoritative_task_count",
        "direct_healthy_count",
        "public_covered_count",
        "networkdb_fdb_comparison",
        "overlay_collision_count",
        "census_ok",
    ]
    assert diagnostic.text() == (
        "crawl4ai coverage incomplete: "
        "authoritative_tasks=3 direct_healthy=2 public_covered=1 "
        "networkdb_fdb=destination_mismatch "
        "overlay_ip_collisions=0 unreachable_tasks=1 census_ok=1"
    )
    with pytest.raises(TypeError, match="integer"):
        observer.CoverageSnapshot("task-id", 0, 0, 3)
    with pytest.raises(TypeError, match="bool"):
        observer.CoverageSnapshot(3, 3, 3, 3, updating="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="CoverageSnapshot"):
        observer.CoverageEpisodeLatch(tmp_path / "other-state").observe(
            object(), OBSERVER_MISMATCH
        )
    with pytest.raises(TypeError, match="NetworkDbFdbComparison"):
        observer.CoverageEpisodeLatch(tmp_path / "other-state").observe(
            OBSERVER_INCOMPLETE, "10.0.1.38"
        )


def test_fdb_comparison_distinguishes_missing_and_wrong_destinations(monkeypatch):
    task = [{"ID": "task-1", "Node": "node-1"}]
    runtime = {"task-1": {"addresses": {"10.0.1.38"}}}
    data_path = {"task-1": "100.0.0.9"}

    def bridge(destination):
        return subprocess.CompletedProcess(
            [],
            0,
            ""
            if destination is None
            else f"02:42:0a:00:01:26 dst {destination} self permanent\n",
            "",
        )

    monkeypatch.setattr(
        observer.subprocess, "run", lambda *_args, **_kwargs: bridge(None)
    )
    assert (
        observer._fdb_comparison("network-id", task, runtime, data_path)
        is observer.NetworkDbFdbComparison.MISSING
    )
    monkeypatch.setattr(
        observer.subprocess, "run", lambda *_args, **_kwargs: bridge("100.0.0.8")
    )
    assert (
        observer._fdb_comparison("network-id", task, runtime, data_path)
        is observer.NetworkDbFdbComparison.DESTINATION_MISMATCH
    )
    monkeypatch.setattr(
        observer.subprocess, "run", lambda *_args, **_kwargs: bridge("100.0.0.9")
    )
    assert (
        observer._fdb_comparison("network-id", task, runtime, data_path)
        is observer.NetworkDbFdbComparison.CONSISTENT
    )
    monkeypatch.setattr(
        observer.subprocess,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            [], 0, "02:42:0a:00:01:26 malformed\n", ""
        ),
    )
    assert (
        observer._fdb_comparison("network-id", task, runtime, data_path)
        is observer.NetworkDbFdbComparison.INCONCLUSIVE
    )


def test_sample_attributes_tasks_to_the_services_own_overlay_network(monkeypatch):
    rows = [
        {"ID": "task-0", "Node": "node-0", "DesiredState": "Running", "CurrentState": "Running 1m"}
    ]
    network = [{
        "Id": OVERLAY_TARGET,
        "Services": {"crawl4ai": {"Tasks": [{"Name": "crawl4ai.1.task-0", "Info": {"Host IP": "100.0.0.10"}}]}},
    }]
    monkeypatch.setattr(
        rollout_tasks.subprocess, "run", lambda command, **_kwargs: overlay_answer(command, network)
    )
    monkeypatch.setattr(rollout_tasks, "_service_spec", lambda _service: {"Mode": {"Replicated": {"Replicas": 1}}})
    monkeypatch.setattr(rollout_tasks, "_verify_ingress_host", lambda: 4321)
    monkeypatch.setattr(observer, "_verify_ingress_namespace", lambda _pid: None)
    monkeypatch.setattr(rollout_tasks, "_service_tasks", lambda _service: rows)
    attached_to = []

    def task_runtime(_task_id, network_id):
        attached_to.append(network_id)
        return {"container": "c0", "labels": {"otel.service.version": REVISION}, "addresses": {"10.0.1.1"}}

    monkeypatch.setattr(rollout_tasks, "_task_runtime", task_runtime)
    monkeypatch.setattr(
        rollout_http, "_request_json",
        lambda _url, *, network_namespace_pid: health("c0", revision=REVISION),
    )
    monkeypatch.setattr(observer, "_public_coverage", lambda _direct, _deadline: 1)
    monkeypatch.setattr(
        observer, "_fdb_comparison",
        lambda network_id, *_args: attached_to.append(network_id) or observer.NetworkDbFdbComparison.CONSISTENT,
    )

    snapshot, _comparison = observer.sample("crawl4ai")

    assert snapshot == observer.CoverageSnapshot(1, 1, 1, 1)
    assert set(attached_to) == {OVERLAY_TARGET}
