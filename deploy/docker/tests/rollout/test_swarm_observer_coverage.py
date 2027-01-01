import logging
import subprocess
import threading
from contextlib import ExitStack
from dataclasses import fields
from unittest.mock import patch

import pytest

import rollout_policy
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
    # Overlapping tasks do not establish settled coverage during an active update.
    assert observer.CoverageSnapshot(8, 6, 6, 6, updating=True).complete == 0
    assert observer.CoverageSnapshot(8, 8, 8, 6, updating=True).complete == 0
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
        observer.subprocess, "run", lambda command, **_kwargs: overlay_answer(command, network)
    )
    monkeypatch.setattr(observer, "_service_spec", lambda _service: {"Mode": {"Replicated": {"Replicas": 1}}})
    monkeypatch.setattr(observer, "_verify_ingress_host", lambda: 4321)
    monkeypatch.setattr(observer, "_verify_ingress_namespace", lambda _pid: None)
    monkeypatch.setattr(observer, "_service_tasks", lambda _service: rows)
    attached_to = []

    def task_runtime(_task_id, network_id):
        attached_to.append(network_id)
        return {"container": "c0", "labels": {"otel.service.version": REVISION}, "addresses": {"10.0.1.1"}}

    monkeypatch.setattr(observer, "_task_runtime", task_runtime)
    monkeypatch.setattr(
        observer, "_request_ingress_health",
        lambda _url, network_namespace_pid: health("c0", revision=REVISION),
    )
    monkeypatch.setattr(observer, "_public_coverage", lambda _direct, _deadline: 1)
    monkeypatch.setattr(
        observer, "_fdb_comparison",
        lambda network_id, *_args: attached_to.append(network_id) or observer.NetworkDbFdbComparison.CONSISTENT,
    )

    snapshot, _comparison = observer.sample("crawl4ai")

    assert snapshot == observer.CoverageSnapshot(1, 1, 1, 1)
    assert set(attached_to) == {OVERLAY_TARGET}


def test_probe_public_route_tolerates_single_transient_error(monkeypatch, caplog):
    direct = {"aaaaaaaaaaaa1111": REVISION, "bbbbbbbbbbbb2222": REVISION}
    responses = iter([
        observer.rollout_http.CurlError("reset", 56),
        health("aaaaaaaaaaaa1111", revision=REVISION),
        health("bbbbbbbbbbbb2222", revision=REVISION),
    ])

    def fake_request(_url):
        item = next(responses)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(observer.rollout_http, "_request_json", fake_request)
    monkeypatch.setattr(rollout_policy, "PUBLIC_PROOF_ATTEMPTS", 5)

    with caplog.at_level("WARNING", logger="swarm_observer"):
        seen = observer._probe_public_route(
            (0, "https://crawler.example/health"), direct, observer.time.monotonic() + 10
        )

    assert seen == set(direct)
    assert not any("public coverage incomplete" in rec.getMessage() for rec in caplog.records)


class _CapturedMessages(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@pytest.mark.parametrize(
    ("sequence", "expected_attempts", "expected_errors", "expected_seen"),
    [
        (
            [
                observer.rollout_http.CurlError("reset", 56),
                observer.rollout_http.CurlError("timeout", 28),
                health("aaaaaaaaaaaa1111", revision=REVISION),
            ],
            2,
            2,
            set(),
        ),
        (
            [
                observer.rollout_http.CurlError("reset", 56),
                health("aaaaaaaaaaaa1111", revision=REVISION),
                observer.rollout_http.CurlError("reset", 56),
                health("aaaaaaaaaaaa1111", revision=REVISION),
                observer.rollout_http.CurlError("reset", 56),
                health("bbbbbbbbbbbb2222", revision=REVISION),
            ],
            5,
            3,
            {"aaaaaaaaaaaa1111"},
        ),
    ],
)
def test_probe_public_route_stops_on_consecutive_or_excessive_errors(
    monkeypatch, caplog, sequence, expected_attempts, expected_errors, expected_seen
):
    direct = {"aaaaaaaaaaaa1111": REVISION, "bbbbbbbbbbbb2222": REVISION}
    calls = 0

    def fake_request(_url):
        nonlocal calls
        item = sequence[calls]
        calls += 1
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(observer.rollout_http, "_request_json", fake_request)
    monkeypatch.setattr(rollout_policy, "PUBLIC_PROOF_ATTEMPTS", 8)

    captured = _CapturedMessages()
    observer_logger = logging.getLogger("swarm_observer")
    observer_logger.addHandler(captured)
    try:
        with caplog.at_level("WARNING", logger="swarm_observer"):
            seen = observer._probe_public_route(
                (1, "https://crawler-alt.example/health"), direct, observer.time.monotonic() + 10
            )
    finally:
        observer_logger.removeHandler(captured)

    assert seen == expected_seen
    assert calls == expected_attempts
    assert sum(1 for msg in captured.messages if "public health probe failed" in msg and "curl_exit=" in msg) == expected_errors
    assert any("public health probe failed" in msg and "curl_exit=56" in msg for msg in captured.messages)
    warnings = [rec.getMessage() for rec in caplog.records if "public coverage incomplete" in rec.getMessage()]
    assert len(warnings) == 1
    assert f"route=1 seen={len(expected_seen)}/2 attempts={expected_attempts}" in warnings[0]
    assert f"probe_errors={expected_errors}" in warnings[0]
    assert "bbbbbbbbbbbb" in warnings[0]
    assert "rejected_reasons=none" in warnings[0]


def test_probe_public_route_logs_rejected_reasons_and_short_missing_ids(monkeypatch, caplog):
    missing_full = "cccccccccccc9999"
    direct = {"aaaaaaaaaaaa1111": REVISION, missing_full: REVISION}
    responses = [
        health("aaaaaaaaaaaa1111", revision=REVISION),
        health("unknown000000000", revision=REVISION),
        health(missing_full, revision="b" * 40),
        {"instance": missing_full, "revision": REVISION, "status": "ok", "components": {"api": "ready", "redis": "down"}},
        {"instance": missing_full, "revision": REVISION, "status": "ok", "components": None},
    ]
    calls = 0

    def fake_request(_url):
        nonlocal calls
        payload = responses[calls]
        calls += 1
        return payload

    monkeypatch.setattr(observer.rollout_http, "_request_json", fake_request)
    monkeypatch.setattr(rollout_policy, "PUBLIC_PROOF_ATTEMPTS", len(responses))

    with caplog.at_level("WARNING", logger="swarm_observer"):
        seen = observer._probe_public_route(
            (0, "https://crawler.example/health"), direct, observer.time.monotonic() + 10
        )

    assert seen == {"aaaaaaaaaaaa1111"}
    warnings = [rec.getMessage() for rec in caplog.records if "public coverage incomplete" in rec.getMessage()]
    assert len(warnings) == 1
    message = warnings[0]
    assert "route=0 seen=1/2 attempts=5" in message
    assert "missing=cccccccccccc" in message
    assert missing_full not in message
    assert "probe_errors=0" in message
    assert (
        "rejected_reasons=component_not_ready:1,invalid_payload:1,revision_mismatch:1,unknown_instance:1"
        in message
    )


def test_public_coverage_probes_routes_sequentially_over_round_robin_vip() -> None:
    instances = [f"task-{index}" for index in range(6)]
    runtimes: dict[str, dict[str, str | set[str] | dict[str, str]]] = {
        instance: {
            "container": instance,
            "addresses": {f"10.0.1.{index + 10}"},
            "labels": {"otel.service.version": REVISION},
        }
        for index, instance in enumerate(instances)
    }
    rows = [
        {
            "ID": instance,
            "Node": f"node-{index}",
            "DesiredState": "Running",
            "CurrentState": "Running 1m",
        }
        for index, instance in enumerate(instances)
    ]
    next_index = 0
    lock = threading.Lock()
    active_routes: set[str] = set()
    overlapped = False
    route_order: list[str] = []

    def service_spec(_service: str) -> dict[str, dict[str, dict[str, int]]]:
        return {"Mode": {"Replicated": {"Replicas": 6}}}

    def ingress_host() -> int:
        return 4321

    def ingress_namespace(_pid: int) -> None:
        return None

    def service_tasks(_service: str) -> list[dict[str, str]]:
        return rows

    def overlay_network(_service: str) -> dict[str, object]:
        return {"Id": "network", "Services": {"crawl4ai": {"Tasks": []}}}

    def task_runtime(
        task_id: str, _network_id: str
    ) -> dict[str, str | set[str] | dict[str, str]]:
        return runtimes[task_id]

    def direct_health(
        url: str, _ingress_pid: int
    ) -> dict[str, str | dict[str, str]]:
        matched = next(
            instance
            for instance, runtime in runtimes.items()
            if isinstance(runtime["addresses"], set)
            and next(iter(runtime["addresses"])) in url
        )
        return health(matched, revision=REVISION)

    def public_health(url: str) -> dict[str, str | dict[str, str]]:
        nonlocal next_index, overlapped
        route = url.split("/health", 1)[0]
        with lock:
            if active_routes and route not in active_routes:
                overlapped = True
            active_routes.add(route)
            if not route_order or route_order[-1] != route:
                route_order.append(route)
            instance = instances[next_index % len(instances)]
            next_index += 1
        try:
            # Yield briefly so concurrent route workers overlap and phase-lock.
            observer.time.sleep(0.005)
            return health(instance, revision=REVISION)
        finally:
            with lock:
                active_routes.discard(route)

    with ExitStack() as stack:
        for target, name, replacement in (
            (observer, "_service_spec", service_spec),
            (observer, "_verify_ingress_host", ingress_host),
            (observer, "_verify_ingress_namespace", ingress_namespace),
            (observer, "_service_tasks", service_tasks),
            (observer, "_service_overlay_network", overlay_network),
            (observer, "_task_runtime", task_runtime),
            (observer, "_request_ingress_health", direct_health),
            (observer.rollout_http, "_request_json", public_health),
            (rollout_policy, "PUBLIC_PROOF_ATTEMPTS", 48),
        ):
            stack.enter_context(patch.object(target, name, replacement))
        snapshot, _comparison = observer.sample("crawl4ai")

    assert snapshot == observer.CoverageSnapshot(6, 6, 6, 6)
    assert not overlapped
    assert len(route_order) == 2
