import pytest

import rollout_http
import rollout_tasks
import swarm_observer as observer
from conftest import OVERLAY_TARGET, REVISION, health, overlay_answer
from swarm_overlay_collision import count_overlay_ip_collisions


def _network(*, containers=None, services=None):
    return {
        "Id": OVERLAY_TARGET,
        "Containers": containers or {},
        "Services": services or {},
    }


def test_unique_task_and_load_balancer_endpoints_report_zero_collisions():
    network = _network(
        containers={
            "lb-ingress": {"EndpointID": "ep-lb", "IPv4Address": "10.0.3.20/24"},
        },
        services={
            "crawl4ai": {
                "Tasks": [
                    {"Name": "crawl4ai.1.a", "EndpointID": "ep-1", "EndpointIP": "10.0.3.10"},
                    {"Name": "crawl4ai.2.b", "EndpointID": "ep-2", "EndpointIP": "10.0.3.11"},
                ]
            },
            "redis": {
                "Tasks": [
                    {"Name": "redis.1.c", "EndpointID": "ep-r", "EndpointIP": "10.0.3.21"},
                ]
            },
        },
    )
    assert count_overlay_ip_collisions(network, "crawl4ai", {"10.0.3.10", "10.0.3.11"}) == 0


def test_task_ip_colliding_with_load_balancer_endpoint_reports_collision():
    network = _network(
        containers={
            "lb-ingress": {"EndpointID": "ep-lb", "IPv4Address": "10.0.3.9/24"},
        },
        services={
            "crawl4ai": {
                "Tasks": [
                    {"Name": "crawl4ai.3.a", "EndpointID": "ep-3", "EndpointIP": "10.0.3.9"},
                    {"Name": "crawl4ai.4.b", "EndpointID": "ep-4", "EndpointIP": "10.0.3.11"},
                ]
            },
        },
    )
    assert count_overlay_ip_collisions(network, "crawl4ai", {"10.0.3.9", "10.0.3.11"}) == 1


def test_task_ip_colliding_with_another_service_task_reports_collision():
    network = _network(
        services={
            "crawl4ai": {
                "Tasks": [
                    {"Name": "crawl4ai.1.a", "EndpointID": "ep-1", "EndpointIP": "10.0.3.21"},
                ]
            },
            "redis": {
                "Tasks": [
                    {"Name": "redis.1.c", "EndpointID": "ep-r", "EndpointIP": "10.0.3.21"},
                ]
            },
        },
    )
    assert count_overlay_ip_collisions(network, "crawl4ai", {"10.0.3.21"}) == 1


def test_unreachable_task_without_collision_keeps_collision_zero_and_census_ok(monkeypatch):
    rows = [
        {"ID": "task-0", "Node": "node-0", "DesiredState": "Running", "CurrentState": "Running 1m"},
        {"ID": "task-1", "Node": "node-1", "DesiredState": "Running", "CurrentState": "Running 1m"},
    ]
    network = [
        _network(
            containers={"lb-ingress": {"EndpointID": "ep-lb", "IPv4Address": "10.0.3.20/24"}},
            services={
                "crawl4ai": {
                    "Tasks": [
                        {"Name": "crawl4ai.1.task-0", "EndpointID": "ep-0", "EndpointIP": "10.0.3.10"},
                        {"Name": "crawl4ai.2.task-1", "EndpointID": "ep-1", "EndpointIP": "10.0.3.11"},
                    ]
                }
            },
        )
    ]
    monkeypatch.setattr(
        rollout_tasks.subprocess, "run", lambda cmd, **_kw: overlay_answer(cmd, network)
    )
    monkeypatch.setattr(
        rollout_tasks, "_service_spec", lambda _svc: {"Mode": {"Replicated": {"Replicas": 2}}}
    )
    monkeypatch.setattr(rollout_tasks, "_verify_ingress_host", lambda: 4321)
    monkeypatch.setattr(observer, "_verify_ingress_namespace", lambda _pid: None)
    monkeypatch.setattr(rollout_tasks, "_service_tasks", lambda _svc: rows)
    runtimes = {
        "task-0": {"container": "c0", "labels": {"otel.service.version": REVISION}, "addresses": {"10.0.3.10"}},
        "task-1": {"container": "c1", "labels": {"otel.service.version": REVISION}, "addresses": {"10.0.3.11"}},
    }
    monkeypatch.setattr(rollout_tasks, "_task_runtime", lambda tid, _nid: runtimes[tid])

    def probe(url, *, network_namespace_pid):
        if "10.0.3.11" in url:
            raise rollout_http.CurlError("refused", 7)
        return health("c0", revision=REVISION)

    monkeypatch.setattr(rollout_http, "_request_json", probe)
    monkeypatch.setattr(observer, "_public_coverage", lambda _direct, _dl: 1)
    monkeypatch.setattr(
        observer, "_fdb_comparison", lambda *_args: observer.NetworkDbFdbComparison.CONSISTENT
    )

    snapshot, _ = observer.sample("crawl4ai")
    assert snapshot.overlay_collision_count == 0
    assert snapshot.unreachable_task_count == 1
    assert snapshot.census_ok == 1
    assert snapshot.complete == 0


def test_collision_forces_coverage_incomplete_even_when_all_tasks_answer():
    snapshot = observer.CoverageSnapshot(2, 2, 2, 2, overlay_collision_count=1, census_ok=1)
    assert snapshot.complete == 0
    assert snapshot.unreachable_task_count == 0
    with pytest.raises(ValueError, match="census_ok"):
        observer.CoverageSnapshot(0, 0, 0, 0, census_ok=2)
