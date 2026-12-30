import math

import pytest

import rollout_http
import rollout_dokploy
import verify_rollout as rollout


def test_wait_deployment_accepts_one_exact_new_row(monkeypatch):
    monkeypatch.setattr(
        rollout_dokploy,
        "_deployments",
        lambda *_args: [
            {
                "deploymentId": "new",
                "title": "title",
                "description": "description",
                "status": "done",
            },
            {"deploymentId": "old", "status": "done"},
        ],
    )
    result = rollout_dokploy._wait_deployment(
        "https://dokploy", "key", "app", {"old"}, "new", "title", "description", lambda: None, deadline=math.inf
    )
    assert result["deploymentId"] == "new"


def test_wait_deployment_times_out_while_queued(monkeypatch):
    clock = [0]

    def advance(seconds):
        clock[0] += seconds

    monkeypatch.setattr(
        rollout_dokploy,
        "_deployments",
        lambda *_args: [{"deploymentId": "old", "status": "done"}],
    )
    monkeypatch.setattr(rollout.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(rollout.time, "sleep", advance)

    with pytest.raises(TimeoutError, match="was not admitted from the queue"):
        rollout_dokploy._wait_deployment(
            "https://dokploy", "key", "app", {"old"}, "new", "title", "description", lambda: None, deadline=10
        )


@pytest.mark.parametrize("unavailable", ["deployment", "swarm"])
def test_wait_deployment_survives_a_transient_control_plane_failure(monkeypatch, unavailable):
    clock = [0]
    reads = [0]

    def advance(seconds):
        clock[0] += seconds

    def unavailable_read():
        reads[0] += 1
        if reads[0] <= 3:
            raise rollout_http.CurlError("HTTP request failed: curl exit 22", 22)

    def observe():
        if unavailable == "swarm":
            unavailable_read()

    def deployments(*_args):
        if unavailable == "deployment":
            unavailable_read()
        return [{"deploymentId": "new", "status": "done",
                 "title": "title", "description": "description"}]

    monkeypatch.setattr(rollout_dokploy, "_deployments", deployments)
    monkeypatch.setattr(rollout.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(rollout.time, "sleep", advance)

    owned = rollout_dokploy._wait_deployment(
        "https://dokploy", "key", "app", {"old"}, "new", "title", "description", observe, deadline=100
    )
    assert owned["deploymentId"] == "new"

    # Reads that never recover still end at the bounded deadline.
    reads[0] = 0
    clock[0] = 0
    monkeypatch.setattr(
        rollout_dokploy,
        "_deployments",
        lambda *_args: (_ for _ in ()).throw(rollout_http.CurlError("502", 22)),
    )
    with pytest.raises(TimeoutError, match="was not admitted from the queue"):
        rollout_dokploy._wait_deployment(
            "https://dokploy", "key", "app", {"old"}, "new", "title", "description", lambda: None, deadline=100
        )


def test_wait_deployment_times_out_after_single_admission_deadline(monkeypatch, capsys):
    clock = [0]

    def advance(seconds):
        clock[0] += seconds
        if clock[0] > 10:
            raise AssertionError("processing deadline was reset repeatedly")

    monkeypatch.setattr(
        rollout_dokploy,
        "_deployments",
        lambda *_args: [
            {
                "deploymentId": "new",
                "title": "title",
                "description": "description",
                "status": "running",
            }
        ],
    )
    monkeypatch.setattr(rollout.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(rollout.time, "sleep", advance)

    with pytest.raises(TimeoutError, match="did not finish after queue admission"):
        rollout_dokploy._wait_deployment(
            "https://dokploy", "key", "app", set(), "new", "title", "description", lambda: None, deadline=10
        )

    assert clock[0] == 10
    assert capsys.readouterr().out == (
        "stock Dokploy deployment was admitted; waiting for processing\n"
    )


@pytest.mark.parametrize("deployment_id,title,description", [
    ("foreign", "title", "description"), ("new", "other", "description"), ("new", "title", "other"),
])
def test_wait_deployment_fails_closed_on_foreign_row(monkeypatch, deployment_id, title, description):
    monkeypatch.setattr(
        rollout_dokploy,
        "_deployments",
        lambda *_args: [{"deploymentId": deployment_id, "title": title,
                         "description": description, "status": "done"}],
    )
    with pytest.raises(RuntimeError, match="ambiguous"):
        rollout_dokploy._wait_deployment(
            "https://dokploy", "key", "app", set(), "new", "title", "description", lambda: None, deadline=math.inf
        )


def test_wait_deployment_fails_closed_on_conflicting_row_after_admission(monkeypatch):
    matching = {
        "deploymentId": "new",
        "title": "title",
        "description": "description",
        "status": "running",
    }
    deployments = iter(
        [
            [matching],
            [matching, {"deploymentId": "foreign", "title": "other"}],
        ]
    )
    monkeypatch.setattr(rollout_dokploy, "_deployments", lambda *_args: next(deployments))
    monkeypatch.setattr(rollout.time, "sleep", lambda _seconds: None)

    with pytest.raises(RuntimeError, match="ambiguous"):
        rollout_dokploy._wait_deployment(
            "https://dokploy", "key", "app", set(), "new", "title", "description", lambda: None, deadline=math.inf
        )
