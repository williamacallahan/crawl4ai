import copy
import json
import subprocess

import pytest

import rollout_policy
import rollout_http
import rollout_tasks
import rollout_dokploy
import rollout_evidence
import verify_rollout as rollout
from conftest import CANDIDATE, INSTANCES, REVISION, application, health, task_proof
from test_rollout_evidence import _wire_final_evidence


def _wire_evidence_for_rows(monkeypatch, tmp_path, rows):
    path = tmp_path / "evidence.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    monkeypatch.setenv("ROLLOUT_MONITOR_PATH", str(path))
    monkeypatch.setenv("GITHUB_SHA", REVISION)
    rollout_tasks._task_proof_path().write_text(json.dumps({
        "revision": REVISION,
        "image": CANDIDATE,
        "baselineRevision": "baseline",
        "placement": copy.deepcopy(rollout_policy.PLACEMENT),
        **task_proof(),
        "publicInstances": {url: INSTANCES[::-1] for url in rollout_policy.health_urls()},
    }))
    monkeypatch.setenv("DOKPLOY_URL", "https://dokploy")
    monkeypatch.setenv("DOKPLOY_API_KEY", "key")
    monkeypatch.setenv("APPLICATION_ID", "app")
    monkeypatch.setattr(rollout_dokploy, "_application", lambda *_args: application(CANDIDATE, REVISION))
    _wire_final_evidence(monkeypatch, task_proof())


def _run_monitor(monkeypatch, tmp_path, total, answers):
    """Run monitor() for `total` probes; answers maps call index -> an exception to raise."""
    evidence_path = tmp_path / "monitor.jsonl"
    stop_path = tmp_path / "stop"
    monkeypatch.setenv("ROLLOUT_MONITOR_PATH", str(evidence_path))
    monkeypatch.setenv("ROLLOUT_MONITOR_ARMED_PATH", str(tmp_path / "armed"))
    monkeypatch.setenv("ROLLOUT_MONITOR_STOP_PATH", str(stop_path))
    monkeypatch.setenv("GITHUB_SHA", REVISION)
    calls = []

    def probe(url, *_args, probe, **_kwargs):
        index = len(calls)
        calls.append(url)
        if index + 1 >= total:
            stop_path.touch()
        probe["correlation_verified"] = True
        probe["echoed_probe_id"] = probe["probe_id"]
        if index in answers:
            error = answers[index]
            if isinstance(error, rollout_http.HttpStatusError):
                probe["response_code"] = error.status
                if getattr(error, "echo", "ok") != "ok":
                    probe["correlation_verified"] = False
                    probe["correlation_error"] = "probe echo mismatch"
            raise error
        return health(INSTANCES[index % len(INSTANCES)])

    monkeypatch.setattr(rollout_http, "_request_json", probe)
    monkeypatch.setattr(rollout.time, "sleep", lambda _seconds: None)
    rollout_evidence.monitor()
    return [json.loads(line) for line in evidence_path.read_text().splitlines()]


def _status(status, revision=REVISION, instance=INSTANCES[0], echo="ok"):
    error = rollout_http.HttpStatusError(
        f"HTTP request failed: curl status {status}", status,
        {"status": "unhealthy", "revision": revision, "instance": instance},
    )
    error.echo = echo
    return error


def test_one_identified_503_passes_monitor_and_final_evidence(monkeypatch, tmp_path, capsys):
    rows = _run_monitor(monkeypatch, tmp_path, 5730, {2000: _status(503)})
    miss = rows[2000]
    assert (miss["ok"], miss["http_status"], miss["revision"], miss["instance"]) == (False, 503, REVISION, INSTANCES[0])
    _wire_evidence_for_rows(monkeypatch, tmp_path, rows)
    rollout_evidence.evidence()
    receipt = json.loads(capsys.readouterr().out)
    assert (receipt["publicSuccesses"], receipt["publicFailures"]) == (5729, 1)


@pytest.mark.parametrize(
    "answer, message",
    [
        (_status(404), "non-readiness"),
        (_status(503, echo="mismatch"), "non-readiness"),
        (_status(503, revision=""), "non-readiness"),
        (subprocess.TimeoutExpired(["curl"], 20), "non-readiness"),
        (rollout_http.CurlError("HTTP request failed: curl exit 28", 28), "non-readiness"),
    ],
)
def test_monitor_fails_anything_but_an_identified_503(monkeypatch, tmp_path, answer, message):
    with pytest.raises(RuntimeError, match=message):
        _run_monitor(monkeypatch, tmp_path, 5730, {2000: answer})


def test_monitor_fails_three_consecutive_503s(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="3 consecutive"):
        _run_monitor(monkeypatch, tmp_path, 5730, {2000 + 2 * n: _status(503) for n in range(3)})


def test_monitor_fails_scattered_503s_over_the_rate_limit(monkeypatch, tmp_path):
    answers = {1000 + 100 * n: _status(503) for n in range(7)}
    with pytest.raises(RuntimeError, match="7 failures in 5730"):
        _run_monitor(monkeypatch, tmp_path, 5730, answers)


@pytest.mark.parametrize(
    "revision, instance, message",
    [("foreign", INSTANCES[0], "foreign revision"), (REVISION, "stranger", "unknown candidate instance")],
)
def test_final_evidence_rejects_a_503_with_foreign_identity(monkeypatch, tmp_path, revision, instance, message):
    rows = _run_monitor(monkeypatch, tmp_path, 5730, {2000: _status(503, revision=revision, instance=instance)})
    _wire_evidence_for_rows(monkeypatch, tmp_path, rows)
    with pytest.raises(RuntimeError, match=message):
        rollout_evidence.evidence()
