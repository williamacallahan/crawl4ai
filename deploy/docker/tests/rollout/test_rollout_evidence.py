import json
import subprocess
from threading import Event

import pytest

import rollout_policy
import rollout_http
import rollout_evidence
from conftest import REVISION, INSTANCES, health


def test_monitor_arms_only_after_both_domains_are_ready(monkeypatch, tmp_path):
    evidence_path = tmp_path / "evidence.jsonl"
    armed = Event()
    stop = Event()
    monkeypatch.setenv("ROLLOUT_MONITOR_PATH", str(evidence_path))
    calls = []

    def ready(url, *_args, **_kwargs):
        assert not armed.is_set()
        calls.append(url)
        if len(calls) == len(rollout_policy.health_urls()):
            stop.set()
        return health()

    monkeypatch.setattr(rollout_http, "_request_json", ready)
    monkeypatch.setattr(stop, "wait", lambda _seconds: None)
    rollout_evidence.monitor(armed, stop, None)
    assert armed.is_set()
    assert len(evidence_path.read_text().splitlines()) == len(rollout_policy.health_urls())


@pytest.mark.parametrize("revision", ["baseline", REVISION])
def test_monitor_requires_candidate_echo_but_accepts_legacy_tasks(monkeypatch, tmp_path, revision):
    evidence_path = tmp_path / "evidence.jsonl"
    stop = Event()
    monkeypatch.setenv("ROLLOUT_MONITOR_PATH", str(evidence_path))
    monkeypatch.setenv("GITHUB_SHA", REVISION)

    def legacy_response(*_args, probe, **_kwargs):
        stop.set()
        probe["correlation_verified"] = False
        return {**health(), "revision": revision}

    monkeypatch.setattr(rollout_http, "_request_json", legacy_response)
    monkeypatch.setattr(stop, "wait", lambda _seconds: None)
    if revision == REVISION:
        with pytest.raises(RuntimeError, match="baseline is not ready"):
            rollout_evidence.monitor(Event(), stop, REVISION)
    else:
        rollout_evidence.monitor(Event(), stop, REVISION)
    rows = [json.loads(line) for line in evidence_path.read_text().splitlines()]
    assert all(row["ok"] == (revision != REVISION) for row in rows)


def test_monitor_failure_sample_is_attributable(monkeypatch, tmp_path):
    """A failed probe must record what failed — the 2026-08-31 run went red
    on a single sample that said only {"error": "RuntimeError"}."""
    evidence_path = tmp_path / "evidence.jsonl"
    monkeypatch.setenv("ROLLOUT_MONITOR_PATH", str(evidence_path))
    stop = Event()
    calls = []

    def probe(url, *_args, **_kwargs):
        calls.append(url)
        if len(calls) <= len(rollout_policy.health_urls()):
            return health()
        stop.set()
        raise rollout_http.CurlError(
            "HTTP request failed: curl exit 56: https://example.test/health?rollout=secret",
            56,
        )

    monkeypatch.setattr(rollout_http, "_request_json", probe)
    monkeypatch.setattr(stop, "wait", lambda _seconds: None)
    with pytest.raises(RuntimeError, match="recorded"):
        rollout_evidence.monitor(Event(), stop, None)
    samples = [json.loads(line) for line in evidence_path.read_text().splitlines()]
    failed = [s for s in samples if not s["ok"]]
    assert failed
    assert failed[0]["curl_exit"] == 56
    assert failed[0]["error"].startswith("CurlError: HTTP request failed: curl exit 56")
    assert "?rollout=" not in failed[0]["error"]
    assert failed[0]["probe_id"]
    assert failed[0]["started_at"] <= failed[0]["timestamp"]


def test_monitor_timeout_sample_keeps_correlation_without_command_details(monkeypatch, tmp_path):
    evidence_path = tmp_path / "evidence.jsonl"
    stop = Event()
    monkeypatch.setenv("ROLLOUT_MONITOR_PATH", str(evidence_path))
    calls = []

    def probe(url, *_args, **_kwargs):
        calls.append(url)
        if len(calls) <= len(rollout_policy.health_urls()):
            return health()
        stop.set()
        raise subprocess.TimeoutExpired(["curl", url], 20)

    monkeypatch.setattr(rollout_http, "_request_json", probe)
    monkeypatch.setattr(stop, "wait", lambda _seconds: None)
    with pytest.raises(RuntimeError, match="recorded"):
        rollout_evidence.monitor(Event(), stop, None)

    samples = [json.loads(line) for line in evidence_path.read_text().splitlines()]
    failed = next(sample for sample in samples if not sample["ok"])
    assert failed["curl_exit"] is None
    assert failed["error"] == "TimeoutExpired: curl wrapper exceeded 20 seconds"
    assert "?rollout=" not in failed["error"]
    assert failed["probe_id"]
    assert failed["elapsed_ms"] >= 0


def test_recycle_evidence_distinguishes_same_revision_generations(monkeypatch, tmp_path, capsys):
    path = tmp_path / "evidence.jsonl"
    monkeypatch.setenv("ROLLOUT_MONITOR_PATH", str(path))
    old_instances = [f"previous-{instance}" for instance in INSTANCES]
    proof = {"revision": REVISION, "baselineRevision": REVISION,
             "deploymentId": "new", "instances": INSTANCES, "baselineInstances": old_instances, "finalProofStarted": 10}
    samples = [{"url": url, "ok": True, "revision": REVISION, "instance": instance,
                "correlation_verified": True, "started_monotonic": 9 if instance in old_instances else 11}
               for url in rollout_policy.health_urls() for instance in [old_instances[0], INSTANCES[0]]]
    path.write_text("\n".join(json.dumps(row) for row in samples))
    rollout_evidence.evidence(proof)
    assert json.loads(capsys.readouterr().out)["publicSuccesses"] == 4

    late = [*samples, {**samples[0], "started_monotonic": 10}]
    path.write_text("\n".join(json.dumps(row) for row in late))
    with pytest.raises(RuntimeError, match="predecessor after final proof started"):
        rollout_evidence.evidence(proof)

    path.write_text("\n".join(json.dumps(row) for row in samples if row["instance"] in old_instances))
    with pytest.raises(RuntimeError, match="each public domain must observe the candidate"):
        rollout_evidence.evidence(proof)


@pytest.mark.parametrize("started, allowed", [(9, True), (11, False)])
def test_a_rerun_may_see_a_draining_replica_only_before_its_final_proof(monkeypatch, tmp_path, capsys, started, allowed):
    path = tmp_path / "evidence.jsonl"
    monkeypatch.setenv("ROLLOUT_MONITOR_PATH", str(path))
    proof = {"revision": REVISION, "baselineRevision": REVISION, "deploymentId": None,
             "instances": INSTANCES, "baselineInstances": INSTANCES, "finalProofStarted": 10}
    row = {"ok": True, "revision": REVISION, "correlation_verified": True}
    samples = [{**row, "url": url, "instance": INSTANCES[0], "started_monotonic": 11} for url in rollout_policy.health_urls()]
    samples.append({**samples[0], "instance": "draining", "started_monotonic": started})
    path.write_text("\n".join(json.dumps(sample) for sample in samples))
    if allowed:
        rollout_evidence.evidence(proof)
        assert json.loads(capsys.readouterr().out)["publicSuccesses"] == len(samples)
    else:
        with pytest.raises(RuntimeError, match="unknown task instance"):
            rollout_evidence.evidence(proof)
