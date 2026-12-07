"""Subprocess failures retain their diagnosis only in the runner's private log."""

import subprocess
import sys

import pytest

import verify_rollout as rollout


def test_subprocess_failure_keeps_private_output_and_fails_closed(monkeypatch, capsys):
    diagnosis = "daemon could not retrieve logs from private-node"

    def failed_deploy():
        subprocess.run(
            [sys.executable, "-c", "import sys; print('partial journal'); "
             f"print({diagnosis!r}, file=sys.stderr); sys.exit(17)"],
            check=True, capture_output=True, text=True,
        )

    monkeypatch.setattr(rollout, "deploy", failed_deploy)
    monkeypatch.setattr(sys, "argv", ["verify_rollout.py", "deploy"])
    with pytest.raises(subprocess.CalledProcessError) as failure:
        rollout.main()

    assert failure.value.returncode == 17
    private_log = capsys.readouterr().err
    assert diagnosis in private_log
    assert "partial journal" in private_log
    public_lines = [line for line in private_log.splitlines() if line.startswith("rollout failure: ")]
    assert len(public_lines) == 1
    assert "error=CalledProcessError" in public_lines[0]
    assert "exit=17" in public_lines[0]
    assert diagnosis not in public_lines[0]
    assert "partial journal" not in public_lines[0]


def test_unreadable_node_logs_emits_estate_free_public_summary(monkeypatch, tmp_path, capsys):
    node_id = "ysh7icrq65gmi83o3z9xhexa7"
    private_host = "private-worker-6"
    monkeypatch.setattr(rollout.withdrawals, "ready_nodes", lambda: {node_id: private_host})
    collector = rollout.withdrawals.Withdrawals("crawl4ai", "image", tmp_path / "lifecycle.json", 30)
    service = f"{collector.prefix}-{node_id}"
    collector.collectors[node_id] = (service, "task1", "container1")

    def fail_logs(command, **_kwargs):
        return subprocess.CompletedProcess(
            command, 1, "",
            f"Error grabbing logs: rpc error: code = Unavailable desc = node {node_id} is not available\n",
        )

    monkeypatch.setattr(rollout.withdrawals.subprocess, "run", fail_logs)
    monkeypatch.setattr(rollout, "deploy", lambda: collector._logs(service))
    monkeypatch.setattr(sys, "argv", ["verify_rollout.py", "deploy"])
    with pytest.raises(rollout.withdrawals.NodeLogsUnavailableError) as failure:
        rollout.main()

    message = str(failure.value)
    assert node_id in message
    assert f"docker service logs --raw {service}" in message
    assert "is not available" in message
    assert private_host not in message
    assert capsys.readouterr().err == (
        "rollout failure: command=deploy check=_logs error=NodeLogsUnavailableError exit=1\n"
    )
