import copy
import io
import json
import socket
import time

import pytest

import rollout_withdrawals as withdrawals


def task(identifier, node="node1"):
    return {"task": identifier, "container": f"container-{identifier}", "node": node}


def event(identity, action, exit_code=""):
    return {"task": identity["task"], "container": identity["container"],
            "action": action, "exit": exit_code}


def journal():
    baseline, intermediate, candidate = task("old"), task("middle"), task("new")
    return {"app": "crawl4ai", "nodes": {"node1": "worker"}, "baseline": [baseline],
            "candidate": [candidate], "events": {"node1": [
                event(intermediate, "create"), event(baseline, "die", "0"),
                event(intermediate, "die", "0"), event(candidate, "create")]}}


def test_reaped_intermediate_attempt_is_proved_without_task_history():
    proof = journal()
    withdrawals.validate(proof, "crawl4ai", proof["baseline"], proof["candidate"])


@pytest.mark.parametrize("mutation", ["failed", "oom", "missing-create", "missing-die",
                                     "baseline-live", "candidate-died", "foreign-node",
                                     "wrong-task", "overflow", "missing-node"])
def test_journal_rejects_incomplete_or_failed_attempts(mutation):
    proof = journal()
    events = proof["events"]["node1"]
    if mutation == "failed":
        events[2]["exit"] = "137"
    elif mutation == "oom":
        events.insert(2, event(task("middle"), "oom"))
    elif mutation == "missing-create":
        events.pop()
    elif mutation == "missing-die":
        events.pop(2)
    elif mutation == "baseline-live":
        events.pop(1)
    elif mutation == "candidate-died":
        events.append(event(task("new"), "die", "0"))
    elif mutation == "foreign-node":
        proof["candidate"][0]["node"] = "outside"
    elif mutation == "wrong-task":
        events[2]["task"] = "different"
    elif mutation == "overflow":
        events.extend([copy.deepcopy(events[0])] * 128)
    else:
        proof["nodes"]["node2"] = "other-worker"
    with pytest.raises(RuntimeError):
        withdrawals.validate(proof, "crawl4ai", proof["baseline"], proof["candidate"])


def test_journal_is_bound_to_both_native_censuses():
    proof = journal()
    for baseline, candidate in [([task("other")], proof["candidate"]),
                                (proof["baseline"], [task("other")])]:
        with pytest.raises(RuntimeError, match="identity differs"):
            withdrawals.validate(proof, "crawl4ai", baseline, candidate)


def engine_event(service, action="create"):
    return {"Type": "container", "Action": action, "Actor": {"ID": f"container-{service}", "Attributes": {
        "com.docker.swarm.service.name": service, "com.docker.swarm.task.id": service,
        "name": f"{service}.1.task", "exitCode": "0"}}}


def wire_engine(monkeypatch, records, evict=False, wrong_owner=False):
    import http.client
    heartbeat = []
    requests = []

    class Connection:
        def __init__(self, *_args, **_kwargs):
            self.sock = None

        def request(self, method, path, body=None, headers=None):
            requests.append((method, path, body))
            self.path = path

        def getresponse(self):
            if self.path == "/containers/collector-id/exec":
                identifier = f"heartbeat{len(heartbeat)}"
                marker = engine_event("collector", "exec_create: python -c pass")
                marker["Actor"]["ID"] = "foreign-collector" if wrong_owner else "collector-id"
                marker["Actor"]["Attributes"]["execID"] = identifier
                heartbeat.append(marker)
                body = json.dumps({"Id": identifier}).encode()
            elif self.path.startswith("/containers/") and self.path.endswith("/json"):
                body = b'{"Id":"collector-id"}'
            elif self.path.startswith("/containers/"):
                raise AssertionError(f"unexpected container mutation: {self.path}")
            elif self.path == "/info":
                body = b'{"SystemTime":"2026-10-15T00:00:00Z"}'
            elif self.path.startswith("/events?"):
                if len(heartbeat) == 1:
                    snapshot = heartbeat
                elif len(heartbeat) == 2:
                    snapshot = ([heartbeat[0]] if not evict else []) + records + [heartbeat[1]]
                else:
                    raise RuntimeError("journal exhausted test events")
                body = b"".join(json.dumps(record).encode() + b"\n" for record in snapshot)
            else:
                raise AssertionError(self.path)
            response = io.BytesIO(body)
            response.status = 200
            return response

        def close(self):
            pass

    class Socket:
        def settimeout(self, timeout):
            assert timeout > 0

        def connect(self, path):
            assert path == "/var/run/docker.sock"

    monkeypatch.setattr(http.client, "HTTPConnection", Connection)
    monkeypatch.setattr(socket, "socket", lambda *_args: Socket())
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    return requests


def test_collector_requires_observed_markers_and_keeps_all_attempts(monkeypatch, capsys):
    requests = wire_engine(monkeypatch, [engine_event("crawl4ai-arm"), engine_event("crawl4ai"),
                              engine_event("crawl4ai", "die"), engine_event("crawl4ai-end")])
    withdrawals._collect("crawl4ai", "crawl4ai-arm", "crawl4ai-end", 30)
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert records[0] == {"ready": True}
    assert records[1] == {"armed": True}
    assert records[2]["complete"] is True
    assert [record["action"] for record in records[2]["events"]] == ["create", "die"]
    mutations = [(method, path, json.loads(body)) for method, path, body in requests if method != "GET"]
    assert len(mutations) == 2
    assert all(method == "POST" and path == "/containers/collector-id/exec"
               and payload == {"Cmd": ["python", "-c", "pass"], "AttachStdout": False,
                               "AttachStderr": False, "AttachStdin": False}
               for method, path, payload in mutations)


@pytest.mark.parametrize("records", [[], [engine_event("crawl4ai-end")],
    [engine_event("crawl4ai-arm")] + [engine_event("crawl4ai", "create")] * 128
    + [engine_event("crawl4ai-end")]])
def test_collector_rejects_eof_missing_arming_and_overflow(monkeypatch, records):
    wire_engine(monkeypatch, records)
    with pytest.raises(RuntimeError):
        withdrawals._collect("crawl4ai", "crawl4ai-arm", "crawl4ai-end", 30)


def test_collector_rejects_cache_eviction_even_with_a_final_barrier(monkeypatch):
    wire_engine(monkeypatch, [engine_event("crawl4ai-arm"), engine_event("crawl4ai-end")], evict=True)
    with pytest.raises(RuntimeError, match="lost.*anchor"):
        withdrawals._collect("crawl4ai", "crawl4ai-arm", "crawl4ai-end", 30)


def test_collector_rejects_an_exec_anchor_owned_by_another_container(monkeypatch):
    wire_engine(monkeypatch, [], wrong_owner=True)
    with pytest.raises(RuntimeError, match="lost.*anchor"):
        withdrawals._collect("crawl4ai", "crawl4ai-arm", "crawl4ai-end", 30)


def test_cleanup_removes_only_recorded_services(monkeypatch, tmp_path):
    path = tmp_path / "lifecycle.json"
    path.write_text(json.dumps({"owner": "exact", "services": ["exact-first", "exact-second"]}))
    removed = []
    def inspect(arguments, **_kwargs):
        class Inspection:
            returncode = 0
            stdout = json.dumps([{"Spec": {"Name": arguments[-1], "Labels": {
                "crawl4ai.withdrawal.owner": "exact"}}}])
        return Inspection()
    monkeypatch.setattr(withdrawals.subprocess, "run", inspect)
    monkeypatch.setattr(withdrawals, "_docker", lambda *arguments: removed.append(arguments))
    withdrawals.cleanup(path)
    assert removed == [("service", "rm", "exact-first"), ("service", "rm", "exact-second")]
    assert not path.exists()


def failed_collector(monkeypatch, tmp_path):
    monkeypatch.setattr(withdrawals, "ready_nodes", lambda: {"node1": "worker"})
    collector = withdrawals.Withdrawals("crawl4ai", "image", tmp_path / "lifecycle.json", 30)
    collector.collectors["node1"] = ("collector", "task1", "container1")
    failed = {"ID": "task1", "NodeID": "node1", "Status": {
        "State": "failed", "Err": "task: non-zero exit (1)", "ContainerStatus": {
            "ContainerID": "container1", "ExitCode": 1}}}
    monkeypatch.setattr(collector, "_task", lambda _service: failed)
    return collector


def guard_detail(collector):
    with pytest.raises(RuntimeError) as failure:
        collector._guard("node1")
    return json.loads(str(failure.value).split(": ", 1)[1])


def test_failed_collector_reports_its_final_state_and_output(monkeypatch, tmp_path):
    collector = failed_collector(monkeypatch, tmp_path)

    class Logs:
        stdout = '{"ready": true}\n'
        stderr = "TimeoutError: timed out\n"
    monkeypatch.setattr(withdrawals.subprocess, "run", lambda *_args, **_kwargs: Logs())
    detail = guard_detail(collector)
    assert detail["state"] == "failed" and detail["exit"] == 1 and not detail["replaced"]
    assert detail["output"].endswith("TimeoutError: timed out\n")


def test_unreadable_collector_logs_keep_the_guard_failure(monkeypatch, tmp_path):
    collector = failed_collector(monkeypatch, tmp_path)

    def slow_logs(arguments, **kwargs):
        raise withdrawals.subprocess.TimeoutExpired(arguments, kwargs["timeout"])
    monkeypatch.setattr(withdrawals.subprocess, "run", slow_logs)
    detail = guard_detail(collector)
    assert detail["state"] == "failed" and "timed out after 30 seconds" in detail["output"]


def _collector_for_nodes(monkeypatch, tmp_path, nodes):
    monkeypatch.setattr(withdrawals, "ready_nodes", lambda: nodes)
    collector = withdrawals.Withdrawals("crawl4ai", "image", tmp_path / "lifecycle.json", 30)
    for node in nodes:
        collector.collectors[node] = (f"{collector.prefix}-{node}", f"task-{node}", f"container-{node}")
    return collector


def test_logs_reports_unreadable_node_and_command_when_node_unavailable(monkeypatch, tmp_path):
    collector = _collector_for_nodes(
        monkeypatch, tmp_path, {"node1id": "private-worker-1", "node2id": "private-worker-2"}
    )
    service = collector.collectors["node2id"][0]

    def run(command, **_kwargs):
        return withdrawals.subprocess.CompletedProcess(
            command, 1, "",
            "Error grabbing logs: rpc error: code = Unavailable desc = node node2id is not available\n",
        )

    monkeypatch.setattr(withdrawals.subprocess, "run", run)
    with pytest.raises(withdrawals.NodeLogsUnavailableError) as failure:
        collector._logs(service)
    message = str(failure.value)
    assert failure.value.exit_code == 1
    assert "node2id" in message
    assert f"docker service logs --raw {service}" in message
    assert "is not available" in message
    assert "private-worker-2" not in message


@pytest.mark.parametrize(("returncode", "stdout", "stderr"), [
    (1, '{"ready": true}\n', "Error grabbing logs: rpc error: code = Unavailable desc = node node1id is not available\n"),
    (0, '{"ready": true}\n', "Error grabbing logs: rpc error: code = Unavailable desc = node node1id is not available\n"),
])
def test_logs_fails_closed_on_partial_stdout_or_zero_exit_log_error(
    monkeypatch, tmp_path, returncode, stdout, stderr
):
    collector = _collector_for_nodes(monkeypatch, tmp_path, {"node1id": "private-worker-1"})
    service = collector.collectors["node1id"][0]
    monkeypatch.setattr(
        withdrawals.subprocess, "run",
        lambda command, **_kwargs: withdrawals.subprocess.CompletedProcess(command, returncode, stdout, stderr),
    )
    with pytest.raises(withdrawals.NodeLogsUnavailableError) as failure:
        collector._logs(service)
    message = str(failure.value)
    assert failure.value.exit_code == returncode
    assert "node1id" in message
    assert "partial_lines=1" in message
    assert f"docker service logs --raw {service}" in message


def test_logs_reports_timeout_as_unreadable_node_with_command(monkeypatch, tmp_path):
    collector = _collector_for_nodes(monkeypatch, tmp_path, {"node1id": "private-worker-1"})
    service = collector.collectors["node1id"][0]

    def slow_logs(command, **kwargs):
        raise withdrawals.subprocess.TimeoutExpired(
            command, kwargs["timeout"],
            output=b'{"ready": true}\n',
            stderr=b"Error grabbing logs: rpc error: code = Unavailable desc = node node1id is not available",
        )

    monkeypatch.setattr(withdrawals.subprocess, "run", slow_logs)
    with pytest.raises(withdrawals.NodeLogsUnavailableError) as failure:
        collector._logs(service)
    message = str(failure.value)
    assert failure.value.exit_code is None
    assert "timed out" in message
    assert "node1id" in message
    assert "partial_lines=1" in message
    assert f"docker service logs --raw {service}" in message


def test_finish_and_start_diagnose_all_unreadable_nodes(monkeypatch, tmp_path):
    nodes = {"node1id": "private-worker-1", "node2id": "private-worker-2", "node3id": "private-worker-3"}
    collector = _collector_for_nodes(monkeypatch, tmp_path, nodes)
    monkeypatch.setattr(withdrawals, "census", lambda _app: [])
    monkeypatch.setattr(withdrawals.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(collector, "_create", lambda name, *_args: name)
    monkeypatch.setattr(collector, "_marker", lambda *_args: None)
    monkeypatch.setattr(
        collector, "_task",
        lambda service, pending=False: {
            "ID": f"task-{service}", "NodeID": service.rsplit("-", 1)[-1],
            "Status": {"State": "complete", "ContainerStatus": {"ContainerID": f"c-{service}", "ExitCode": 0}},
        },
    )
    monkeypatch.setattr(collector, "_guard", lambda *_args, **_kwargs: None)

    def run(command, **_kwargs):
        service = command[-1]
        node = service.rsplit("-", 1)[-1]
        if node == "node1id":
            return withdrawals.subprocess.CompletedProcess(
                command, 0, '{"ready": true}\n{"armed": true}\n{"complete": true, "events": []}\n', ""
            )
        return withdrawals.subprocess.CompletedProcess(
            command, 1, "",
            f"Error grabbing logs: rpc error: code = Unavailable desc = node {node} is not available\n",
        )

    monkeypatch.setattr(withdrawals.subprocess, "run", run)
    with pytest.raises(withdrawals.NodeLogsUnavailableError) as finish_failure:
        collector.finish([])
    finish_msg = str(finish_failure.value)
    assert "node2id" in finish_msg and "node3id" in finish_msg
    assert "node1id" not in finish_msg
    assert "private-worker-" not in finish_msg

    # Verify start() also reports all unreadable nodes together.
    collector_start = withdrawals.Withdrawals("crawl4ai", "image", tmp_path / "start.json", 30)
    monkeypatch.setattr(collector_start, "_create", lambda name, *_args: name)
    monkeypatch.setattr(collector_start, "_marker", lambda *_args: None)
    monkeypatch.setattr(
        collector_start, "_task",
        lambda service, pending=False: {
            "ID": f"task-{service}", "NodeID": service.rsplit("-", 1)[-1],
            "Status": {"State": "running", "ContainerStatus": {"ContainerID": f"c-{service}"}},
        },
    )
    with pytest.raises(withdrawals.NodeLogsUnavailableError) as start_failure:
        collector_start.start()
    start_msg = str(start_failure.value)
    assert "node2id" in start_msg and "node3id" in start_msg
    assert "node1id" not in start_msg
    assert "private-worker-" not in start_msg


def test_docker_helper_raises_named_command_error_instead_of_called_process_error(monkeypatch):
    monkeypatch.setattr(
        withdrawals.subprocess, "run",
        lambda command, **_kwargs: withdrawals.subprocess.CompletedProcess(
            command, 1, "", "permission denied\n"
        ),
    )
    with pytest.raises(withdrawals.DockerCommandError) as failure:
        withdrawals._docker("node", "ls", "-q")
    assert not isinstance(failure.value, withdrawals.subprocess.CalledProcessError)
    assert failure.value.exit_code == 1
    assert "docker node ls" in str(failure.value)
    assert "permission denied" in str(failure.value)


def test_probe_remaining_logs_preserves_peer_docker_command_error(monkeypatch, tmp_path):
    nodes = {"node1id": "private-worker-1", "node2id": "private-worker-2", "node3id": "private-worker-3"}
    collector = _collector_for_nodes(monkeypatch, tmp_path, nodes)
    monkeypatch.setattr(withdrawals, "census", lambda _app: [])
    monkeypatch.setattr(withdrawals.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(collector, "_create", lambda name, *_args: name)
    monkeypatch.setattr(collector, "_marker", lambda *_args: None)
    monkeypatch.setattr(
        collector, "_task",
        lambda service, pending=False: {
            "ID": f"task-{service}", "NodeID": service.rsplit("-", 1)[-1],
            "Status": {"State": "complete", "ContainerStatus": {"ContainerID": f"c-{service}", "ExitCode": 0}},
        },
    )
    monkeypatch.setattr(collector, "_guard", lambda *_args, **_kwargs: None)

    def run(command, **_kwargs):
        node = command[-1].rsplit("-", 1)[-1]
        if node == "node1id":
            return withdrawals.subprocess.CompletedProcess(
                command, 0, '{"complete": true, "events": []}\n', ""
            )
        if node == "node2id":
            return withdrawals.subprocess.CompletedProcess(
                command, 1, "",
                "Error grabbing logs: rpc error: code = Unavailable desc = node node2id is not available\n",
            )
        return withdrawals.subprocess.CompletedProcess(
            command, 1, "", "Error response from daemon: No such service\n"
        )

    monkeypatch.setattr(withdrawals.subprocess, "run", run)
    with pytest.raises(withdrawals.NodeLogsUnavailableError) as failure:
        collector.finish([])
    message = str(failure.value)
    assert "node2id" in message
    assert "node3id" in message
    assert "No such service" in message
    assert "node1id" not in message
    assert "private-worker-" not in message


def test_docker_helper_reports_timeout_as_docker_command_error(monkeypatch):
    def slow_docker(command, **kwargs):
        raise withdrawals.subprocess.TimeoutExpired(
            command, kwargs["timeout"], stderr=b"daemon stalled"
        )

    monkeypatch.setattr(withdrawals.subprocess, "run", slow_docker)
    with pytest.raises(withdrawals.DockerCommandError) as failure:
        withdrawals._docker("service", "ps", "--no-trunc", "-q", "crawl4ai")
    assert failure.value.exit_code is None
    assert "docker service ps" in str(failure.value)
    assert "timed out" in str(failure.value)
    assert "daemon stalled" in str(failure.value)


def test_logs_reports_invalid_json_as_docker_command_error(monkeypatch, tmp_path):
    collector = _collector_for_nodes(monkeypatch, tmp_path, {"node1id": "private-worker-1"})
    service = collector.collectors["node1id"][0]
    monkeypatch.setattr(
        withdrawals.subprocess, "run",
        lambda command, **_kwargs: withdrawals.subprocess.CompletedProcess(
            command, 0, '{"ready": true}\nnot-json\n', ""
        ),
    )
    with pytest.raises(withdrawals.DockerCommandError) as failure:
        collector._logs(service)
    assert not isinstance(failure.value, withdrawals.NodeLogsUnavailableError)
    assert failure.value.exit_code is None
    assert "node1id" in str(failure.value)
    assert "invalid JSON" in str(failure.value)
    assert f"docker service logs --raw {service}" in str(failure.value)
    assert "private-worker-1" not in str(failure.value)
