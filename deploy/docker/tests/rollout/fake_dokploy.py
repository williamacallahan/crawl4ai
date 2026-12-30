"""A stand-in for the Dokploy API and the public health routes, for the rollout tests."""

import copy
from collections import defaultdict
from threading import Event
from urllib.parse import parse_qs, urlsplit

import rollout_http
import verify_rollout as rollout
from conftest import BASELINE, ELIGIBLE_NODES, SLOTS, application, health, service_spec
from test_rollout_tasks import route


NEW_DEPLOYMENT = "application-app-crawl4ai-1-1"


class Dokploy:
    """Records and wire shapes served by the Dokploy and health request boundary."""

    def __init__(self):
        self.app = application()
        self.spec = self._service(BASELINE, "baseline", "old", "old-start", 1)
        self.rows = [{"deploymentId": "old", "status": "done"}]
        self.ready = set(ELIGIBLE_NODES)
        self.labeled = set(ELIGIBLE_NODES)
        self.posts = []
        self.active_config = False
        self.outcome = "completed"
        self.lost_response = False
        self.refused = False
        self.update_error = False
        self.after_sleep = None
        self.wait_for_maintenance_after_update = False
        self.task_drift = None
        self.healthy_slots = len(SLOTS)
        self.clock = 0
        self.samples = defaultdict(int)
        self.queue = []
        self.during_baseline = None
        self.before_update = None
        self.before_worker = None
        self.during_admission_route = None
        self.predecessor = None
        self.predecessor_until = 0
        self.rollout_started = None
        self.candidate_seen = Event()
        self.leaderless = self.unheard = range(0)

    def _service(self, image, revision, stamp, started, version):
        spec = service_spec(image, revision, self.app["placementSwarm"])
        spec["Name"] = "crawl4ai"
        spec["TaskTemplate"]["ContainerSpec"]["Labels"]["dokploy.deployment.id"] = stamp
        return {"ID": "service-id", "Version": {"Index": version}, "Spec": spec,
                "UpdateStatus": {"State": "completed", "StartedAt": started}}

    def _task(self, index):
        version = self.spec["Version"]["Index"]
        container = copy.deepcopy(self.spec["Spec"]["TaskTemplate"]["ContainerSpec"])
        task = {"ID": f"task-{version}-{index}", "Slot": index, "ServiceID": self.spec["ID"],
                "DesiredState": "running", "Spec": {"ContainerSpec": container},
                "Status": {"State": "running", "ContainerStatus": {"ContainerID": self._container_id(index)}}}
        if index == 1 and self.task_drift:
            self.task_drift(task)
        return task

    def _container_id(self, index):
        return f'{self.spec["Version"]["Index"]:06x}{index:06x}' + "0" * 52

    def get(self, url, api_key=None, *, probe=None):
        parsed = urlsplit(url)
        if parsed.path == "/health":
            if probe is None and self.during_baseline is not None:
                action, self.during_baseline = self.during_baseline, None
                action()
            if self.outcome == "slow" and self.spec["UpdateStatus"]["StartedAt"] == "new-start":
                if probe is None:
                    assert self.candidate_seen.wait(3), "monitor stopped before the candidate was reachable"
                else:
                    self.candidate_seen.set()
            key = (parsed.netloc, probe is not None)
            index = self.samples[key] % self.healthy_slots + 1
            self.samples[key] += 1
            if probe is not None:
                probe["correlation_verified"] = True
            revision = self.spec["Spec"]["TaskTemplate"]["ContainerSpec"]["Labels"]["otel.service.version"]
            return health(self._container_id(index)[:12], revision=revision)
        assert api_key == "key"
        params = {key: values[0] for key, values in parse_qs(parsed.query).items()}
        operation = parsed.path.removeprefix("/api/")
        if self.clock in self.leaderless and operation.startswith(("docker.", "swarm.")):
            return None
        if operation == "application.one":
            return copy.deepcopy(self.app)
        if operation == "application.readTraefikConfig":
            if self.posts and self.during_admission_route is not None:
                action, self.during_admission_route = self.during_admission_route, None
                action()
            return route()
        if operation == "deployment.all":
            return copy.deepcopy(self.rows)
        if operation == "deployment.queueList":
            return copy.deepcopy(self.queue)
        if operation == "docker.getConfig":
            name = params["containerId"]
            if name == "crawl4ai-rollout-maintenance":
                return {"ID": "maintenance-id", "Spec": {"Name": name}} if self.active_config else None
            if name == "crawl4ai":
                return copy.deepcopy(self.spec)
            if self.predecessor and name == self.predecessor["ID"]:
                predecessor = copy.deepcopy(self.predecessor)
                if self.clock >= self.predecessor_until:
                    predecessor["Status"]["State"] = "shutdown"
                return predecessor
            return self._task(int(name.rsplit("-", 1)[1]))
        if operation == "docker.getServiceContainersByAppName":
            running = [
                {"containerId": f"task-{self.spec['Version']['Index']}-{i}", "name": f"crawl4ai.{i}",
                 "state": "running", "node": sorted(ELIGIBLE_NODES)[i - 1], "currentState": "Running 1h"}
                for i in SLOTS
            ]
            if self.predecessor:
                running.append({"state": "shutdown", "containerId": self.predecessor["ID"],
                                "node": min(ELIGIBLE_NODES), "currentState": "Running 2s"})
            return running
        if operation == "swarm.getNodes":
            return [{"ID": node, "Hostname": node, "Status": "Unknown" if self.clock in self.unheard else "Ready" if node in self.ready else "Down",
                     "Availability": "Active"} for node in sorted(ELIGIBLE_NODES)]
        if operation == "swarm.getNodeInfo":
            node = params["nodeId"]
            labels = {"crawl4ai-eligible": "true"} if node in self.labeled else {}
            return {"ID": node, "Description": {"Hostname": node}, "Status": {"State": "ready"},
                    "Spec": {"Availability": "active", "Labels": labels}}
        raise AssertionError(operation)

    def sleep(self, seconds):
        self.clock += seconds
        if self.after_sleep is not None:
            action, self.after_sleep = self.after_sleep, None
            action()
        if self.outcome == "slow" and self.rollout_started is not None:
            age = self.clock - self.rollout_started
            if age >= 60:
                self.rows[0]["status"] = "done"
            if age >= 90:
                self.spec["UpdateStatus"]["State"] = "completed"

    def post(self, url, api_key, payload):
        assert api_key == "key"
        operation = urlsplit(url).path.removeprefix("/api/")
        self.posts.append((operation, copy.deepcopy(payload)))
        if operation == "application.update":
            if self.before_update is not None:
                action, self.before_update = self.before_update, None
                action()
            if self.update_error:
                raise rollout_http.CurlError("uncertain update", 28)
            if "expectedDockerImage" in payload:
                if (payload.pop("expectedDockerImage"), payload.pop("expectedLabelsSwarm")) != (
                    self.app["dockerImage"], self.app["labelsSwarm"],
                ):
                    raise rollout_http.CurlError("application metadata no longer matches", 22)
            self.app.update(payload)
            if self.wait_for_maintenance_after_update:
                self.active_config = True
                self.after_sleep = lambda: setattr(self, "active_config", False)
            return
        assert operation == "application.deploy"
        assert not self.active_config
        if self.refused:
            raise rollout_http.HttpStatusError("refused", 409, None)
        key = payload.get("idempotencyKey")
        deployment_id = f"application-{payload['applicationId']}-{key}" if key else "new"
        if self.before_worker is not None:
            action, self.before_worker = self.before_worker, None
            self.rows.insert(0, {"deploymentId": deployment_id, "title": payload["title"],
                                 "description": payload["description"], "status": "running"})
            self.after_sleep = lambda: self.finish_deploy(payload, deployment_id, action)
        else:
            self.finish_deploy(payload, deployment_id)
        if self.lost_response:
            raise rollout_http.CurlError("uncertain deploy", 28)
        return {"deploymentId": deployment_id}

    def finish_deploy(self, payload, deployment_id, before_worker=None):
        if before_worker is not None:
            before_worker()
            self.rows.pop(0)
        if self.predecessor_until:
            self.predecessor = self._task(1)
            self.predecessor["DesiredState"] = "shutdown"
        expected = (payload.get("expectedDockerImage"), payload.get("expectedLabelsSwarm"))
        conflict = expected[0] is not None and expected != (self.app["dockerImage"], self.app["labelsSwarm"])
        if self.outcome != "no-row":
            self.rows = [{"deploymentId": deployment_id, "title": payload["title"],
                          "description": payload["description"], "status": "error" if conflict else "done"}, *self.rows]
        if not conflict and self.outcome not in {"stale", "no-row"}:
            stamp = "foreign" if self.outcome == "foreign" else deployment_id
            self.spec = self._service(self.app["dockerImage"], self.app["labelsSwarm"]["otel.service.version"],
                                      stamp, "new-start", 2)
            self.spec["Spec"]["TaskTemplate"]["ContainerSpec"]["Env"] = [
                line for line in self.app["env"].splitlines() if "=" in line
            ]
            if self.outcome == "slow":
                self.rollout_started = self.clock
                self.rows[0]["status"] = "running"
                self.spec["UpdateStatus"]["State"] = "updating"
            if self.outcome in {"paused", "rollback_paused", "rollback_completed"}:
                self.spec["UpdateStatus"]["State"] = self.outcome
            if self.outcome == "changed-start":
                self.spec["UpdateStatus"]["State"] = "updating"
                self.after_sleep = lambda: self.spec["UpdateStatus"].update(State="completed", StartedAt="other-start")

    def deploy(self, *, recycle=False):
        snapshot, rows = rollout._wait_idle("https://dokploy", "key", "app", "crawl4ai", 30, recycle=recycle)
        return rollout._deploy("https://dokploy", "key", "app", snapshot, rows, 30, admission_deadline=30, recycle=recycle)
