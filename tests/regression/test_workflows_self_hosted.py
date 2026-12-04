"""Only the isolated CI unit gate runs on a GitHub-hosted runner."""

from pathlib import Path

import pytest
import yaml

WORKFLOWS = sorted((Path(__file__).resolve().parents[2] / ".github" / "workflows").glob("*.yml"))


@pytest.mark.parametrize("workflow", WORKFLOWS, ids=lambda path: path.name)
def test_only_ci_unit_tests_run_on_github_hosted(workflow):
    jobs = yaml.safe_load(workflow.read_text())["jobs"]
    hosted = {}
    for name, job in jobs.items():
        if "uses" in job:
            continue
        selector = job.get("runs-on")
        labels = selector if isinstance(selector, list) else [selector]
        if "self-hosted" not in labels:
            hosted[name] = selector
    expected = {"test": "ubuntu-24.04"} if workflow.name == "ci-deploy.yml" else {}
    assert hosted == expected, f"{workflow.name} GitHub-hosted jobs: {hosted}"


def test_workflows_found():
    assert WORKFLOWS, "no workflow files found; the guard would pass vacuously"
