"""A maintenance drain and the Actions deploy step contend for one Swarm claim."""

import os
import subprocess
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def rollout(tmp_path):
    root = Path(__file__).resolve().parents[2]
    steps = yaml.safe_load((root / ".github/workflows/ci-deploy.yml").read_text())["jobs"]["deploy"]["steps"]
    deploy_step = next(step["run"] for step in steps if step.get("name") == "Deploy through the native Swarm VIP")
    recycle_steps = yaml.safe_load((root / ".github/workflows/crawl4ai-recycle.yml").read_text())["jobs"]["recycle"]["steps"]
    recycle_step = next(step["run"] for step in recycle_steps if "run" in step)
    helper = Path("deploy/docker/rollout_claim.sh")
    (tmp_path / helper.parent).mkdir(parents=True)
    (tmp_path / helper).write_text((root / helper).read_text())
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    def executable(path, script):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/bash\nset -eu\n" + script)
        path.chmod(0o700)

    executable(bin_dir / "timeout", 'shift\nexec "$@"\n')
    executable(bin_dir / "sleep", '/bin/sleep 0.02\n')
    executable(
        bin_dir / "docker",
        '''if [ "$1" = service ]; then
  [ -e "$CLAIM" ]
  case "$2" in
    inspect)
      if [ -e "$EVENTS.recycle-seen" ]; then
        printf '%s\\n' '{"UpdateStatus":{"State":"completed","StartedAt":"new"},"Spec":{"TaskTemplate":{"ForceUpdate":2}}}'
      else
        printf '%s\\n' '{"UpdateStatus":{"State":"completed","StartedAt":"old"},"Spec":{"TaskTemplate":{"ForceUpdate":1}}}'
        if [ -e "$EVENTS.recycle" ]; then touch "$EVENTS.recycle-seen"; echo previous-terminal >> "$EVENTS"; fi
      fi ;;
    update) touch "$EVENTS.recycle"; echo recycle >> "$EVENTS" ;;
    ps) echo new-tasks >> "$EVENTS" ;;
    *) exit 2 ;;
  esac
  exit
fi
[ "$1" = config ]
case "$2" in
  create)
    [ "${@: -2:1}" = crawl4ai-rollout-maintenance ]
    [ ! -e "$CLAIM" ] || exit 1
    printf 'deployid' > "$CLAIM"
    echo acquire >> "$EVENTS"
    cat "$CLAIM"
    ;;
  inspect) cat "$CLAIM" ;;
  rm)
    [ "$3" = "$(cat "$CLAIM")" ]
    rm "$CLAIM"
    echo release >> "$EVENTS"
    ;;
  *) exit 2 ;;
esac
''',
    )
    executable(
        tmp_path / ".venv/bin/python",
        '''[ "$(cat "$CLAIM")" = deployid ]
echo "$2" >> "$EVENTS"
case "$2" in
  monitor)
    touch "$ROLLOUT_MONITOR_ARMED_PATH"
    until [ -e "$ROLLOUT_MONITOR_STOP_PATH" ]; do sleep; done
    ;;
  deploy)
    [ "$FAILED" != pending ] || { touch "$ROLLOUT_MONITOR_PATH.submission"; exit 1; }
    [ "$FAILED" != deploy ]
    ;;
  evidence) ;;
  cleanup-withdrawals) [ "$CLEANUP_FAILS" = 0 ] ;;
  *) exit 2 ;;
esac
''',
    )
    claim = tmp_path / "claim"
    events = tmp_path / "events"

    def execute(*, maintenance=False, failed="", cleanup_fails=False, recycle=False):
        if maintenance:
            claim.write_text("maintenanceid")
        result = subprocess.run(
            ["bash", "-c", recycle_step if recycle else deploy_step],
            cwd=tmp_path,
            env={
                **os.environ,
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "HOME": str(tmp_path),
                "IMAGE": "ci-test-image",
                "APPLICATION_ID": "ci-test-application",
                "SERVICE": "ci-test-service",
                "IMAGE_DIGEST": "ci-test-digest",
                "GITHUB_RUN_ID": "1",
                "GITHUB_RUN_ATTEMPT": "1",
                "EVENTS": str(events),
                "CLAIM": str(claim),
                "FAILED": failed,
                "CLEANUP_FAILS": str(int(cleanup_fails)),
            },
            capture_output=True,
            text=True,
            timeout=10,
        )
        return (
            result,
            events.read_text().splitlines() if events.exists() else [],
            claim.read_text() if claim.exists() else None,
        )

    return execute


def test_maintenance_claim_refuses_before_starting_any_verification(rollout):
    result, events, holder = rollout(maintenance=True)
    assert result.returncode == 1
    assert "maintenance claim unavailable; verification did not start" in result.stdout
    assert events == []
    assert holder == "maintenanceid"


def test_rollout_holds_claim_until_final_evidence(rollout):
    result, events, holder = rollout()
    assert result.returncode == 0, result.stderr
    assert events == ["acquire", "monitor", "deploy", "evidence", "release"]
    assert holder is None


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_failed_deploy_releases_claim_only_after_successful_cleanup(rollout, cleanup_fails):
    result, events, holder = rollout(failed="deploy", cleanup_fails=cleanup_fails)
    assert result.returncode == 1
    assert events[:4] == ["acquire", "monitor", "deploy", "cleanup-withdrawals"]
    if cleanup_fails:
        assert events[4:] == []
        assert holder == "deployid"
    else:
        assert events[4:] == ["release"]
        assert holder is None


def test_unknown_deployment_outcome_keeps_claim_after_cleanup(rollout):
    result, events, holder = rollout(failed="pending")
    assert result.returncode == 1
    assert events == ["acquire", "monitor", "deploy", "cleanup-withdrawals"]
    assert holder == "deployid"


def test_scheduled_recycle_defers_to_maintenance_without_mutating(rollout):
    result, events, holder = rollout(maintenance=True, recycle=True)
    assert result.returncode == 0
    assert "recycle deferred" in result.stdout
    assert events == []
    assert holder == "maintenanceid"


def test_scheduled_recycle_waits_past_previous_terminal_status(rollout):
    result, events, holder = rollout(recycle=True)
    assert result.returncode == 0, result.stderr
    assert events == ["acquire", "recycle", "previous-terminal", "new-tasks", "release"]
    assert holder is None
