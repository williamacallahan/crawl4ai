"""A maintenance drain and the Actions deploy step contend for one Swarm claim."""

import os
import subprocess
import time
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def rollout(tmp_path):
    root = Path(__file__).resolve().parents[2]
    steps = yaml.safe_load((root / ".github/workflows/ci-deploy.yml").read_text())["jobs"]["deploy"]["steps"]
    deploy_step = next(step["run"] for step in steps if step.get("name") == "Deploy through the native Swarm VIP")
    recycle_steps = yaml.safe_load((root / ".github/workflows/crawl4ai-recycle.yml").read_text())["jobs"]["recycle"]["steps"]
    recycle_step = next(step["run"] for step in recycle_steps if step.get("name") == "Recycle crawl4ai replicas two at a time")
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
        '''format=${5:-}
snapshot() {
  if [ "$format" = '{{json .}}' ]; then
    printf '{"UpdateStatus":{"State":"%s","StartedAt":"%s"},"Spec":{"TaskTemplate":{"ForceUpdate":%s,"ContainerSpec":{"Labels":{"dokploy.deployment.id":"%s"}}}},"PreviousSpec":null}\\n' "$@"
  else
    printf '["%s","%s",%s,"%s"]\\n' "$@"
  fi
}
if [ "$1" = service ]; then
  [ -e "$CLAIM" ]
  case "$2" in
    inspect)
      if [ "$FAILED" = recycle-cancel ] && [ -e "$EVENTS.recycle" ]; then
        echo inspect >> "$EVENTS"
        exec /bin/sleep 8
      elif [ ! -e "$EVENTS.recycle" ]; then
        snapshot completed old 1 deployed
      elif [ "$RECYCLE_OUTCOME" = unobserved ]; then
        snapshot rollback_completed new 1 deployed
      elif [ "$RECYCLE_OUTCOME" = foreign ]; then
        snapshot completed new 2 foreign
      elif [ ! -e "$EVENTS.recycle-seen" ]; then
        touch "$EVENTS.recycle-seen"
        if [ "$RECYCLE_OUTCOME" = success ]; then
          echo previous-terminal >> "$EVENTS"
          snapshot completed old 1 deployed
        else
          snapshot updating new 2 deployed
        fi
      elif [ "$RECYCLE_OUTCOME" = success ]; then
        snapshot completed new 2 deployed
      elif [ "$RECYCLE_OUTCOME" = wrong-start ]; then
        snapshot rollback_completed foreign 1 deployed
      elif [ ! -e "$EVENTS.recycle-rollback" ]; then
        touch "$EVENTS.recycle-rollback"
        snapshot rollback_started new 1 deployed
      else
        snapshot rollback_completed new 1 deployed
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
    [ ! -e "$CLAIM" ] || { echo 'config already exists' >&2; exit 1; }
    printf 'deployid' > "$CLAIM"
    printf '%s' "${4#holder=}" > "$CLAIM.holder"
    echo acquire >> "$EVENTS"
    [ "$LOSE_CLAIM_REPLY" = 0 ] || exit 124
    cat "$CLAIM"
    ;;
  inspect)
    [ -e "$CLAIM" ] || exit 1
    printf '%s %s %s\\n' "$(cat "$CLAIM")" "$INSPECTED_NAME" "$(cat "$CLAIM.holder")"
    ;;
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
  evidence)
    if [ "$FAILED" = evidence-cancel ]; then exec /bin/sleep 8; fi
    ;;
  cleanup-withdrawals) [ "$CLEANUP_FAILS" = 0 ] ;;
  *) exit 2 ;;
esac
''',
    )
    claim = tmp_path / "claim"
    events = tmp_path / "events"

    def execute(*, maintenance=False, failed="", cleanup_fails=False, recycle=False,
                recycle_outcome="success", lose_claim_reply=False, inspected_name="crawl4ai-rollout-maintenance"):
        if maintenance:
            claim.write_text("maintenanceid")
            claim.with_suffix(".holder").write_text("fleet-maintenance")
        command = ["bash", "-c", recycle_step if recycle else deploy_step]
        env = {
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
            "RECYCLE_OUTCOME": recycle_outcome,
            "LOSE_CLAIM_REPLY": str(int(lose_claim_reply)),
            "INSPECTED_NAME": inspected_name,
        }
        cancel_on = {"evidence-cancel": "evidence", "recycle-cancel": "inspect"}.get(failed)
        if cancel_on:
            with subprocess.Popen(command, cwd=tmp_path, env=env, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
                deadline = time.monotonic() + 3
                while not events.exists() or cancel_on not in events.read_text().splitlines():
                    assert process.poll() is None and time.monotonic() < deadline
                    time.sleep(0.02)
                process.terminate()
                output, errors = process.communicate(timeout=4)
                result = subprocess.CompletedProcess(command, process.returncode, output, errors)
        else:
            result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=10)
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


def test_rollout_refuses_to_remove_config_resolved_by_a_wrong_name(rollout):
    result, events, holder = rollout(inspected_name="wrong-name")
    assert result.returncode == 1
    assert events == ["acquire", "monitor", "deploy", "evidence"]
    assert "maintenance claim retained" in result.stdout
    assert holder == "deployid"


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


@pytest.mark.parametrize("exact_name", [False, True])
def test_lost_claim_reply_requires_the_exact_attempts_config(rollout, exact_name):
    result, events, holder = rollout(
        lose_claim_reply=True,
        inspected_name="crawl4ai-rollout-maintenance" if exact_name else "wrong-name",
    )
    if exact_name:
        assert result.returncode == 0, result.stderr
        assert events == ["acquire", "monitor", "deploy", "evidence", "release"]
        assert holder is None
    else:
        assert result.returncode == 1
        assert events == ["acquire"]
        assert holder == "deployid"


@pytest.mark.parametrize("outcome", ["rollback", "unobserved", "wrong-start", "foreign"])
def test_recycle_discharges_failed_mutation_only_for_observed_rollback(rollout, outcome):
    result, events, holder = rollout(recycle=True, recycle_outcome=outcome)
    assert result.returncode == 1
    if outcome == "rollback":
        assert "Crawl4AI recycle rolled back" in result.stdout
        assert events == ["acquire", "recycle", "release"]
        assert holder is None
    else:
        assert "did not match" in result.stdout
        assert events == ["acquire", "recycle"]
        assert holder == "deployid"


def test_cancel_during_read_only_evidence_releases_claim_without_waiting_for_it(rollout):
    result, events, holder = rollout(failed="evidence-cancel")
    assert result.returncode == 143
    assert events == ["acquire", "monitor", "deploy", "evidence", "release"]
    assert holder is None


def test_cancel_during_recycle_inspection_retains_submitted_claim(rollout):
    result, events, holder = rollout(recycle=True, failed="recycle-cancel")
    assert result.returncode == 1
    assert "claim retained" in result.stdout
    assert events == ["acquire", "recycle", "inspect"]
    assert holder == "deployid"
