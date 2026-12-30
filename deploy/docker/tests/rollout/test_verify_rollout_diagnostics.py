import sys

import pytest

import rollout_http
import verify_rollout as rollout


def test_cli_prints_only_an_estate_free_failure_line(monkeypatch, capsys):
    location = "https://private.example/health"

    def fail(*, recycle):
        assert recycle
        raise rollout_http.CurlError(f"Failed to connect to {location}", 7)

    monkeypatch.setattr(rollout, "_run", fail)
    monkeypatch.setattr(sys, "argv", ["verify_rollout.py", "recycle"])
    with pytest.raises(rollout_http.CurlError, match=location):
        rollout.main()
    public, = capsys.readouterr().out.splitlines()
    assert public.startswith("rollout failure: command=recycle ")
    assert "error=CurlError exit=7" in public
    assert location not in public


def test_cli_keeps_the_original_failure_if_summary_generation_fails(monkeypatch, capsys):
    def fail(*, recycle):
        raise ValueError("original error")

    def summary_failed(*_args):
        raise RuntimeError("summary failed")

    monkeypatch.setattr(rollout, "_run", fail)
    monkeypatch.setattr(rollout, "_public_failure", summary_failed)
    monkeypatch.setattr(sys, "argv", ["verify_rollout.py", "deploy"])
    with pytest.raises(ValueError, match="original error"):
        rollout.main()
    assert capsys.readouterr().out == "rollout failure: command=deploy error=ValueError\n"
