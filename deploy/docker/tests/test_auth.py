import os
import sys
from datetime import timedelta

import httpx
import jwt
import pytest

DOCKER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if DOCKER_DIR not in sys.path:
    sys.path.insert(0, DOCKER_DIR)

import auth


# These two pin the fork's GehirnInc-jwt -> PyJWT migration. Upstream 0.9.x made
# the same migration and replaced verify_token(HTTPAuthorizationCredentials),
# which raised HTTPException, with decode_token(str), which raises
# jwt.InvalidTokenError - enforcement now lives in AuthGateMiddleware. Same
# intent, retargeted at the surviving owner.
def test_access_token_round_trip_uses_locked_pyjwt():
    token = auth.create_access_token({"sub": "test@example.com"})

    assert auth.decode_token(token)["sub"] == "test@example.com"


def test_expired_access_token_is_rejected():
    token = auth.create_access_token(
        {"sub": "test@example.com"},
        expires_delta=timedelta(seconds=-1),
    )

    with pytest.raises(jwt.ExpiredSignatureError):
        auth.decode_token(token)


@pytest.mark.asyncio
async def test_comma_separated_api_tokens_each_authenticate(
    server_module, monkeypatch
):
    monkeypatch.setenv("CRAWL4AI_API_TOKEN", " old-token , new-token ,, ")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=server_module.app),
        base_url="http://test",
    ) as client:
        old = await client.get("/schema", headers={"Authorization": "Bearer old-token"})
        new = await client.get("/schema", headers={"Authorization": "Bearer new-token"})
        unknown = await client.get(
            "/schema", headers={"Authorization": "Bearer other-token"}
        )
        joined = await client.get(
            "/schema", headers={"Authorization": "Bearer old-token,new-token"}
        )

    assert old.status_code == 200
    assert new.status_code == 200
    assert unknown.status_code == 401
    assert joined.status_code == 401
    assert server_module._internal_service_auth_headers() == {
        "Authorization": "Bearer old-token"
    }


@pytest.mark.parametrize(
    "entry",
    [
        "[redacted]",
        "<redacted>",
        "REDACTED",
        "[masked]",
        "<masked>",
        "***REDACTED***",
        "***",
        "********",
        "••••••",
        "…",
        "...",
        "xxxx",
        "changeme",
        "placeholder",
        "your-token-here",
        "your_token",
    ],
)
def test_masking_placeholder_is_recognized(entry):
    assert auth.is_masking_placeholder(entry)


@pytest.mark.parametrize(
    "entry",
    ["real-token", "c4ai_9f3a8b7c", "a1b2c3d4-e5f6", "rotated.token", ""],
)
def test_a_real_token_or_blank_is_not_a_masking_placeholder(entry):
    assert not auth.is_masking_placeholder(entry)


@pytest.mark.parametrize(
    "entry",
    ["[redacted]", "[MASKED]", "<masked>", "***REDACTED***", "your_token"],
)
def test_startup_refuses_a_masking_placeholder_api_token(
    server_module, monkeypatch, caplog, entry
):
    """A masked/redacted value must fail the deploy, not become an admin token."""
    monkeypatch.setenv("CRAWL4AI_API_TOKEN", entry)
    monkeypatch.setenv("CRAWL4AI_JWT_ENABLED", "false")
    # Exposed bind: the refusal must come from the placeholder, not the
    # loopback-only rule a missing credential would trigger.
    monkeypatch.setenv("GUNICORN_BIND", "0.0.0.0:11235")

    with caplog.at_level("CRITICAL"):
        with pytest.raises(SystemExit) as refused:
            server_module._resolve_auth()

    assert refused.value.code == 1
    assert "masking placeholder" in caplog.text


def test_startup_refuses_a_placeholder_inside_the_token_list(
    server_module, monkeypatch, caplog
):
    """One placeholder in a rotation list still refuses the whole deploy."""
    monkeypatch.setenv("CRAWL4AI_API_TOKEN", "real-token,[redacted]")
    monkeypatch.setenv("GUNICORN_BIND", "0.0.0.0:11235")

    with caplog.at_level("CRITICAL"):
        with pytest.raises(SystemExit) as refused:
            server_module._resolve_auth()

    assert refused.value.code == 1
    assert "masking placeholder" in caplog.text


def test_startup_accepts_a_real_api_token(server_module, monkeypatch, caplog):
    """The guard is content-based; a real credential still starts the gate."""
    monkeypatch.setenv("CRAWL4AI_API_TOKEN", "real-operator-token")
    monkeypatch.setenv("GUNICORN_BIND", "0.0.0.0:11235")

    with caplog.at_level("INFO"):
        server_module._resolve_auth()  # must not raise

    assert "Auth gate active" in caplog.text


@pytest.mark.parametrize(
    ("env_token", "file_token", "expected_exit"),
    [
        ("[redacted]", "", 1),
        ("", "[redacted]", 1),
        ("test-old-token,test-new-token", "[redacted]", 0),
    ],
    ids=["env-mask", "config-mask", "env-override"],
)
def test_container_entrypoint_rejects_masks_before_supervisor(
    tmp_path, env_token, file_token, expected_exit
):
    """The container must exit before supervisord, not after a dead Gunicorn."""
    import subprocess

    (tmp_path / "config.yml").write_text(f'security:\n  api_token: "{file_token}"\n')
    fake_python = tmp_path / "python3"
    fake_python.write_text('#!/bin/sh\nexec "$TEST_PYTHON" "$@"\n')
    fake_python.chmod(0o755)
    fake_supervisor = tmp_path / "supervisord"
    fake_supervisor.write_text("#!/bin/sh\nprintf 'supervisor-started\\n'\n")
    fake_supervisor.chmod(0o755)

    result = subprocess.run(
        ["/bin/bash", os.path.join(DOCKER_DIR, "entrypoint.sh")],
        cwd=tmp_path,
        env={
            "PATH": f"{tmp_path}{os.pathsep}{os.defpath}",
            "PYTHONPATH": DOCKER_DIR,
            "TEST_PYTHON": sys.executable,
            "REDIS_HOST": "test-redis",
            "CRAWL4AI_API_TOKEN": env_token,
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == expected_exit, result.stderr
    assert ("supervisor-started" in result.stdout) == (expected_exit == 0)
    assert ("masking placeholder" in result.stderr) == (expected_exit == 1)
