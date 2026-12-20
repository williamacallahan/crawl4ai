"""
R7 container/deployment posture - static parse of the deployment artifacts.

These assert the hardening is declared in the Dockerfile / docker-compose.yml /
supervisord.conf. The RUNTIME acceptance gate (the hardened image builds,
Chromium starts without --no-sandbox under userns/seccomp, the read-only rootfs
+ tmpfs work, redis truly requires auth) needs an actual `docker build` + boot
and is tracked as build-gated; it is out of scope for this offline suite.
"""

import os
import re

import pytest

pytestmark = pytest.mark.posture

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DOCKER_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _read(path):
    with open(path) as f:
        return f.read()


@pytest.fixture(scope="module")
def dockerfile():
    return _read(os.path.join(REPO_ROOT, "Dockerfile"))


@pytest.fixture(scope="module")
def compose():
    return _read(os.path.join(REPO_ROOT, "docker-compose.yml"))


@pytest.fixture(scope="module")
def supervisord():
    return _read(os.path.join(DOCKER_DIR, "supervisord.conf"))


class TestDockerfile:
    def test_no_redis_expose(self, dockerfile):
        # No active EXPOSE 6379 line (commented references are fine).
        for line in dockerfile.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            assert not re.match(r"EXPOSE\s+.*\b6379\b", stripped), \
                "redis port 6379 must not be EXPOSEd"

    def test_app_dir_root_owned_readonly(self, dockerfile):
        assert "chown -R root:root ${APP_HOME}" in dockerfile
        assert "chmod -R a-w ${APP_HOME}" in dockerfile

    def test_artifact_dir_created_0700(self, dockerfile):
        assert "/var/lib/crawl4ai/outputs" in dockerfile
        assert "chmod 700 /var/lib/crawl4ai/outputs" in dockerfile

    def test_playwright_installs_directly_into_runtime_cache(self, dockerfile):
        runtime_cache = "PLAYWRIGHT_BROWSERS_PATH=/home/appuser/.cache/ms-playwright"
        assert dockerfile.count(runtime_cache) == 1
        assert "cp -r /root/.cache/ms-playwright" not in dockerfile
        assert "chown -R appuser:appuser /home/appuser/.cache" in dockerfile

    def test_runs_as_non_root(self, dockerfile):
        assert re.search(r"^USER\s+appuser", dockerfile, re.MULTILINE)

    def test_runtime_image_excludes_repo_metadata_and_test_manifests(self, dockerfile):
        assert "COPY . /tmp/project" not in dockerfile
        assert "--mount=type=bind,source=.,target=/tmp/project" in dockerfile
        assert "COPY deploy/docker/* ${APP_HOME}/" not in dockerfile
        assert "rm -rf ${APP_HOME}/tests" in dockerfile
        dockerignore = _read(os.path.join(REPO_ROOT, ".dockerignore")).splitlines()
        assert "sbom" in dockerignore

    def test_redis_apt_keyring_uses_current_deb_key_endpoint(self, dockerfile):
        assert "https://packages.redis.io/gpg" not in dockerfile
        assert "https://packages.redis.io/keys/deb" in dockerfile


class TestSupervisord:
    def test_redis_requires_password(self, supervisord):
        assert "--requirepass" in supervisord

    def test_redis_bound_loopback_with_optional_ipv6(self, supervisord):
        assert "--bind 127.0.0.1 -::1" in supervisord

    def test_gunicorn_bind_is_env_driven(self, supervisord):
        # entrypoint.sh resolves GUNICORN_BIND (loopback unless a credential).
        assert "ENV_GUNICORN_BIND" in supervisord

    def test_gunicorn_request_limits(self, supervisord):
        assert "--limit-request-line" in supervisord

    def test_gunicorn_drain_outlives_the_llm_attempt(self, supervisord):
        gunicorn = supervisord.split("[program:gunicorn]", maxsplit=1)[1]
        assert "--graceful-timeout 330" in gunicorn
        assert "stopsignal=TERM" in gunicorn
        assert "stopwaitsecs=360" in gunicorn

    def test_gunicorn_trusts_dynamic_ingress_proxy_addresses(self, supervisord):
        assert (
            '--forwarded-allow-ips "127.0.0.1,::1,10.0.0.0/8,'
            '172.16.0.0/12,192.168.0.0/16"' in supervisord
        )


class TestCompose:
    def test_cap_drop_all(self, compose):
        assert "cap_drop" in compose and "ALL" in compose

    def test_no_new_privileges(self, compose):
        assert "no-new-privileges:true" in compose

    def test_read_only_rootfs(self, compose):
        assert re.search(r"read_only:\s*true", compose)

    def test_no_host_dev_shm_bind(self, compose):
        assert "/dev/shm:/dev/shm" not in compose
        assert "shm_size" in compose

    def test_pids_limit(self, compose):
        # Parse, don't grep: a raw-text search matched the word "pids_limit"
        # inside a comment and guarded nothing. The cap lives under
        # deploy.resources.limits (not pids_limit) for Compose v5 compatibility.
        import yaml

        base = yaml.safe_load(compose)["x-base-config"]
        assert "pids_limit" not in base
        assert base["deploy"]["resources"]["limits"]["pids"] == 512

    def test_read_only_runtime_tmpfs_are_appuser_owned(self, compose):
        assert "/var/lib/crawl4ai/outputs:uid=999,gid=999,mode=0700" in compose
        assert "/home/appuser/.crawl4ai:uid=999,gid=999,mode=0700" in compose
        assert "/home/appuser/.gunicorn:uid=999,gid=999,mode=0700" in compose

    def test_redis_state_is_a_named_volume_not_tmpfs(self, compose):
        """This fork keeps Redis state DURABLE, diverging from upstream here.

        Upstream mounts /var/lib/redis as tmpfs, which discards every queued and
        leased job on each container recreate. /crawl/job is a durable contract
        backed by a Redis Stream that supervised workers consume, so the state
        must outlive the container. Ownership still lands on appuser: Dockerfile
        creates /var/lib/redis as appuser:appuser and Docker seeds a new named
        volume from the image, ownership included. Every other hardening
        assertion in this class still applies.
        """
        assert "/var/lib/redis:uid=999,gid=999,mode=0700" not in compose
        assert "crawl4ai-redis:/var/lib/redis" in compose

    def test_playwright_cache_is_not_shadowed(self, compose):
        assert "/home/appuser/.cache\n" not in compose
        assert "/home/appuser/.cache/url_seeder:uid=999,gid=999,mode=0700" in compose


class TestEntrypoint:
    def test_entrypoint_exists_and_resolves_bind(self):
        src = _read(os.path.join(DOCKER_DIR, "entrypoint.sh"))
        assert "GUNICORN_BIND" in src and "REDIS_PASSWORD" in src
        assert "127.0.0.1" in src  # loopback default when no credential


class TestSandboxOptOut:
    def test_default_keeps_no_sandbox(self, server_module, monkeypatch):
        monkeypatch.delenv("CRAWL4AI_CHROMIUM_SANDBOX", raising=False)
        assert "--no-sandbox" in server_module.get_default_browser_config().extra_args

    def test_opt_in_drops_no_sandbox(self, server_module, monkeypatch):
        # CRAWL4AI_CHROMIUM_SANDBOX=true -> run the renderer sandboxed.
        monkeypatch.setenv("CRAWL4AI_CHROMIUM_SANDBOX", "true")
        extra_args = server_module.get_default_browser_config().extra_args
        assert "--no-sandbox" not in extra_args
        # other flags are preserved
        assert "--disable-dev-shm-usage" in extra_args
