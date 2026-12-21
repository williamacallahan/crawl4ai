#!/usr/bin/env bash
# entrypoint.sh - resolve the socket-level egress/auth posture before supervisord.
#
# This is the authoritative socket-level guard (gunicorn binds the socket, not
# Python). It must agree with the in-process _resolve_auth() check in server.py.
set -euo pipefail

# --- Redis password: prefer a mounted secret, else an existing env var. ------
if [[ -z "${REDIS_PASSWORD:-}" && -f /run/secrets/redis_password ]]; then
    REDIS_PASSWORD="$(cat /run/secrets/redis_password)"
fi
if [[ -z "${REDIS_PASSWORD:-}" && -n "${REDIS_PASSWORD_FROM_HOST:-}" ]]; then
    REDIS_PASSWORD="${REDIS_PASSWORD_FROM_HOST}"
fi
unset REDIS_PASSWORD_FROM_HOST
if [[ -n "${REDIS_SENTINELS:-}" ]]; then
    EMBEDDED_REDIS=false
else
    case "${REDIS_HOST:-localhost}" in
        ""|localhost|127.0.0.1|::1) EMBEDDED_REDIS=true ;;
        *) EMBEDDED_REDIS=false ;;
    esac
fi
if [[ -z "${REDIS_PASSWORD:-}" && "${EMBEDDED_REDIS}" == "true" ]]; then
    echo "entrypoint: embedded Redis requires an existing operator-managed REDIS_PASSWORD." >&2
    exit 1
fi
# An external Redis may deliberately be protected by network isolation only.
# Do not fabricate a password that only the client knows: that would make an
# unprotected sidecar reject every authenticated request.  Export an empty
# value so supervisord interpolation and redis_config share the same posture.
export REDIS_PASSWORD="${REDIS_PASSWORD:-}"
export REDIS_SENTINELS="${REDIS_SENTINELS:-}"

# --- API token: prefer a mounted secret, else an existing env var. -----------
if [[ -z "${CRAWL4AI_API_TOKEN:-}" && -f /run/secrets/api_token ]]; then
    export CRAWL4AI_API_TOKEN="$(cat /run/secrets/api_token)"
fi
if [[ -z "${CRAWL4AI_API_TOKEN:-}" && -n "${CRAWL4AI_API_TOKEN_FROM_HOST:-}" ]]; then
    export CRAWL4AI_API_TOKEN="${CRAWL4AI_API_TOKEN_FROM_HOST}"
fi
unset CRAWL4AI_API_TOKEN_FROM_HOST

# --- Bind resolution: loopback unless a credential is present. ---------------
PORT="${CRAWL4AI_PORT:-11235}"
# Refuse a masking-placeholder token here, before supervisord starts: the
# socket-level guard must fail the container, not leave a dead Gunicorn under a
# live supervisord while the health check churns. server.py's lifespan guard is
# the in-process twin for direct Python/ASGI launches.
CONFIG_AUTH="$(PYTHONPATH="${PWD}${PYTHONPATH:+:$PYTHONPATH}" python3 -c '
import yaml
from auth import configured_api_tokens, refuse_masking_api_tokens

with open("config.yml") as config_file:
    security = (yaml.safe_load(config_file) or {}).get("security", {})
jwt_enabled = security.get("jwt_enabled", False)
assert isinstance(jwt_enabled, bool), "security.jwt_enabled must be a YAML boolean"
configured = security.get("api_token", "")
refuse_masking_api_tokens(configured_api_tokens(configured))
print(str(bool(configured)).lower(), str(jwt_enabled).lower())
')"
read -r CONFIG_API_TOKEN_SET CONFIG_JWT_ENABLED <<< "${CONFIG_AUTH}"
JWT_ENABLED="${CRAWL4AI_JWT_ENABLED_FROM_HOST:-${CRAWL4AI_JWT_ENABLED:-}}"
unset CRAWL4AI_JWT_ENABLED_FROM_HOST
if [[ -z "${JWT_ENABLED}" ]]; then
    JWT_ENABLED="${CONFIG_JWT_ENABLED}"
fi
case "${JWT_ENABLED,,}" in
    true|1|yes|on) JWT_ENABLED=true ;;
    false|0|no|off) JWT_ENABLED=false ;;
    *) echo "entrypoint: invalid CRAWL4AI_JWT_ENABLED value" >&2; exit 1 ;;
esac
export CRAWL4AI_JWT_ENABLED="${JWT_ENABLED}"

if [[ -n "${CRAWL4AI_API_TOKEN:-}" || "${CONFIG_API_TOKEN_SET}" == "true" || "${JWT_ENABLED}" == "true" ]]; then
    # A credential is configured -> the operator may expose all interfaces.
    GUNICORN_BIND="${GUNICORN_BIND:-0.0.0.0:${PORT}}"
else
    # No credential -> refuse to expose; serve loopback only.
    GUNICORN_BIND="127.0.0.1:${PORT}"
    echo "entrypoint: no CRAWL4AI_API_TOKEN set; binding loopback only (${GUNICORN_BIND})." >&2
    echo "entrypoint: WARNING: this is the CONTAINER's loopback - published ports (-p ${PORT}:${PORT}) will NOT work; connections from the host will be reset." >&2
    echo "entrypoint: to make the server reachable, set CRAWL4AI_API_TOKEN (docker run -e CRAWL4AI_API_TOKEN=..., or 'export CRAWL4AI_API_TOKEN=...' before 'docker compose up'), then restart. (If you enabled security.jwt_enabled in a custom config.yml, set CRAWL4AI_JWT_ENABLED=true instead.)" >&2
fi
export GUNICORN_BIND

# Pre-initialize container-local SQLite databases (schema and WAL mode) once
# before supervisord forks gunicorn and crawl-job-worker processes.
if [[ -n "${HOME:-}" || -n "${CRAWL4_AI_BASE_DIRECTORY:-}" ]]; then
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    INIT_PYTHONPATH="${PWD}${PYTHONPATH:+:$PYTHONPATH}"
    if [[ -f "${SCRIPT_DIR}/../../crawl4ai/__init__.py" ]]; then
        INIT_PYTHONPATH="${SCRIPT_DIR}/../..:${INIT_PYTHONPATH}"
    fi
    PYTHONPATH="${INIT_PYTHONPATH}" python3 -c '
import asyncio
from crawl4ai.async_database import async_db_manager
from crawl4ai.utils import RobotsParser

RobotsParser()
asyncio.run(async_db_manager.initialize())
'
fi

supervisord -c supervisord.conf --pidfile /tmp/supervisord.pid &
SUPERVISORD_PID=$!

begin_drain() {
    trap '' TERM INT
    # Swarm withdraws the task before SIGTERM. Keep established VIP connections
    # ready through the gossip delay instead of poisoning them with a 503.
    sleep "${CRAWL4AI_DRAIN_DELAY_SECONDS:-2}"
    kill -TERM "${SUPERVISORD_PID}" 2>/dev/null || true
    wait "${SUPERVISORD_PID}" || exit $?
    exit 0
}

trap begin_drain TERM INT
wait "${SUPERVISORD_PID}"
