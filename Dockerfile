# syntax=docker/dockerfile:1

FROM python:3.12-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /uvx /bin/

# C4ai version
ARG C4AI_VER=0.9.3
ARG SOURCE_COMMIT
ARG C4AI_GIT_SHA=${SOURCE_COMMIT}
RUN test -n "$C4AI_GIT_SHA"
ENV C4AI_VERSION=$C4AI_VER \
    C4AI_GIT_SHA=$C4AI_GIT_SHA
LABEL c4ai.version=$C4AI_VER \
      org.opencontainers.image.version=$C4AI_VER \
      org.opencontainers.image.revision=$C4AI_GIT_SHA

# Set build arguments
ARG APP_HOME=/app
ENV PYTHONFAULTHANDLER=1 \
    PYTHONHASHSEED=random \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=100 \
    DEBIAN_FRONTEND=noninteractive \
    REDIS_HOST=localhost \
    REDIS_PORT=6379 \
    PLAYWRIGHT_BROWSERS_PATH=/home/appuser/.cache/ms-playwright \
    UV_PROJECT_ENVIRONMENT=/usr/local \
    UV_LINK_MODE=copy

ARG PYTHON_VERSION=3.12
ARG INSTALL_TYPE=default
ARG ENABLE_GPU=false
ARG TARGETARCH

# Redis version — pinned to a CVE-patched release by default.
# Override with --build-arg REDIS_VERSION="" for latest, or
# --build-arg REDIS_VERSION="6:7.2.7-1rl1~bookworm1" for a specific version.
ARG REDIS_VERSION="6:7.2.7-1rl1~bookworm1"

LABEL maintainer="unclecode"
LABEL description="🔥🕷️ Crawl4AI: Open-source LLM Friendly Web Crawler & scraper"
LABEL version="1.0"

# The base image's dpkg config drops every man page, so update-alternatives
# warns about each missing xz/lzma man link when xz-utils arrives as a
# dependency of build-essential. Keep just those pages (a few KB).
RUN printf '%s\n' 'path-include /usr/share/man/man1/*xz*.1.gz' \
    'path-include /usr/share/man/man1/*lz*.1.gz' > /etc/dpkg/dpkg.cfg.d/xz-manpages

# Install curl and gnupg first (needed to add Redis repo)
RUN apt-get update && apt-get install -y --no-install-recommends curl gnupg \
    && rm -rf /var/lib/apt/lists/*

# Upgrade the base image before installing version-pinned third-party packages below. Running a
# distribution upgrade after the Redis install silently replaces the requested version.
RUN apt-get update && apt-get dist-upgrade -y \
    && rm -rf /var/lib/apt/lists/*

# Add official Redis repository for security-patched versions
RUN curl -fsSL https://packages.redis.io/keys/deb | gpg --dearmor -o /usr/share/keyrings/redis-archive-keyring.gpg \
    && chmod 0644 /usr/share/keyrings/redis-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/redis-archive-keyring.gpg] https://packages.redis.io/deb bookworm main" \
    > /etc/apt/sources.list.d/redis.list

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    wget \
    gnupg \
    git \
    cmake \
    pkg-config \
    python3-dev \
    libjpeg-dev \
    redis-tools${REDIS_VERSION:+=$REDIS_VERSION} \
    redis-server${REDIS_VERSION:+=$REDIS_VERSION} \
    supervisor \
    && apt-get clean \ 
    && rm -rf /var/lib/apt/lists/*

RUN if [ -n "$REDIS_VERSION" ]; then \
        test "$(dpkg-query -W -f='${Version}' redis-server)" = "$REDIS_VERSION"; \
    fi

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libnss3 \
    libnspr4 \
    libatk1.0-0 \
    libatk-bridge2.0-0 \
    libcups2 \
    libdrm2 \
    libdbus-1-3 \
    libxcb1 \
    libxkbcommon0 \
    libx11-6 \
    libxcomposite1 \
    libxdamage1 \
    libxext6 \
    libxfixes3 \
    libxrandr2 \
    libgbm1 \
    libpango-1.0-0 \
    libcairo2 \
    libasound2 \
    libatspi2.0-0 \
    && apt-get clean \ 
    && rm -rf /var/lib/apt/lists/*

RUN if [ "$ENABLE_GPU" = "true" ] && [ "$TARGETARCH" = "amd64" ] ; then \
    echo "deb http://deb.debian.org/debian bookworm contrib non-free" >> /etc/apt/sources.list \
    && apt-get update && apt-get install -y --no-install-recommends \
    nvidia-cuda-toolkit \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* ; \
else \
    echo "Skipping NVIDIA CUDA Toolkit installation (unsupported platform or GPU disabled)"; \
fi

RUN if [ "$TARGETARCH" = "arm64" ]; then \
    echo "🦾 Installing ARM-specific optimizations"; \
    apt-get update && apt-get install -y --no-install-recommends \
    libopenblas-dev \
    && apt-get clean \ 
    && rm -rf /var/lib/apt/lists/*; \
elif [ "$TARGETARCH" = "amd64" ]; then \
    echo "🖥️ Installing AMD64-specific optimizations"; \
    apt-get update && apt-get install -y --no-install-recommends \
    libomp-dev \
    && apt-get clean \ 
    && rm -rf /var/lib/apt/lists/*; \
else \
    echo "Skipping platform-specific optimizations (unsupported platform)"; \
fi

# Create a non-root user and group
RUN groupadd -r appuser && useradd --no-log-init -r -g appuser appuser

# Create and set permissions for appuser home directory
RUN mkdir -p /home/appuser && chown -R appuser:appuser /home/appuser

RUN --mount=type=bind,source=.,target=/tmp/project,rw \
    --mount=type=cache,target=/root/.cache/uv \
    cd /tmp/project && \
    case "$INSTALL_TYPE" in \
      default) uv sync --locked --no-dev --no-editable --group server ;; \
      torch) uv sync --locked --no-dev --no-editable --group server --extra torch ;; \
      transformer) uv sync --locked --no-dev --no-editable --group server --extra transformer \
        && python -m crawl4ai.model_loader ;; \
      all) uv sync --locked --no-dev --no-editable --group server --extra all \
        && python -m nltk.downloader punkt stopwords \
        && python -m crawl4ai.model_loader ;; \
      *) echo "Unsupported INSTALL_TYPE: $INSTALL_TYPE"; exit 64 ;; \
    esac

RUN python -c "import crawl4ai, fastapi, gunicorn, mcp, redis, websockets"

RUN mkdir -p /home/appuser/.cache/ms-playwright \
    && crawl4ai-setup \
    && python -c "from patchright.sync_api import sync_playwright; p = sync_playwright().start(); b = p.chromium.launch(headless=True, args=['--no-sandbox']); b.close(); p.stop()" \
    && crawl4ai-doctor \
    && chown -R appuser:appuser /home/appuser/.cache

WORKDIR ${APP_HOME}

# Copy application code and static assets without shipping test suites or
# test requirements manifests in /app.
COPY deploy/docker/ ${APP_HOME}/

# /app is root-owned and read-only to the runtime user: a write bug can no
# longer plant a persistent self-RCE in the application directory.
RUN rm -rf ${APP_HOME}/tests \
    && chown -R root:root ${APP_HOME} \
    && chmod -R a-w ${APP_HOME}

# give permissions to redis persistence dirs if used
RUN mkdir -p /var/lib/redis /var/log/redis && chown -R appuser:appuser /var/lib/redis /var/log/redis

# Sandboxed artifact store (server-owned screenshot/PDF outputs), 0700.
RUN mkdir -p /var/lib/crawl4ai/outputs \
    && chown -R appuser:appuser /var/lib/crawl4ai \
    && chmod 700 /var/lib/crawl4ai/outputs

HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl --fail --silent --show-error http://127.0.0.1:11235/health/live || exit 1

# Redis is in-container only (loopback + requirepass); never expose its port.
# (was: EXPOSE 6379)
# Switch to the non-root user before starting the application
USER appuser

# Set environment variables to ptoduction
ENV PYTHON_ENV=production

# Default to the embedded Redis; deployments with a Redis sidecar override this
# and supervisord then skips the embedded redis-server entirely.
ENV REDIS_HOST=localhost

# Start via entrypoint.sh, which resolves the socket-level auth/egress posture
# (loopback unless a credential is present) and the redis password, then execs
# supervisord. supervisord.conf reads GUNICORN_BIND and REDIS_PASSWORD from it,
# so invoking supervisord directly would leave both unset.
CMD ["bash", "entrypoint.sh"]

# Exercise the runtime as appuser without exporting and unpacking a second copy
# of its browser layers on a small native CI runner.
FROM build AS browser-tests
RUN --mount=type=bind,source=.,target=/tmp/project \
    cd /tmp/project \
    && uv venv --system-site-packages /tmp/browser-test-env \
    && uv export --locked --only-group test --no-hashes > /tmp/browser-test-requirements.txt \
    && uv pip install --python /tmp/browser-test-env/bin/python -r /tmp/browser-test-requirements.txt \
    && PYTHONPATH=/app /tmp/browser-test-env/bin/python -m pytest -q -p no:cacheprovider -m "browser and not network" \
        deploy/docker/tests/test_real_browser_recycle_window.py \
        deploy/docker/tests/test_real_admin_recycle_eviction.py \
        deploy/docker/tests/test_browser_isolation_chromium.py \
        tests/regression/test_adjust_viewport_screenshot_formula.py \
        tests/regression/test_e2e_stale_extraction_fallthrough.py \
        tests/regression/test_create_session_user_agent.py \
        tests/regression/test_robots_blocked_return_type.py \
        tests/regression/test_c4a_wait_text_injection.py \
        tests/regression/test_c4a_wait_text_integration.py \
        deploy/docker/tests/test_picture_stream.py \
        tests/regression/test_picture_frame_geometry.py \
        tests/regression/test_picture_quotes.py \
        tests/regression/test_hide_ad_slots.py \
        tests/regression/test_reg_browser.py \
        tests/regression/test_reg_deep_crawl.py \
        tests/test_body_visibility_clobbered.py \
        tests/test_issue_2161_overlay_html_body.py

# Keep the default published image free of the test-only stage.
FROM build AS runtime
