# syntax=docker/dockerfile:1

###############################################################################
# Stage 1: builder вЂ” install dependencies into an isolated prefix
###############################################################################
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

# Build deps (kept out of the final image).
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps into /install for a clean copy into the runtime image.
COPY requirements.txt .
RUN pip install --prefix=/install -r requirements.txt

###############################################################################
# Stage 2: runtime вЂ” slim image with non-root user
###############################################################################
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SERVER_HOST=0.0.0.0 \
    SERVER_PORT=12006

# curl is required for the container healthcheck.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 appuser \
    && useradd --uid 1000 --gid 1000 --create-home --shell /usr/sbin/nologin appuser

WORKDIR /app

# Bring in installed dependencies from the builder stage.
COPY --from=builder /install /usr/local

# Copy application source. .dockerignore excludes secrets/state/dev cruft,
# but re-includes scripts/entrypoint.sh (see .dockerignore).
COPY --chown=appuser:appuser . /app

# Make the entrypoint executable and ensure a writable state directory exists
# even if no volume is mounted. The runtime user is non-root, so /app/state
# must be writable by appuser for atomic state persistence (tmp + rename).
RUN chmod +x /app/scripts/entrypoint.sh \
    && mkdir -p /app/state \
    && touch /app/accounts_state.json \
    && chown -R appuser:appuser /app

USER appuser:appuser

# Honored by scripts/entrypoint.sh; overridable at runtime via env/compose.
ENV SERVER_HOST=0.0.0.0 \
    SERVER_PORT=12006

EXPOSE 12006

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f "http://localhost:${SERVER_PORT}/health" || exit 1

ENTRYPOINT ["/app/scripts/entrypoint.sh"]
