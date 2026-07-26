#!/usr/bin/env bash
# Deploy ZAI Gateway via docker compose.
#
# Usage:
#   ./scripts/deploy.sh            # gateway only
#   ./scripts/deploy.sh --proxy    # gateway + nginx reverse proxy
#
# Pre-flight: refuses to start if required files are missing.
set -euo pipefail

cd "$(dirname "$0")/.."

# Pick the available compose command (v2 plugin preferred).
if docker compose version >/dev/null 2>&1; then
  COMPOSE="docker compose"
elif command -v docker-compose >/dev/null 2>&1; then
  COMPOSE="docker-compose"
else
  echo "ERROR: neither 'docker compose' nor 'docker-compose' found." >&2
  exit 1
fi

# --- Pre-flight checks ---
[[ -f .env ]] || { echo "ERROR: .env not found (copy from .env.example)." >&2; exit 1; }

# accounts.json must be a real file before compose up (the read-only bind mount
# would otherwise be created as an empty directory by Docker). Seed it from the
# example so the stack can start, but make the operator action explicit.
if [[ ! -f accounts.json ]]; then
  if [[ -f accounts.example.json ]]; then
    cp accounts.example.json accounts.json
    echo "WARNING: accounts.json was missing; seeded it from accounts.example.json." >&2
    echo "         Edit accounts.json and replace the placeholder API keys before" >&2
    echo "         sending real traffic, then re-run this script." >&2
  else
    echo "ERROR: accounts.json not found and accounts.example.json is missing." >&2
    exit 1
  fi
fi

# Runtime state now lives in the named volume zai_state (see docker-compose.yml).
# Seed a host-side accounts_state.json as a valid EMPTY OBJECT {} for tooling /
# local (non-Docker) runs. AccountManager.load_state() parses it with dict.get(),
# so the seed must be {} -- an array [] would raise AttributeError on load.
[[ -e accounts_state.json ]] || echo "{}" > accounts_state.json

PROFILE_ARGS=()
if [[ "${1:-}" == "--proxy" ]]; then
  PROFILE_ARGS=(--profile proxy)
  [[ -f certs/server.crt && -f certs/server.key ]] || {
    echo "ERROR: --proxy requires certs/server.crt and certs/server.key." >&2
    echo "       Generate dev certs:" >&2
    echo "       mkdir -p certs && openssl req -x509 -newkey rsa:2048 -nodes \\" >&2
    echo "         -keyout certs/server.key -out certs/server.crt -days 365 -subj '/CN=localhost'" >&2
    exit 1
  }
fi

echo ">> Building images..."
$COMPOSE "${PROFILE_ARGS[@]}" build

echo ">> Starting services..."
$COMPOSE "${PROFILE_ARGS[@]}" up -d

echo ">> Status:"
$COMPOSE "${PROFILE_ARGS[@]}" ps