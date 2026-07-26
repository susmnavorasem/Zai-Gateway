#!/usr/bin/env bash
# Follow logs for the ZAI Gateway stack.
#
# Usage:
#   ./scripts/logs.sh             # all services
#   ./scripts/logs.sh zai-gateway # a single service
set -euo pipefail

cd "$(dirname "$0")/.."

if docker compose version >/dev/null 2>&1; then
  COMPOSE="docker compose"
elif command -v docker-compose >/dev/null 2>&1; then
  COMPOSE="docker-compose"
else
  echo "ERROR: neither 'docker compose' nor 'docker-compose' found." >&2
  exit 1
fi

exec $COMPOSE logs -f --tail=100 "$@"