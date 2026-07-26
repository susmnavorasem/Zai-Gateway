#!/usr/bin/env bash
# Build the ZAI Gateway Docker image with a version tag.
#
# Usage:
#   ./scripts/build.sh [TAG]
#
# TAG defaults to the short git SHA, or "latest" outside a git repo.
set -euo pipefail

cd "$(dirname "$0")/.."

IMAGE_NAME="${IMAGE_NAME:-zai-gateway}"

if [[ -n "${1:-}" ]]; then
  TAG="$1"
elif git rev-parse --short HEAD >/dev/null 2>&1; then
  TAG="$(git rev-parse --short HEAD)"
else
  TAG="latest"
fi

echo ">> Building ${IMAGE_NAME}:${TAG}"
docker build -t "${IMAGE_NAME}:${TAG}" -t "${IMAGE_NAME}:latest" .

echo ">> Built:"
docker images "${IMAGE_NAME}" --format 'table {{.Repository}}\t{{.Tag}}\t{{.Size}}'