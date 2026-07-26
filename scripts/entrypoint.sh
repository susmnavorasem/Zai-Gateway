#!/usr/bin/env sh
# ZAI Gateway container entrypoint.
#
# Honors SERVER_HOST / SERVER_PORT (falling back to sane defaults) and uses
# `exec` so uvicorn becomes PID 1 and receives SIGTERM/SIGINT directly for
# graceful shutdown.
set -eu

HOST="${SERVER_HOST:-0.0.0.0}"
PORT="${SERVER_PORT:-12006}"

echo ">> Starting ZAI Gateway on ${HOST}:${PORT}"
exec uvicorn main:app --host "${HOST}" --port "${PORT}"