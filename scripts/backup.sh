#!/usr/bin/env bash
# Back up accounts_state.json with a UTC timestamp.
#
# Usage:
#   ./scripts/backup.sh
#
# Keeps the latest BACKUP_RETENTION (default 14) copies under ./backups/.
set -euo pipefail

cd "$(dirname "$0")/.."

STATE_FILE="${ACCOUNTS_STATE_FILE:-accounts_state.json}"
BACKUP_DIR="${BACKUP_DIR:-backups}"
RETENTION="${BACKUP_RETENTION:-14}"

[[ -f "$STATE_FILE" ]] || { echo "ERROR: $STATE_FILE not found." >&2; exit 1; }

mkdir -p "$BACKUP_DIR"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
DEST="${BACKUP_DIR}/accounts_state.${TS}.json"

cp -p "$STATE_FILE" "$DEST"
echo ">> Backed up $STATE_FILE -> $DEST"

# Prune old backups, keeping the newest $RETENTION.
mapfile -t OLD < <(ls -1t "${BACKUP_DIR}"/accounts_state.*.json 2>/dev/null | tail -n +"$((RETENTION + 1))")
if [[ ${#OLD[@]} -gt 0 ]]; then
  printf '%s\n' "${OLD[@]}" | xargs -r rm -f
  echo ">> Pruned ${#OLD[@]} old backup(s), retention=${RETENTION}"
fi