#!/usr/bin/env bash
# Nightly SECOM SPC run for cron. Verifies raw data, runs the fast pipeline, appends a timestamped log.
# Never downloads data: missing or changed raw files stop the run with FAIL in the log.
# Usage: scripts/run_nightly.sh [LOGFILE]   (venv path via VENV, default REPO/.venv)
REPO="$(cd "$(dirname "$0")/.." && pwd)"
LOG="${1:-$REPO/logs/nightly.log}"
VENV="${VENV:-$REPO/.venv}"
mkdir -p "$(dirname "$LOG")"
ts() { date '+%F %T'; }
cd "$REPO" || { echo "$(ts) FAIL cannot cd $REPO" >> "$LOG"; exit 1; }
# shellcheck disable=SC1091
source "$VENV/bin/activate" || { echo "$(ts) FAIL no venv at $VENV" >> "$LOG"; exit 1; }
start=$(date +%s)
echo "$(ts) START" >> "$LOG"
if make nightly PY=python >> "$LOG" 2>&1; then status=OK; else status=FAIL; fi
echo "$(ts) END $status $(( $(date +%s) - start ))s" >> "$LOG"
[ "$status" = OK ]
