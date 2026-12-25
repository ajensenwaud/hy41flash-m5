#!/usr/bin/env bash
# Stop the server start.sh started, and only that one.
set -euo pipefail
cd "$(dirname "$0")"
source scripts/config.sh

running || { rm -f "$PID_FILE"; log "not running"; exit 0; }
kill "$pid"
for _ in $(seq 60); do
  running || { rm -f "$PID_FILE"; log "stopped"; exit 0; }
  sleep 1
done
die "pid $pid is still up after 60 s: see $LOG_FILE"
