#!/usr/bin/env bash
# Start Hy4.1-flash and wait until it answers. The first load takes a few minutes.
set -euo pipefail
cd "$(dirname "$0")"
source scripts/config.sh

running && die "already running (pid $pid): ./stop.sh first"
[[ -x "$SERVER" ]] || die "no server at $SERVER: run scripts/prepare.sh"
[[ -f "$MODEL_DIR/config.json" ]] || die "no $WEIGHTS weights in $MODEL_DIR: run WEIGHTS=$WEIGHTS scripts/fetch_pack.sh"
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then die "port $PORT is taken"; fi
[[ "$HOST" == 127.0.0.1 || -n "$API_KEY" ]] || die "HOST=$HOST opens the server to the network: set API_KEY"

# free, inactive, speculative and purgeable pages: what macOS can hand over without swapping
page=$(sysctl -n hw.pagesize)
spare() { vm_stat | awk -v p="$page" '/Pages (free|inactive|speculative|purgeable)/ {gsub(/\./, "", $NF); n += $NF} END {printf "%d", n * p / 2^30}'; }
for _ in $(seq 30); do   # a server stopped a moment ago gives its memory back slowly
  free=$(spare)
  [[ "$free" -lt "$MIN_FREE_GIB" ]] || break
  sleep 2
done
[[ "$free" -ge "$MIN_FREE_GIB" ]] || die "only $free GiB of memory to spare, $MIN_FREE_GIB needed: close other models and apps, or lower CONTEXT and MIN_FREE_GIB"

args=(serve "$MODEL_DIR" --host "$HOST" --port "$PORT" --context "$CONTEXT" --name "$SERVED_NAME")
[[ "$DRAFTER" == 1 ]] || args+=(--no-drafts)
[[ "$VISION" == 1 ]] && args+=(--vision)
[[ -z "$API_KEY" ]] || export TENSORFOLD_API_KEY="$API_KEY"

export TF_HY4_DRAFT_BITS="$DRAFT_BITS"
[[ ! -f "$JPEG_LIB" ]] || export TENSORFOLD_LIBTURBOJPEG="$JPEG_LIB"

mkdir -p "$RUN_DIR"
nohup "$SERVER" "${args[@]}" > "$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"
log "loading $SERVED_NAME, $WEIGHTS weights (log: $LOG_FILE)"
while ! curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
  running || { tail -5 "$LOG_FILE" >&2; rm -f "$PID_FILE"; die "the server stopped while loading"; }
  sleep 2
done
log "ready: http://$HOST:$PORT/v1, model $SERVED_NAME ($WEIGHTS), $CONTEXT tokens of context"
