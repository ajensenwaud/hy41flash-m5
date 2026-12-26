#!/usr/bin/env bash
# Hy4.1-flash on one M5 Max via TensorFold. Shared settings; override any in scripts/local.sh (gitignored).
# shellcheck disable=SC2034

# --- model ---------------------------------------------------------------------------------------------------------
MODEL_DIR="${MODEL_DIR:-$HOME/Models/Hy4.1-flash-EXL3-3.5-MLX4}"
SERVED_NAME="${SERVED_NAME:-Hy4.1-flash}"
PACK_REPO="${PACK_REPO:-ajensenwaud/Hy4.1-flash-EXL3-3.5-MLX4}"
PACK_REV="${PACK_REV:-3a951c36e3f437bce8065be89d80ae9c3d659770}"

# --- engine --------------------------------------------------------------------------------------------------------
TF_REPO="${TF_REPO:-https://github.com/ajensenwaud/TensorFold}"
TF_REF="${TF_REF:-hy41-flash-exl3}"             # the branch that holds TF_REV
TF_REV="${TF_REV:-156c08b11b0cdb4ee374daff3feefcc4dbbc321e}"
TF_DIR="${TF_DIR:-$HOME/.hy41flash/tensorfold}" # the source tree and its build (zig-out/)
SERVER="$TF_DIR/zig-out/native/bin/tensorfold-native"
XGRAMMAR_TAG="v0.2.8"                          # forced tool calls and JSON schemas; TensorFold takes this release only

# --- serving -------------------------------------------------------------------------------------------------------
HOST="${HOST:-127.0.0.1}"                      # this Mac only; any other address needs API_KEY
PORT="${PORT:-8888}"
API_KEY="${API_KEY:-}"
CONTEXT="${CONTEXT:-1048576}"
DRAFTER="${DRAFTER:-1}"                        # 1: the model's own DFly drafter
DRAFT_BITS="${DRAFT_BITS:-8}"                  # the drafter's weights: 8 (fastest), 4 or 16
VISION="${VISION:-1}"                          # 1: read pictures; WebP also needs `brew install webp`
MIN_FREE_GIB="${MIN_FREE_GIB:-95}"             # start.sh refuses a Mac with less memory to spare than this

# --- state ---------------------------------------------------------------------------------------------------------
RUN_DIR="${RUN_DIR:-$HOME/.hy41flash}"
PID_FILE="$RUN_DIR/server.pid"
LOG_FILE="$RUN_DIR/server.log"
XGRAMMAR_DIR="$RUN_DIR/xgrammar"
JPEG_LIB="$RUN_DIR/lib/libturbojpeg.0.dylib"   # TensorFold reads JPEGs with libjpeg-turbo 3.1.4.1 and no other release

[[ -f "$(dirname "${BASH_SOURCE[0]}")/local.sh" ]] && source "$(dirname "${BASH_SOURCE[0]}")/local.sh"

log() { printf '[%s] %s\n' "$(basename "$0")" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }
# the server this recipe started, if it still runs (a reused pid is not ours)
running() {
  [[ -f "$PID_FILE" ]] && pid=$(<"$PID_FILE") && [[ "$(ps -o comm= -p "$pid" 2>/dev/null)" == *tensorfold-native ]]
}
