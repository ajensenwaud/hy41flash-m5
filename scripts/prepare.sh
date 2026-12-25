#!/usr/bin/env bash
# One-time: fetch TensorFold and compile its server. Needs Zig 0.17.0 and Xcode's Metal toolchain; installs nothing.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh

[[ "$(uname -sm)" == "Darwin arm64" ]] || die "this recipe is for Apple Silicon"
command -v zig >/dev/null || die "zig 0.17.0 is not installed (https://ziglang.org/download/)"
[[ "$(zig version)" == 0.17.0* ]] || die "zig $(zig version) found, 0.17.0 needed"
xcrun -f metal >/dev/null 2>&1 || die "Xcode's Metal compiler is missing"

[[ -e "$TF_DIR/.git" ]] || git clone -q --branch "$TF_REF" "$TF_REPO" "$TF_DIR"
cd "$TF_DIR"
log "compiling $(git rev-parse --short HEAD) (a first build takes a while)"
zig build native -Dversion=1.0.0
log "built $SERVER: ./start.sh"
