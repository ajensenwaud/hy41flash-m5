#!/usr/bin/env bash
# One-time: fetch TensorFold and compile its server. Needs Zig 0.17.0 and Xcode's Metal toolchain; installs nothing.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh

[[ "$(uname -sm)" == "Darwin arm64" ]] || die "this recipe is for Apple Silicon"
command -v zig >/dev/null || die "zig 0.17.0 is not installed (https://ziglang.org/download/)"
[[ "$(zig version)" == 0.17.0* ]] || die "zig $(zig version) found, 0.17.0 needed"
xcrun -f metal >/dev/null 2>&1 || die "Xcode's Metal compiler is missing"

if [[ ! -e "$TF_DIR/.git" ]]; then
  log "fetching TensorFold"
  mkdir -p "$(dirname "$TF_DIR")"
  git clone -q --single-branch --branch "$TF_REF" "$TF_REPO" "$TF_DIR"
fi
cd "$TF_DIR"
if [[ "$(git rev-parse HEAD)" != "$TF_REV" ]]; then
  [[ -z "$(git status --porcelain)" ]] || die "$TF_DIR has changes of its own: commit them, or set TF_DIR to another folder"
  git cat-file -e "$TF_REV^{commit}" 2>/dev/null || git fetch -q "$TF_REPO" "$TF_REF"
  git checkout -q --detach "$TF_REV"
fi
if [[ ! -e "$XGRAMMAR_DIR/.git" ]]; then
  log "fetching xgrammar $XGRAMMAR_TAG"
  rm -rf "$XGRAMMAR_DIR.part"
  git -c advice.detachedHead=false clone -q --depth 1 --branch "$XGRAMMAR_TAG" --recurse-submodules --shallow-submodules \
    https://github.com/mlc-ai/xgrammar "$XGRAMMAR_DIR.part"
  mv "$XGRAMMAR_DIR.part" "$XGRAMMAR_DIR"
fi
log "compiling $(git rev-parse --short HEAD) (a first build takes a while)"
zig build native grammar -Dversion=1.0.0 -Dxgrammar="$XGRAMMAR_DIR"
log "built $SERVER"

# the JPEG library, taken out of its official package without installing it
if [[ ! -f "$JPEG_LIB" ]]; then
  log "fetching libjpeg-turbo 3.1.4.1"
  tmp=$(mktemp -d)
  trap 'hdiutil detach -quiet "$tmp/disk" 2>/dev/null || true; rm -rf "$tmp"' EXIT
  curl -fsSL -o "$tmp/jpeg.dmg" https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.1.4.1/libjpeg-turbo-3.1.4.1.dmg
  echo "2aac4c51ce70aed6826f837f9a24d4a7855e9ef03ca125b9beaee1ac858f409c  $tmp/jpeg.dmg" | shasum -a 256 -c - >/dev/null || die "the libjpeg-turbo download is not the published file"
  hdiutil attach -quiet -nobrowse -readonly -mountpoint "$tmp/disk" "$tmp/jpeg.dmg"
  pkgutil --expand-full "$tmp/disk/"*.pkg "$tmp/pkg"
  lib=$(find "$tmp/pkg" -name 'libturbojpeg.0*.dylib' -type f | head -1)
  [[ -n "$lib" ]] || die "no libturbojpeg in the libjpeg-turbo package"
  mkdir -p "$(dirname "$JPEG_LIB")"
  cp "$lib" "$JPEG_LIB"
  log "JPEG library ready: $JPEG_LIB"
fi
