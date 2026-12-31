#!/usr/bin/env bash
# Download the model from Hugging Face, pinned to one revision, and check every large file against its sha256.
# Resumable: run it again after an interruption. Files already in place are left alone.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/config.sh

[[ -n "$PACK_REV" ]] || die "$PACK_REPO is not on Hugging Face yet: make it with tools/make_pack.py"

list=$(curl -fsSL "https://huggingface.co/api/models/$PACK_REPO/revision/$PACK_REV?blobs=true" |
  jq -r '.siblings[] | [.rfilename, .size, (.lfs.sha256 // "-")] | @tsv') || die "cannot read $PACK_REPO on Hugging Face"
[[ -n "$list" ]] || die "$PACK_REPO has no files at $PACK_REV"

mkdir -p "$MODEL_DIR"
missing=0
while IFS=$'\t' read -r name size sha; do
  [[ "$(stat -f %z "$MODEL_DIR/$name" 2>/dev/null)" == "$size" ]] || missing=$((missing + size))
done <<< "$list"
free=$(df -k "$MODEL_DIR" | awk 'END {print $4 * 1024}')
(( missing < free )) || die "$((missing / 1000000000)) GB to fetch, $((free / 1000000000)) GB free in $MODEL_DIR"
log "$PACK_REPO @ ${PACK_REV:0:12} -> $MODEL_DIR ($((missing / 1000000000)) GB to fetch)"

while IFS=$'\t' read -r name size sha; do
  file="$MODEL_DIR/$name"
  [[ "$(stat -f %z "$file" 2>/dev/null)" == "$size" ]] && continue
  log "$name"
  mkdir -p "$(dirname "$file")"
  if [[ "$(stat -f %z "$file.part" 2>/dev/null)" != "$size" ]]; then
    curl -fL --retry 5 --progress-bar -C - -o "$file.part" "https://huggingface.co/$PACK_REPO/resolve/$PACK_REV/$name" ||
      die "$name stopped: run scripts/fetch_pack.sh again"
  fi
  if [[ "$(stat -f %z "$file.part")" != "$size" ]] ||
     { [[ "$sha" != - ]] && ! echo "$sha  $file.part" | shasum -a 256 -c - >/dev/null; }; then
    rm -f "$file.part"
    die "$name does not match the published file: run scripts/fetch_pack.sh again"
  fi
  mv "$file.part" "$file"
done <<< "$list"
log "model ready in $MODEL_DIR"
