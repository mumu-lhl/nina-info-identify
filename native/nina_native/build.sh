#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="$ROOT/native/nina_native/src/main.zig"
OUT="$ROOT/src/nina/models/libnina_native.so"
TMP="$OUT.tmp.$$"

echo "[zig] building $OUT (ReleaseFast, -lc) ..."
zig build-lib -dynamic -OReleaseFast -fstrip -fPIC -lc "$SRC" -femit-bin="$TMP"
mv -f "$TMP" "$OUT"
ls -lh "$OUT"
