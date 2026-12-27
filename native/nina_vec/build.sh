#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="$ROOT/native/nina_vec/src/main.zig"
OUT="$ROOT/src/nina/models/libnina_vec.so"

echo "[zig] building $OUT (ReleaseFast, -lc) ..."
zig build-lib -dynamic -OReleaseFast -fstrip -fPIC -lc "$SRC" -femit-bin="$OUT"
ls -lh "$OUT"
