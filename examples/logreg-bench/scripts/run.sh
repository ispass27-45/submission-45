#!/usr/bin/env bash
set -euo pipefail
[ $# -ge 4 ] || { echo "usage: run.sh <build-dir> <workspace> <config> <result-dir> [server options]" >&2; exit 2; }
BUILD=$(realpath "$1")
WORK=$(realpath "$2")
CONFIG=$3
OUT=$(realpath -m "$4")
shift 4
. "$(dirname "$(realpath "$0")")/step.sh"

rm -rf "$OUT"
mkdir -p "$OUT"
step "$OUT/server.log" "$BUILD/server" "$WORK/encrypted" "$CONFIG" "$OUT" "$@"
step "$OUT/verify.log" "$BUILD/client" verify "$WORK" "$WORK/encrypted" "$CONFIG" "$OUT"
