#!/usr/bin/env bash
set -euo pipefail
[ $# -ge 3 ] || { echo "usage: benchmark.sh <build-dir> <workspace> <result-dir> [log-ring] [-- server options]" >&2; exit 2; }
BUILD=$1
WORK=$2
RESULTS=$3
shift 3
LOGN=16
if [ $# -gt 0 ] && [ "$1" != -- ]; then
	LOGN=$1
	shift
fi
[ "${1:-}" = -- ] && shift
SCRIPTS=$(dirname "$(realpath "$0")")

"$SCRIPTS/prepare.sh" "$BUILD" "$WORK" "$LOGN"
"$SCRIPTS/run.sh" "$BUILD" "$WORK" "$LOGN" "$RESULTS/n$LOGN" "$@"
"$SCRIPTS/summary.py" "$RESULTS/n$LOGN" "n$LOGN"
