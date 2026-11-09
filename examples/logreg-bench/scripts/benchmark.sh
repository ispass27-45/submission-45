#!/usr/bin/env bash
set -euo pipefail
[ $# -ge 3 ] || { echo "usage: benchmark.sh <build-dir> <workspace> <result-dir> [config...] [-- server options]" >&2; exit 2; }
BUILD=$1
WORK=$2
RESULTS=$3
shift 3
SCRIPTS=$(dirname "$(realpath "$0")")
. "$SCRIPTS/step.sh"
configs=()
while [ $# -gt 0 ] && [ "$1" != -- ]; do
	configs+=("$1")
	shift
done
[ "${1:-}" = -- ] && shift
[ ${#configs[@]} -gt 0 ] || mapfile -t configs < <(all_configs "$BUILD")

"$SCRIPTS/prepare.sh" "$BUILD" "$WORK" "${configs[@]}"
failed=0
for config in "${configs[@]}"; do
	if "$SCRIPTS/run.sh" "$BUILD" "$WORK" "$config" "$RESULTS/$config" "$@"; then
		"$SCRIPTS/summary.py" "$RESULTS/$config" "$config"
	else
		failed=1
	fi
done
exit $failed
