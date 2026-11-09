#!/usr/bin/env bash
set -euo pipefail

usage="usage: accuracy.sh <build-dir> <workspace> <result-dir> [--images N] [config...]"
[ $# -ge 3 ] || { echo "$usage" >&2; exit 2; }
BUILD=$(realpath "$1")
DATA=$(realpath "$2")
RESULTS=$(realpath -m "$3")
shift 3
images=1000
if [ "${1:-}" = --images ]; then
	images=$2
	shift 2
fi
SCRIPTS=$(dirname "$(realpath "$0")")
. "$SCRIPTS/step.sh"
configs=("$@")
[ ${#configs[@]} -gt 0 ] || mapfile -t configs < <(all_configs "$BUILD")
[ -f "$DATA/model/model.bin" ] || { echo "no model in $DATA: run prepare.sh first" >&2; exit 1; }

WORK=$RESULTS/workspace
mkdir -p "$WORK"
ln -sfn "$DATA/cifar" "$WORK/cifar"
ln -sfn "$DATA/model" "$WORK/model"
step "$RESULTS/prepare.log" "$BUILD/client" prepare "$WORK" --images "$images" "${configs[@]}"

failed=0
for config in "${configs[@]}"; do
	out=$RESULTS/$config
	"$SCRIPTS/run.sh" "$BUILD" "$WORK" "$config" "$out" --warmup 0 --rounds 1 || failed=1
	[ -f "$out/accuracy.tsv" ] || continue
	awk -v c="$config" 'NR == 2 { printf "%-8s %5d images  encrypted %6.2f%%  plaintext %6.2f%%  float %6.2f%%  agreeing %d  undecodable %d\n",
		c, $1, $5, $6, $7, $2, $3 }' "$out/accuracy.tsv"
done
exit $failed
