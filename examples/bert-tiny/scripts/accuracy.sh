#!/usr/bin/env bash
set -euo pipefail
[ $# -ge 3 ] || { echo "usage: accuracy.sh <build-dir> <workspace> <result-dir> [log-ring]" >&2; exit 2; }
BUILD=$(realpath "$1")
DATA=$(realpath "$2")
RESULTS=$(realpath -m "$3")
LOGN=${4:-16}
SCRIPTS=$(dirname "$(realpath "$0")")
[ -f "$DATA/reference.tsv" ] || { echo "no reference in $DATA: run prepare.sh first" >&2; exit 1; }

WORK=$RESULTS/workspace
mkdir -p "$WORK"
ln -sfn "$DATA/weights" "$WORK/weights"
ln -sfn "$DATA/reference.tsv" "$WORK/reference.tsv"
"$SCRIPTS/prepare.sh" "$BUILD" "$WORK" "$LOGN" --samples all
"$SCRIPTS/run.sh" "$BUILD" "$WORK" "$LOGN" "$RESULTS/n$LOGN" --warmup 0 --rounds 1
awk -v c="n$LOGN" 'NR == 2 { printf "%-4s %4d sentences  encrypted %6.2f%%  plaintext %6.2f%%  agreeing %d  undecodable %d\n", c, $1, $5, $6, $2, $3 }' \
	"$RESULTS/n$LOGN/accuracy.tsv"
