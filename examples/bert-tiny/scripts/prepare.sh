#!/usr/bin/env bash
set -euo pipefail
[ $# -eq 3 ] || [ $# -eq 5 ] || { echo "usage: prepare.sh <build-dir> <workspace> <log-ring> [--samples N|all]" >&2; exit 2; }
BUILD=$(realpath "$1")
WORK=$(realpath -m "$2")
LOGN=$3
SAMPLES=${5:-2}
SCRIPTS=$(dirname "$(realpath "$0")")
PY=$SCRIPTS/../src/python
. "$SCRIPTS/step.sh"

mkdir -p "$WORK/weights"
[ -f "$WORK/weights/layer1_Wq.txt" ] || step "$WORK/save_weights.log" "${PYTHON:-python3}" "$PY/save_weights.py" "$WORK/weights"
[ -f "$WORK/weights/pretokenized/manifest.txt" ] ||
	step "$WORK/pretokenize.log" "${PYTHON:-python3}" "$PY/PreTokenize.py" --num_samples 872 --max_length 63 --out "$WORK/weights/pretokenized"
[ -f "$WORK/reference.tsv" ] ||
	step "$WORK/reference.log" "${PYTHON:-python3}" "$PY/reference.py" "$WORK/weights/pretokenized/manifest.txt" "$WORK/reference.tsv"

want=$SAMPLES
[ "$want" = all ] && want=$(grep -vc '^#' "$WORK/weights/pretokenized/manifest.txt")
have=0
[ -f "$WORK/encrypted/n$LOGN/samples.tsv" ] && have=$(($(wc -l <"$WORK/encrypted/n$LOGN/samples.tsv") - 1))
[ "$have" -eq "$want" ] || step "$WORK/prepare.log" "$BUILD/client" prepare "$WORK" "$LOGN" --samples "$SAMPLES"
