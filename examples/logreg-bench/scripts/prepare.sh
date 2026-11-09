#!/usr/bin/env bash
set -euo pipefail
[ $# -ge 2 ] || { echo "usage: prepare.sh <build-dir> <workspace> [config...]" >&2; exit 2; }
BUILD=$(realpath "$1")
WORK=$(realpath -m "$2")
shift 2
SCRIPTS=$(dirname "$(realpath "$0")")
. "$SCRIPTS/step.sh"
configs=("$@")
[ ${#configs[@]} -gt 0 ] || mapfile -t configs < <(all_configs "$BUILD")

mkdir -p "$WORK"
[ -f "$WORK/mnist_test.csv" ] || step "$WORK/get_mnist.log" "$SCRIPTS/get_mnist.py" "$WORK"
step "$WORK/prepare.log" "$BUILD/client" prepare "$WORK" "$WORK/encrypted" "${configs[@]}"
