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

mkdir -p "$WORK/cifar" "$WORK/model"
[ -f "$WORK/cifar/test_batch.bin" ] || step "$WORK/cifar/get_cifar10.log" "$SCRIPTS/get_cifar10.py" "$WORK/cifar"
[ -f "$WORK/model/model.bin" ] ||
	step "$WORK/model/prepare_model.log" "${PYTHON:-python3}" "$SCRIPTS/prepare_model.py" "$WORK/cifar" "$WORK/model"
step "$WORK/prepare.log" "$BUILD/client" prepare "$WORK" "${configs[@]}"
