#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
test "$(stat -c%s "$3/$1.bin")" = 303744020
python3 moving/model.py lock "$1" "$2" "$3" "$4" "$5"
sha256sum "$5/$1_locked.npz"
python3 moving/evaluate.py evaluate "$1" "$2" "$3" "$4" "$5" "$6"
