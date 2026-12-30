#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
OMP_NUM_THREADS=1 python3 moving/model.py lock mars "$2" "$3" "$4" "$5"
sha256sum "$5/mars_locked.npz"
bash direction/suffix.sh "$1" "$3"
OMP_NUM_THREADS=1 python3 moving/evaluate.py evaluate mars "$2" "$3" "$4" "$5" "$6"
