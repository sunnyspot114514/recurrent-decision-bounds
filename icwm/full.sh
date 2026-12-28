#!/usr/bin/env bash
set -euo pipefail
src=$(realpath ../scripts)
weights=$(realpath "$1/weights/marsv4_champion.mars")
cd "$2"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=7
./run early vectors "$weights" < prefixes.csv >full.csv
./run train vectors "$weights" < prefixes.csv >fulltrain.csv
mv full.csv early.csv
mv fulltrain.csv train.csv
python3 "$src/operator_axes.py" "$PWD" 3172 curve
./run curve projected "$weights" < prefixes.csv >curve
python3 "$src/quad_fit.py" "$PWD"
python3 "$src/horizon_fit.py" "$PWD"
./run test vectors "$weights" < prefixes.csv >test.csv
