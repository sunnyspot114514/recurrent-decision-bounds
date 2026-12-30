#!/usr/bin/env bash
set -euo pipefail
eng=$(realpath "$1")
cd "$2"
OMP_NUM_THREADS=${OMP_NUM_THREADS:-6} ./run test vectors "$eng/weights/marsv4_champion.mars" < prefixes.csv >test.csv
