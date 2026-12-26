#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "${1:?MarsMV4 checkout path}"
out="${2:?absolute output dir}"
mkdir -p "$out"
sha256sum -c "$here/inputs.sha256"
python3 "$here/inject.py" "$out"
g++ -O3 -std=c++20 -march=native -fopenmp -I"$out" -Isrc "$here/test.cpp" -o "$out/test"
OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}" "$out/test" "$out"
