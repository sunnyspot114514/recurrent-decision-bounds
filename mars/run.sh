#!/usr/bin/env bash
set -euo pipefail
out="$(mktemp -d)"
here="$(cd "$(dirname "$0")" && pwd)"
cd "${1:?MarsMV4 checkout}"
sha256sum -c "$here/inputs.sha256"
g++ -O3 -march=native -std=c++20 -fopenmp -Isrc "$here/stream.cpp" -o "$out/stream"
OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}" "$out/stream" > "$out/policy.csv"
python3 "$here/../scripts/check.py" "$out/policy.csv"
echo "Output: $out/policy.csv"
