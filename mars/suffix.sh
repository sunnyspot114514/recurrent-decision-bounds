#!/usr/bin/env bash
set -euo pipefail
out="$(mktemp -d)"
here="$(cd "$(dirname "$0")" && pwd)"
cd "${1:?MarsMV4 checkout}"
sha256sum -c "$here/inputs.sha256"
g++ -O3 -march=native -std=c++20 -fopenmp -Isrc "$here/suffix.cpp" -o "$out/suffix"
echo "$out"
"$out/suffix" > "$out/suffix.csv"
python3 "$here/../scripts/suffix.py" "$out/suffix.csv"
g++ -O3 -march=native -std=c++20 -fopenmp -Isrc "$here/recheck.cpp" -o "$out/recheck"
"$out/recheck" "$out/suffix.csv" | tee "$out/recheck.csv"
