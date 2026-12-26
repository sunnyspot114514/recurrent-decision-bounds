#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
cd "${1:?provide MarsMV4 root}"
sha256sum -c "$here/inputs.sha256"
sed '/^    struct DumpTap {/a\        void (*probe)(int,float*,int) = nullptr; int stop = 9;
 /if (tap && tap->S0) dump_soa/a\        if (tap && tap->probe) tap->probe(0,Scur,D);
 /if (tap && k == sp.K1 - 1 && tap->S1)/i\            if (tap && tap->probe) tap->probe(k+1,Scur,D); if(tap && k+1==tap->stop) break;
' src/marsv4_cpu_ref.h > "$tmp/probe.h"
g++ -O3 -march=native -std=c++20 -fopenmp -I"$tmp" -Isrc "$here/timing.cpp" -o "$tmp/run"
OUT="$here/../results/timing"
mkdir -p "$OUT"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export OPENBLAS_NUM_THREADS=1
scripts="$here/../scripts"
"$tmp/run" fit < "$here/policy.csv" > "$tmp/gram"
python3 "$scripts/timing_axes.py" "$tmp/gram" "$tmp/vectors"
for mode in early train; do
  "$tmp/run" "$mode" "$tmp/vectors" < "$here/policy.csv" > "$tmp/$mode.csv"
done
python3 "$scripts/timing_fit.py" "$tmp"
sha256sum "$tmp/predictions.csv"
"$tmp/run" test "$tmp/vectors" < "$here/policy.csv" > "$tmp/test.csv"
python3 "$scripts/timing_score.py" "$tmp"
mv "$tmp/"*.csv "$OUT/"
