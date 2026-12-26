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
OUT="$here/../results/operator"
mkdir -p "$OUT"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export OPENBLAS_NUM_THREADS=1
scripts="$here/../scripts"
g++ -O3 -march=native -std=c++20 -Isrc "$here/fresh.cpp" -o "$tmp/fresh"
"$tmp/fresh" operator < "$here/../results/snapshot/prefixes.csv" > "$tmp/prefixes.csv"
"$tmp/run" fit < "$tmp/prefixes.csv" > "$tmp/gram"
python3 "$scripts/operator_axes.py" "$tmp"
"$tmp/run" early "$tmp/vectors" < "$tmp/prefixes.csv" > "$tmp/early.csv"
cat "$here/../results/timing/train.csv" "$here/../results/timing/test.csv" "$here/../results/snapshot/test.csv" > "$tmp/train.csv"
python3 "$scripts/operator_fit.py" "$tmp"
sha256sum "$tmp/predictions.csv"
"$tmp/run" test "$tmp/vectors" < "$tmp/prefixes.csv" > "$tmp/test.csv"
python3 "$scripts/operator_score.py" "$tmp"
mv "$tmp/"{prefixes,predictions,test,scores,eligibility,diagnostics}.csv "$OUT/"
