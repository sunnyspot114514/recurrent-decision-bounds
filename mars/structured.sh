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
OUT="$here/../results/structured"
mkdir -p "$OUT"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export OPENBLAS_NUM_THREADS=1
scripts="$here/../scripts"
g++ -O3 -march=native -std=c++20 -Isrc "$here/fresh.cpp" -o "$tmp/fresh"
weights="$PWD/weights/marsv4_champion.mars"
cd "$tmp"
cp "$here/../results/quadratic/prefixes.csv" exclude.csv
tail -n +2406 "$here/../results/horizon/prefixes.csv" >> exclude.csv
./fresh structured < "$here/../results/joint/prefixes.csv" > prefixes.csv
./run fit - "$weights" < prefixes.csv > gram
python3 "$scripts/operator_axes.py" "$tmp" 3172 curve
./run early vectors "$weights" < prefixes.csv > early.csv
./run train vectors "$weights" < prefixes.csv > train.csv
./run curve projected "$weights" < prefixes.csv > curve
python3 "$scripts/quad_fit.py" "$tmp"
mv predictions.csv previous.csv
python3 "$scripts/horizon_fit.py" "$tmp"
python3 "$scripts/structured.py" "$tmp"
sha256sum forecasts.csv previous.csv locked.csv envelopes.csv | tee locks.sha256
./run test vectors "$weights" < prefixes.csv >test.csv
python3 "$scripts/horizon_score.py" "$tmp"
python3 "$scripts/structured_score.py" "$tmp"
python3 "$scripts/structured_prefix.py" "$tmp"
mv prefixes.csv previous.csv forecasts.csv test.csv eligibility.csv scores.csv limits.csv errors.csv contrasts.csv model_summary.csv ranking.csv "$OUT/"
mv locked.csv calibration.csv envelopes.csv locks.sha256 summary.csv audit.csv paired.csv first_cal.csv first.csv sensitivity.csv cancellation.csv selection.csv budget.csv "$OUT/"
