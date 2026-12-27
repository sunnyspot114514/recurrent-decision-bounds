#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
tmp="$(realpath -m "${2:?new working directory}")"
mkdir -p "$tmp"
cd "${1:?MarsMV4 root}"
sha256sum -c "$here/inputs.sha256"
sed '/^    struct DumpTap {/a\        void (*probe)(int,float*,int) = nullptr; int stop = 9;
 /if (tap && tap->S0) dump_soa/a\        if (tap && tap->probe) tap->probe(0,Scur,D);
 /if (tap && k == sp.K1 - 1 && tap->S1)/i\            if (tap && tap->probe) tap->probe(k+1,Scur,D); if(tap && k+1==tap->stop) break;
' src/marsv4_cpu_ref.h > "$tmp/probe.h"
g++ -O3 -march=native -std=c++20 -fopenmp -I"$tmp" -Isrc "$here/timing.cpp" -o "$tmp/run"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export OPENBLAS_NUM_THREADS=1
scripts="$here/../scripts"
sed 's/380125/8261049/' "$here/fresh.cpp" > "$tmp/new.cpp"
g++ -O3 -march=native -std=c++20 -Isrc "$tmp/new.cpp" -o "$tmp/fresh"
weights="$PWD/weights/marsv4_champion.mars"
cd "$tmp"
cat "$here"/../results/{quadratic,horizon,structured,crossing}/prefixes.csv | awk 'NR==1 || $1!="prefix"' > exclude.csv
./fresh horizon < "$here/../results/joint/prefixes.csv" > prefixes.csv
./run fit - "$weights" < prefixes.csv > gram
python3 "$scripts/operator_axes.py" "$tmp" 3172 curve
./run early vectors "$weights" < prefixes.csv > early.csv
./run train vectors "$weights" < prefixes.csv > train.csv
./run curve projected "$weights" < prefixes.csv > curve
python3 "$scripts/quad_fit.py" "$tmp"
python3 "$scripts/coupled.py" "$tmp" fit
./run test vectors "$weights" < prefixes.csv > test.csv
python3 "$scripts/coupled.py" "$tmp" score
