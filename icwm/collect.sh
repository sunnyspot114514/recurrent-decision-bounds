#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")/../mars" && pwd)"
tmp="$(realpath "$2")"
mkdir -p "$tmp"
cd "$1"
sha256sum -c "$here/inputs.sha256"
sed '/^    struct DumpTap {/a\        void (*probe)(int,float*,int) = nullptr; int stop = 9;
 /if (tap && tap->S0) dump_soa/a\        if (tap && tap->probe) tap->probe(0,Scur,D);
 /if (tap && k == sp.K1 - 1 && tap->S1)/i\            if (tap && tap->probe) tap->probe(k+1,Scur,D); if(tap && k+1==tap->stop) break;
' src/marsv4_cpu_ref.h > "$tmp/probe.h"
g++ -O3 -march=haswell -std=c++20 -fopenmp -I"$tmp" -Isrc "$here/timing.cpp" -o "$tmp/run"
export OMP_NUM_THREADS=7 OPENBLAS_NUM_THREADS=1
weights="$PWD/weights/marsv4_champion.mars"
cd "$tmp"
cp "${3:-$here/../results/horizon/prefixes.csv}" prefixes.csv
./run fit - "$weights" < prefixes.csv > gram
python3 "$here/../scripts/operator_axes.py" "$tmp" 3172
sed -e 's/end=mode=="train"?split:int(input.size())/end=mode=="train"?64:int(input.size())/' -e 's/early?3:9/early?3:5/' -e '/for(int i=start;i<end;i++) data/s/data\[i\]=/if(i<64||i>=2404) data[i]=/' "$here/timing.cpp" > short.cpp
g++ -O3 -march=haswell -std=c++20 -fopenmp -I. -I"$(dirname "$weights")/../src" short.cpp -o short
./short early vectors "$weights" < prefixes.csv > early.csv
./short train vectors "$weights" < prefixes.csv > train.csv
