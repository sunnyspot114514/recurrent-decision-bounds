#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
cd "${1:?provide MarsMV4 root}"
sha256sum -c "$here/inputs.sha256"
sed '/^    struct DumpTap {/a\        void (*probe)(int,float*,int) = nullptr;
 /if (tap && tap->S0) dump_soa/a\        if (tap && tap->probe) tap->probe(0,Scur,D);
 /if (tap && k == sp.K1 - 1 && tap->S1)/i\            if (tap && tap->probe) tap->probe(k+1,Scur,D);
' src/marsv4_cpu_ref.h > "$tmp/probe.h"
g++ -O3 -march=native -std=c++20 -fopenmp -I"$tmp" -Isrc "$here/internal.cpp" -o "$tmp/run"
OUT="$here/../results/internal"
mkdir -p "$OUT"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
"$tmp/run" fit < "$here/policy.csv" > "$tmp/gram"
python3 "$here/../scripts/selective.py" "$tmp/gram" "$tmp/vectors" "$tmp/spectrum.csv"
"$tmp/run" validate "$tmp/vectors" < "$here/policy.csv" > "$tmp/modes.csv"
"$tmp/run" < "$here/policy.csv" > "$tmp/probes.csv"
mv "$tmp/"*.csv "$OUT/"
