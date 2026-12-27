#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "${1:?MarsMV4 root}"
sha256sum -c "$root/mars/inputs.sha256"
sed '/^    struct DumpTap {/a\        void (*probe)(int,float*,int) = nullptr; int stop = 9;
 /if (tap && tap->S0) dump_soa/a\        if (tap && tap->probe) tap->probe(0,Scur,D);
 /if (tap && k == sp.K1 - 1 && tap->S1)/i\            if (tap && tap->probe) tap->probe(k+1,Scur,D); if(tap && k+1==tap->stop) break;
' src/marsv4_cpu_ref.h > "$tmp/probe.h"

g++ -O3 -march=native -std=c++20 -fopenmp -I"$tmp" -Isrc "$root/mars/rounding.cpp" -o "$tmp/run"
out="${2:-$root/results/reach}"
mkdir -p "$out"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
src="$root/results/crossing/prefixes.csv"
{ head -n 2405 "$src"; tail -n 64 "$src"; sed -n '2406,3109p' "$src"; } > "$tmp/last.csv"
"$tmp/run" exhaustive < "$tmp/last.csv" > "$tmp/last_masks.csv"
python3 "$root/scripts/reach_pack.py" "$tmp" "$out"
python3 "$root/scripts/reach_score.py" "$out"
