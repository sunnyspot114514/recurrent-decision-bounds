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

# Reuse the exact intervention coordinates of the timing experiment.
sed '/^std::string test(/,$d' "$root/mars/timing.cpp" > "$tmp/base.h"
sed -n '/^    auto st=Othello8State::Initial();/,/^    for(auto\&v:basis)/p' "$root/mars/timing.cpp" > "$tmp/setup.h"
grep -q 'sqrt(dot(v,v))' "$tmp/setup.h"
g++ -O3 -march=native -std=c++20 -fopenmp -shared -fPIC -I"$tmp" -Isrc "$root/mars/fiber.cpp" -o "$tmp/fiber.so"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$root/scripts/numerical.py" "$tmp/fiber.so" "$root/results/crossing/prefixes.csv" "${2:-$root/results/numerical}" "${3:-768}" "${@:4}"
