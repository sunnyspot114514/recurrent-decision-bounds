#!/usr/bin/env bash
set -euo pipefail
here=$(realpath "$(dirname "$0")")
eng=$(realpath "$1")
work=$(realpath "$2")
(cd "$eng"; sha256sum -c "$here/inputs.sha256")
sed '/^    struct DumpTap {/a\        int stop = 9;
 /if (tap && k == sp.K1 - 1 && tap->S1)/i\            if(tap && k+1==tap->stop) break;
 s/const __m256 sr\([xyz]\) =/__m256 sr\1 =/
 /__m256 srz =/a\    ::lift_step(sx,sy,sz,rx,ry,rz,srx,sry,srz);
' "$eng/src/marsv4_cpu_ref.h" > "$work/lift_probe.h"
test "$(grep -c '::lift_step' "$work/lift_probe.h")" = 1
test "$(grep -c 'k+1==tap->stop' "$work/lift_probe.h")" = 1
g++ -O3 -march=native -std=c++20 -I"$work" -I"$eng/src" "$here/lift_engine.cpp" -o "$work/lift_engine"
tail -768 "$work/prefixes.csv" | "$work/lift_engine" "$eng/weights/marsv4_champion.mars" > "$work/lift_engine.csv"
