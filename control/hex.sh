#!/usr/bin/env bash
set -euo pipefail
here=$(realpath "$(dirname "$0")")
src=$(realpath "$1")
mkdir -p "$2"
cd "$2"
(cd "$src"; sha256sum -c "$here/hex.sha256")
for name in pdec_v3_fast s8_spinorflow_fast; do
    dim=Dtot_
    if [ "$name" = s8_spinorflow_fast ]; then dim=kDtot; fi
    sed "0,/for (int t = 0; t < kc_b; ++t) CatcherTickAvx2/s//::enter(X_, $dim, Np_, kc_b); for (int t = 0; t < kc_b; ++t) CatcherTickAvx2/" "$src/src/$name.h" > "$name.h"
done
g++ -O3 -std=c++20 -march=native -I. -I"$src/src" "$here/hex.cpp" -o collect
./collect "$src/weights/hexode_s7_28ep_128k.bin" "$src/weights/hexode_s8_spinorflow_128k.bin"
