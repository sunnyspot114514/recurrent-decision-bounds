#!/usr/bin/env bash
set -euo pipefail
src="$(realpath ..)"
eng="$(realpath "$1")"
mkdir -p "$2"
cd "$2"
sed 's/horizon?380125/horizon?20261231/' "$src/mars/fresh.cpp" > gen.cpp
g++ -std=c++20 -O3 -I"$eng/src" gen.cpp -o gen
{ echo prefix; for f in "$src"/results/*/prefixes.csv "$src"/icwm/fresh/prefixes.csv "$src"/icwm/confirm/prefixes.csv; do tail -n+2 "$f" |cut -c1-32 |grep -E '^[a-h1-8]{32}$'; done; } > exclude.csv
./gen horizon < "$src/results/horizon/prefixes.csv" > new.csv
