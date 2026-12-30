#!/usr/bin/env bash
# Reuse the same binaries and training Gram rows, exclude the first new panel.
set -euo pipefail
repo=$(realpath "$(dirname "$0")/..")
eng=$(realpath "$1")
old=$(realpath "$2")
panel=$(realpath "$3")
mkdir "$4"
cd "$4"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}
cp "$panel"/{run,exclude.csv} .
tail -n +2 "$panel/prefixes.csv" >> exclude.csv
sed 's/horizon?931127/horizon?931128/' "$panel/independent.cpp" > repeat.cpp
g++ -std=c++20 -O3 -I"$eng/src" repeat.cpp -o repeat
./repeat horizon < "$repo/results/joint/prefixes.csv" > prefixes.csv
cmp <(head -2405 prefixes.csv) <(head -2405 "$old/prefixes.csv")
head -n $((2404*49)) "$old/gram" > gram
weights="$eng/weights/marsv4_champion.mars"
./run fit - "$weights" < prefixes.csv >> gram
python3 "$old/axes.py" "$PWD" 3172
./run early vectors "$weights" < prefixes.csv > early.csv
