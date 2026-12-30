#!/usr/bin/env bash
# Requires a completed coupled.sh replay in $2. Reuse identical training rows.
set -euo pipefail
repo=$(realpath "$(dirname "$0")/..")
eng=$(realpath "$1")
old=$(realpath "$2")
mkdir "${3:?new scratch directory}"
cd "$3"
(cd "$eng"; sha256sum -c "$repo/mars/inputs.sha256")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}
weights="$eng/weights/marsv4_champion.mars"
py="$repo/scripts"
sed 's/horizon?380125/horizon?30122026/' "$repo/mars/fresh.cpp" > gen.cpp
g++ -std=c++20 -O3 -I"$eng/src" gen.cpp -o gen
cat "$old"/{exclude,prefixes}.csv "$repo"/icwm/{replay,fresh,confirm,holdout}/prefixes.csv |
    awk 'NR==1 || $1!="prefix"' > exclude.csv
./gen horizon < "$repo/results/joint/prefixes.csv" > prefixes.csv
cmp <(head -2405 prefixes.csv) <(head -2405 "$old/prefixes.csv")
sed 's/int start=.*end=mode/int start=split,end=mode/' "$repo/mars/timing.cpp" > suffix.cpp
grep -q 'int start=split,' suffix.cpp
g++ -O3 -march=native -std=c++20 -fopenmp -I"$old" -I"$eng/src" suffix.cpp -o run
head -n $((2404*49)) "$old/gram" > gram
./run fit - "$weights" < prefixes.csv >> gram
python3 "$py/operator_axes.py" "$PWD" 3172 curve
head -n $((2404*12)) "$old/early.csv" > early.csv
./run early vectors "$weights" < prefixes.csv >> early.csv
./run curve projected "$weights" < prefixes.csv > curve
ln -s "$old/train.csv" .
for i in {0..2403}; do ln -s "$old"/{early,train}_"$i".bin .; done
python3 "$py/quad_fit.py" "$PWD"
python3 "$py/coupled.py" "$PWD" fit
python3 "$py/lift.py" "$PWD" predict
./run test vectors "$weights" < prefixes.csv > test.csv
python3 "$py/lift.py" "$PWD" score
