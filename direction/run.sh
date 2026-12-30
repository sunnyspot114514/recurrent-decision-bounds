#!/usr/bin/env bash
# Run from project root after the two control collectors.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
m="$1"; h="$2"; tmp="$3"
mkdir -p "$tmp/cache" "$tmp/tables"
bash direction/mars.sh "$m" "$tmp/mars" "$tmp/newmars"
python3 direction/fit_mars.py "$tmp/mars" "$tmp/cache"
run_stage(){
    python3 "direction/$1.py" "$2" "$3" "$tmp/$4" "$tmp/new$4" "$tmp/cache" "$tmp/tables"
}
run_stage experiment predict mars mars
bash direction/suffix.sh "$m" "$tmp/newmars"
bash direction/hex.sh "$h" "$tmp/newhex"
for tag in s7 s8; do run_stage experiment predict "$tag" hex; done
for tag in mars s7 s8; do
    src=hex
    if [[ $tag == mars ]]; then src=mars; fi
    run_stage experiment score "$tag" "$src"
    run_stage oracle oracle "$tag" "$src"
done
for f in direction/results/*.csv; do diff "$f" "$tmp/tables/${f##*/}"; done
