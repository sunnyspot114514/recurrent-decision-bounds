#!/usr/bin/env bash
# From repository root. The control and direction runs must share this TMP.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
m="$1"; h="$2"; tmp="$3"
cd "$(dirname "$0")/.."
dst="$tmp/moving"
mkdir "$dst"
python3 moving/test_guard.py test mars "$tmp/mars" "$tmp/newmars" "$tmp/cache" "$dst/check"
for tag in mars s7 s8; do
    src=hex
    if [[ $tag == mars ]]; then src=mars; fi
    python3 moving/model.py lock "$tag" "$tmp/$src" "$tmp/new$src" "$tmp/cache" "$dst/check"
    python3 moving/check.py check "$tag" "$tmp/$src" "$tmp/new$src" "$tmp/cache" "$dst/check" "$tmp/cache"
done
export OMP_NUM_THREADS=6
bash moving/mars.sh "$m" "$tmp/mars" "$dst/a" "$tmp/newmars/prefixes.csv"
bash moving/panel.sh "$m" "$tmp/mars" "$dst/a" "$tmp/cache" "$dst/locked" "$dst/results"
bash moving/repeat.sh "$m" "$tmp/mars" "$dst/a" "$dst/b"
bash moving/panel.sh "$m" "$tmp/mars" "$dst/b" "$tmp/cache" "$dst/locked2" "$dst/results/repeat"
bash moving/hex.sh "$h" "$dst/hex"
for tag in s7 s8; do
    bash moving/hexpanel.sh "$tag" "$tmp/hex" "$dst/hex" "$tmp/cache" "$dst/locked" "$dst/results"
done
for f in moving/results/{,repeat/}*.csv; do diff "$f" "$dst/${f#moving/}"; done
