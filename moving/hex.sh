#!/usr/bin/env bash
# Generate an independent batch with the original Stage 2B collector.
set -euo pipefail
root=$(realpath "$(dirname "$0")/..")
mkdir -p "$2"; dst=$(realpath "$2")
mkdir "$dst/source"
cp "$root"/control/{hex.sha256,hex.sh} "$dst/source/"
sed -e 's/731907/940613/g' -e 's/12132+i/165132+i/' -e 's/512/256/g' "$root/control/hex.cpp" > "$dst/source/hex.cpp"
bash "$dst/source/hex.sh" "$1" "$dst"
