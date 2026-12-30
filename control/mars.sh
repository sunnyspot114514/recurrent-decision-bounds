#!/usr/bin/env bash
# Same coupled replay, allowing tied training logits in unused ratio diagnostics.
set -euo pipefail
cd "$(dirname "$0")/.."
base=$PWD
mkdir -p "$2"
tmp=$(realpath "$2")
sed -e 's/m.min()>0/m.min()>=0/' -e 's@u/m)@u/np.maximum(m,1e-12))@g' scripts/operator_axes.py > "$tmp/axes.py"
sed -e 's@^here=.*@here="$base/mars"@' -e 's@$scripts/operator_axes.py@$tmp/axes.py@' mars/coupled.sh > "$tmp/replay.sh"
export base
bash "$tmp/replay.sh" "$1" "$2"
