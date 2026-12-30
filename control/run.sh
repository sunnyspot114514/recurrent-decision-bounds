#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
for model in mars s7 s8; do
    root=$1
    if [ "$model" != mars ]; then root=$2; fi
    python3 control/audit.py "$root" "$model" "$3" predict
    python3 control/audit.py "$root" "$model" "$3" score
    python3 control/growth.py "$root" "$model" "$3"
    python3 control/native.py "$root" "$model" "$3"
    python3 control/boundary.py "$root" "$model" "$3"
done
python3 control/check.py "$1" "$3"
