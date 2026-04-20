#!/usr/bin/env bash
# Usage: ./run_variant.sh <variant> <n-seeds>
# Runs seeds 0..n-1 sequentially and writes a summary.
set -euo pipefail

VARIANT="${1:?variant name required}"
N="${2:?n-seeds required}"

for ((i=0; i<N; i++)); do
  echo "== $VARIANT seed=$i =="
  python3 -m adult_classifier.train --variant "$VARIANT" --seed "$i"
done

python3 -c "from adult_classifier.train import summarize; import json; print(json.dumps(summarize('$VARIANT', 'outputs'), indent=2))"
