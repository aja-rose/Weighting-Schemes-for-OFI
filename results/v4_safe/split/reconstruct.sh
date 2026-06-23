#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."

for name in locked_test_predictions pnl_contributions; do
    cat "split/${name}_part1.csv" > "${name}.csv"
    tail -n +2 "split/${name}_part2.csv" >> "${name}.csv"
    echo "Reconstructed ${name}.csv ($(wc -l < "${name}.csv") lines)"
done
