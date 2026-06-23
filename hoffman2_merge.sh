#!/bin/bash
# Merge results from the three parallel V4 jobs into a single output directory.
# Usage: bash hoffman2_merge.sh
set -euo pipefail

DIRS=(results/v4_safe_a results/v4_safe_b results/v4_safe_c)
OUT=results/v4_safe

mkdir -p "$OUT"

for csv in $(ls "${DIRS[0]}"/*.csv 2>/dev/null | xargs -I{} basename {}); do
    first=true
    for dir in "${DIRS[@]}"; do
        src="$dir/$csv"
        [ -f "$src" ] || continue
        if $first; then
            cp "$src" "$OUT/$csv"
            first=false
        else
            tail -n +2 "$src" >> "$OUT/$csv"
        fi
    done
    echo "  merged $csv"
done

echo "=== Merged into $OUT ==="
echo "CSV files:"
ls -lh "$OUT"/*.csv 2>/dev/null
