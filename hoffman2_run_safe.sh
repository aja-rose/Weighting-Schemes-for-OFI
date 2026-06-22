#!/bin/bash
#$ -N ofi_v4_safe
#$ -cwd
#$ -V
#$ -o ofi_v4_safe_$JOB_ID.log
#$ -j y
# Heuristic fallback: no API calls, deterministic agent search.
# Runs much faster than the LLM job — 1-2h is generous headroom.
#$ -l h_data=64G,h_rt=4:00:00
#$ -pe shared 4
#$ -M arose@ucla.edu
#$ -m bea

set -euo pipefail

echo "=== Job $JOB_ID started at $(date) ==="
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"
echo "Mode: --agent-mode heuristic (deterministic, no API calls)"

. /u/local/Modules/default/init/modules.sh
module load python/3.9.6

if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi
source venv/bin/activate

pip install --quiet --upgrade pip
# No anthropic package needed — heuristic mode is pure numpy/scipy.
pip install --quiet "numpy<2" "pandas<2.1" scikit-learn scipy matplotlib py7zr

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

echo "=== Starting V4 experiment (heuristic) at $(date) ==="
python3 -m src.v4.experiment \
    --universe universe.csv \
    --output-dir results/v4_safe \
    --cache-dir results/v4/cache \
    --agent-mode heuristic \
    --seed 20260612

echo "=== Job finished at $(date) ==="
