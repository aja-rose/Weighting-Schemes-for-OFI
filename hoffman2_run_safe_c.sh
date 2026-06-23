#!/bin/bash
#$ -N ofi_v4_c
#$ -cwd
#$ -V
#$ -o ofi_v4_c_$JOB_ID.log
#$ -j y
#$ -l h_data=16G,h_rt=4:00:00
#$ -pe shared 4
#$ -M arose@ucla.edu
#$ -m bea

set -euo pipefail

echo "=== Job C (5min, 30min, 1d) $JOB_ID started at $(date) ==="
echo "Host: $(hostname)"

. /u/local/Modules/default/init/modules.sh
module load python/3.9.6

if [ ! -d "venv" ]; then
    python3 -m venv venv
fi
source venv/bin/activate

pip install --quiet --upgrade pip
pip install --quiet "numpy<2" "pandas<2.1" scikit-learn scipy matplotlib py7zr

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

echo "=== Starting V4 experiment — Job C (5min+30min+1d, skip-contemp, 50 boot) at $(date) ==="
python3 -m src.v4.experiment \
    --universe universe.csv \
    --output-dir results/v4_safe_c \
    --cache-dir results/v4/cache \
    --agent-mode heuristic \
    --seed 20260612 \
    --buckets 5min 30min 1d \
    --skip-contemp \
    --bootstrap-reps 50

echo "=== Job C finished at $(date) ==="
