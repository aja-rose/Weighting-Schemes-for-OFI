#!/bin/bash
#$ -N ofi_v4
#$ -cwd
#$ -o ofi_v4_$JOB_ID.log
#$ -j y
#$ -l h_data=16G,h_rt=1:00:00
#$ -pe shared 4
#$ -M arose@ucla.edu
#$ -m bea

set -euo pipefail

echo "=== Job $JOB_ID started at $(date) ==="
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

. /u/local/Modules/default/init/modules.sh
module load python/3.11.9

if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi
source venv/bin/activate

pip install --quiet --upgrade pip
pip install --quiet numpy pandas scikit-learn scipy matplotlib py7zr

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

echo "=== Starting V4 experiment at $(date) ==="
python3 -m src.v4.experiment \
    --universe universe.csv \
    --output-dir results/v4 \
    --cache-dir results/v4/cache \
    --seed 20260612

echo "=== Job finished at $(date) ==="
