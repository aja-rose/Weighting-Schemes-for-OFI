#!/bin/bash
#$ -N ofi_v4
#$ -cwd
#$ -V
#$ -o ofi_v4_$JOB_ID.log
#$ -j y
# h_rt bumped from 1h: the genuine LLM agent (--agent-mode llm) adds Anthropic
# API round-trips per (bucket,target) cell, and a broadened universe is more
# compute. Raise h_data/h_rt further if running the full 14-name universe.
#$ -l h_data=64G,h_rt=12:00:00
#$ -pe shared 4
#$ -M arose@ucla.edu
#$ -m bea

set -euo pipefail

echo "=== Job $JOB_ID started at $(date) ==="
echo "Host: $(hostname)"
echo "Working directory: $(pwd)"

# --agent-mode llm makes the "agent" search method a genuine LLM-in-the-loop
# searcher (src/v4/agent_search.py). It requires ANTHROPIC_API_KEY in the job
# environment; the `#$ -V` above exports the submitting shell's environment, so
# `export ANTHROPIC_API_KEY=...` before `qsub` is sufficient. Fail early and
# clearly if it is missing, rather than after reconstruction/fitting.
if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
    echo "ERROR: ANTHROPIC_API_KEY is not set. --agent-mode llm needs it." >&2
    echo "       Run 'export ANTHROPIC_API_KEY=...' before qsub (with #\$ -V)," >&2
    echo "       or switch the command below to --agent-mode heuristic." >&2
    exit 1
fi

. /u/local/Modules/default/init/modules.sh
module load python/3.9.6

if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi
source venv/bin/activate

pip install --quiet --upgrade pip
# anthropic is required for --agent-mode llm (imported lazily by the agent path).
pip install --quiet "numpy<2" "pandas<2.1" scikit-learn scipy matplotlib py7zr anthropic

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

echo "=== Starting V4 experiment at $(date) ==="
# NOTE: this cluster job runs compute-only on the prebuilt cache (it does not
# install lobster-reconstructor). results/v4/cache must already contain every
# ticker in universe.csv; build it locally first if broadening the universe.
python3 -m src.v4.experiment \
    --universe universe.csv \
    --output-dir results/v4 \
    --cache-dir results/v4/cache \
    --agent-mode llm \
    --agent-model claude-sonnet-4-6 \
    --seed 20260612

echo "=== Job finished at $(date) ==="
