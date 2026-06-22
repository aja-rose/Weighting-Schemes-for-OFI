#!/bin/bash
# Transfer project to Hoffman2 and submit the job.
# Run this script from your local machine.
#
# PREREQUISITES for the genuine-agent rerun (hoffman2_run.sh uses --agent-mode llm):
#   1. The cluster job is COMPUTE-ONLY on the prebuilt cache (it does not install
#      lobster-reconstructor or ship LOBSTER_Data). Step 3 below syncs
#      results/v4/cache, so that cache must ALREADY contain a panel for every
#      ticker in universe.csv. If you are broadening from 2 names to the full 14,
#      build the cache locally first (run the pipeline locally once so all
#      universe tickers are reconstructed and cached) BEFORE running this script.
#   2. ANTHROPIC_API_KEY must be exported in the shell that runs `qsub`
#      (hoffman2_run.sh uses `#$ -V` to forward it into the job). See the submit
#      instructions printed at the end of this script.

set -euo pipefail

REMOTE="arose@hoffman2.idre.ucla.edu"
REMOTE_DIR="~/OFI_weighting_schemes"

echo "=== Step 1: Create remote directory ==="
ssh "$REMOTE" "mkdir -p $REMOTE_DIR/results/v4"

echo "=== Step 2: Sync source code + config ==="
rsync -avz --progress \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='src/alphamark' \
    --exclude='archive' \
    --exclude='LOBSTER_Data' \
    --exclude='output' \
    --exclude='docs' \
    --exclude='tmp' \
    --exclude='.git' \
    --exclude='venv' \
    --exclude='*.docx' \
    /Users/ajarose/OFI_weighting_schemes/ \
    "$REMOTE:$REMOTE_DIR/"

echo "=== Step 3: Sync cached panels (541 MB, largest piece) ==="
rsync -avz --progress \
    /Users/ajarose/OFI_weighting_schemes/results/v4/cache/ \
    "$REMOTE:$REMOTE_DIR/results/v4/cache/"

echo "=== Transfer complete ==="
echo ""
echo "To submit the job, run (ANTHROPIC_API_KEY is forwarded via #\$ -V):"
echo "  ssh $REMOTE \"cd $REMOTE_DIR && export ANTHROPIC_API_KEY=... && qsub hoffman2_run.sh\""
echo ""
echo "To monitor:"
echo "  ssh $REMOTE \"qstat -u arose\""
echo ""
echo "To pull results back after completion:"
echo "  rsync -avz $REMOTE:$REMOTE_DIR/results/v4/ /Users/ajarose/OFI_weighting_schemes/results/v4_hoffman2/"
