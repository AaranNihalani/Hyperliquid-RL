#!/bin/bash
# Rebuilds the episode corpus and trains the secondary ([I]) agent from scratch.
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate hyperliquid-rl
cd "$SCRIPT_DIR"

echo "[$(date +%H:%M:%S)] STAGE 1: rebuilding episode corpus (19 days x 3 coins, 70ms)"
python3 src/research/episodes/episode_construction_full.py --tick-ms 70

echo "[$(date +%H:%M:%S)] STAGE 2: training secondary agent (fold 5, 100k steps)"
LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" python3 src/research/rl/train_pilot.py --agent secondary --fold 5 --n-steps 100000 --max-files 150 --device cuda:0

echo "[$(date +%H:%M:%S)] Pipeline complete."
