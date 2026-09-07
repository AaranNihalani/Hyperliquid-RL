#!/bin/bash
set -e
source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate hyperliquid-rl
cd /home/aaran/Hyperliquid-RL

echo "[$(date +%H:%M:%S)] STAGE 1: rebuilding episode corpus (19 days x 3 coins, 70ms) -- trade dedup, per-coin inventory_cost normalization, trading_pnl/holding_pnl winsorization"
python3 src/research/episodes/episode_construction_full.py --tick-ms 70

echo "[$(date +%H:%M:%S)] STAGE 2: RL training -- secondary agent, fold 5, QR Q-function + robust median/IQR scaling, fixed alpha/temp, full 100k-step budget, GPU"
# --device not passed explicitly: train_pilot.py now defaults to configs/base.yaml's
# experiment.device (cuda) when a GPU is available, ~10x faster than the CPU default this script
# silently ran on for every prior full run (2026-09-07 fix).
LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" python3 src/research/rl/train_pilot.py --agent secondary --fold 5 --n-steps 100000 --max-files 150

echo "[$(date +%H:%M:%S)] STAGE 2 done. Full pipeline complete."
