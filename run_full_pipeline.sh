#!/bin/bash
set -e
source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate hyperliquid-rl
cd /home/aaran/Hyperliquid-RL

echo "[$(date +%H:%M:%S)] STAGE 1: rebuilding episode corpus (19 days x 3 coins, 70ms) -- trade dedup, per-coin inventory_cost normalization, trading_pnl/holding_pnl winsorization"
python3 src/research/episodes/episode_construction_full.py --tick-ms 70

echo "[$(date +%H:%M:%S)] STAGE 1 done. STAGE 2: RL training -- secondary agent, fold 5, QR Q-function + robust median/IQR scaling, full 100k-step budget"
LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" python3 src/research/rl/train_pilot.py --agent secondary --fold 5 --n-steps 100000 --max-files 150

echo "[$(date +%H:%M:%S)] STAGE 2 done. Full pipeline complete."
