#!/bin/bash
set -e
source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate hyperliquid-rl
cd /home/aaran/Hyperliquid-RL

echo "[$(date +%H:%M:%S)] STAGE 1: rebuilding episode corpus (19 days x 3 coins, 70ms) -- trade dedup, per-coin inventory_cost normalization, trading_pnl/holding_pnl winsorization, bid_offset/ask_offset now in basis points of mid (was raw dollars)"
python3 src/research/episodes/episode_construction_full.py --tick-ms 70

echo "[$(date +%H:%M:%S)] STAGE 2: RL training -- secondary agent, fold 5, QR Q-function + robust median/IQR scaling (degenerate-IQR columns fixed), Lagrangian alpha (tau=10, slow dual), fixed temp, zero actor weight_decay, swish activation, critic gradient clipping, bps action space, full 100k-step budget, GPU"
LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" python3 src/research/rl/train_pilot.py --agent secondary --fold 5 --n-steps 100000 --max-files 150 --device cuda:0

echo "[$(date +%H:%M:%S)] STAGE 2 done. Full pipeline complete."
