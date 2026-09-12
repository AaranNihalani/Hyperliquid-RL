#!/bin/bash
set -e
source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate hyperliquid-rl
cd /home/aaran/Hyperliquid-RL

echo "[$(date +%H:%M:%S)] STAGE 1: rebuilding episode corpus (19 days x 3 coins, 70ms) -- trade dedup, per-coin inventory_cost normalization, trading_pnl/holding_pnl winsorization, action space now (reservation_offset, half_spread>=0) in basis points of mid (2026-09-12 structural fix, replacing independent bid_offset/ask_offset after five failed reward-shaping attempts to stop a crossing exploit -- see REVISION_PLAN.md), holding_pnl dampened (AMM-ORL's DP_t) and open_close_reward (OCR_t) included"
python3 src/research/episodes/episode_construction_full.py --tick-ms 70

echo "[$(date +%H:%M:%S)] STAGE 2: RL training -- secondary agent, fold 5, Cal-QL + QR Q-function, robust median/IQR scaling, Lagrangian alpha (tau=10, slow dual), fixed temp, zero actor weight_decay, swish activation, critic gradient clipping, bps action space, conservative_weight=0.1 (calibrated 2026-09-10 after confirming 5.0 flattened the critic's action-dependence), full 100k-step budget, GPU"
LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" python3 src/research/rl/train_pilot.py --agent secondary --fold 5 --n-steps 100000 --max-files 150 --device cuda:0

echo "[$(date +%H:%M:%S)] STAGE 2 done. Full pipeline complete."
