#!/bin/bash
# Full time-travel replication: N=48 agents x 3 train days x {jump,seq} training, each tested on the
# 3 train days + the held-out day under {jump,seq}.  Runs sequentially over (coin, latency).
cd /home/aaran/Hyperliquid-RL
PY=/home/aaran/miniconda3/envs/hyperliquid-rl/bin/python3
W=${WORKERS:-40}
for cfg in "BTC 1.0" "BTC 0.25" "SOL 1.0" "SOL 0.25" "ETH 1.0" "ETH 0.25"; do
  set -- $cfg; COIN=$1; L=$2
  OUT=experiments/time_travel/${COIN,,}_l$L
  echo "[$(date +%T)] === $COIN l=$L -> $OUT"
  $PY -m src.research.time_travel.train_eval --coin $COIN --latency $L --workers $W --out $OUT \
      --n-agents 48 --train-updates 15000 > experiments/time_travel/${COIN,,}_l$L.log 2>&1
  $PY -m src.research.time_travel.aggregate --run $OUT --coin $COIN > $OUT/aggregate.log 2>&1
  echo "[$(date +%T)] finished $COIN l=$L"
done
echo "[$(date +%T)] ALL RUNS DONE"
