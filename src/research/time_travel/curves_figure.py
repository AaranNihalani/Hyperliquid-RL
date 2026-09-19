"""
Figure for Report 03 Section 5: cumulative mean gain per agent update against the number of updates, for the four train/test time-handling
combinations, on days other than the training day (the paper's cross-validated setting), for BTC, ETH and SOL at latencies 1.0 s and 0.25 s.
Reads the per-task results of experiments/time_travel/<coin>_l<latency>/tasks.  Run from repo root.
Figure: figures/training_results/04_time_travel_curves.png
"""
import glob, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from src.research.time_travel.aggregate import COMBOS, load

fig, axs = plt.subplots(2, 3, figsize=(12, 6.2), sharex=True)
for i, lat in enumerate(('1.0', '0.25')):
    for j, coin in enumerate(('btc', 'eth', 'sol')):
        ax = axs[i, j]; run = REPO / f'experiments/time_travel/{coin}_l{lat}'
        rows = load(run); cfg = json.loads((run / 'config.json').read_text()); tdays = cfg['train_days'].split(',')
        for c in COMBOS:
            cs = [t['ckpt'] for r in rows for t in r['tests']
                  if (r['train_mode'], t['test_mode']) == c and t['test_day'] in tdays and t['test_day'] != r['train_day']]
            m = min(len(x) for x in cs); arr = np.array([x[:m] for x in cs])
            ax.plot(np.arange(1, m + 1) * 500, arr.mean(0), label=f'{c[0]} $\\to$ {c[1]}')
        ax.axhline(0, color='k', lw=.6); ax.grid(alpha=.3); ax.set_title(f'{coin.upper()}, latency {lat} s', fontsize=10)
        if j == 0: ax.set_ylabel('mean gain per update (lot-ticks)')
        if i == 1: ax.set_xlabel('agent update')
axs[0, 0].legend(fontsize=8)
fig.suptitle('Time-travel replica: cumulative gain per update (train and test on different days)', fontweight='bold')
fig.tight_layout(); fig.savefig(REPO / 'figures/training_results/04_time_travel_curves.png', dpi=150)
