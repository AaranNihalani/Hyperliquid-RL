"""
Figure for Report 02 Section 5.2: the rolling walk-forward split.  One row per fold; blue = 3 training days, orange = test day (letters give the
day's volatility tercile for BTC/ETH/SOL: L, M, H); folds 0-4 (grey band) overlap the encoder's pretraining days and are excluded, 5-9 are the
validation folds, 10-15 the final-evaluation folds.  Top strip: encoder pretraining days; markers below: days with a trade-feed outage.
Run from repo root.  Figure: figures/training_results/03_fold_timeline.png.
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[3]
m = pd.read_parquet(REPO / 'data/processed/rolling_fold_manifest_v2.parquet')
tc = pd.read_parquet(REPO / 'data/processed/of_day_volatility_terciles.parquet')
days = sorted(m.date.unique()); ix = {d: i for i, d in enumerate(days)}
terc = {(str(r.trading_day.date()), r.coin): r.vol_tercile[0].upper() for r in tc.itertuples()}
gaps = set(pd.read_csv(REPO / 'data/processed/trade_gaps.csv').day)
ENC = [d for d in days if d <= '2025-12-07']
fig, ax = plt.subplots(figsize=(10.5, 6.2))
for f in range(16):
    g = m[m.fold_id == f]
    for d in sorted(g[g.split == 'train'].date.unique()): ax.add_patch(plt.Rectangle((ix[d] - .45, f - .4), .9, .8, color='#3B6EA8'))
    for d in sorted(g[g.split != 'train'].date.unique()):
        ax.add_patch(plt.Rectangle((ix[d] - .45, f - .4), .9, .8, color='#E39A2D'))
        ax.text(ix[d], f, '/'.join(terc[(d, c)] for c in ('BTC', 'ETH', 'SOL')), ha='center', va='center', fontsize=7, color='k')
ax.axhspan(-.5, 4.5, color='#999999', alpha=.18, zorder=0)
for a, b, lab in ((4.5, 9.5, 'validation'), (9.5, 15.5, 'final evaluation')): ax.axhline(a, color='k', lw=.8, ls='--')
ax.text(len(days) - .3, 2, 'excluded\n(encoder overlap)', fontsize=8, va='center', ha='left', color='#555')
ax.text(len(days) - .3, 7, 'validation\n(tuning)', fontsize=8, va='center', ha='left', color='#555')
ax.text(len(days) - .3, 12.5, 'final\nevaluation', fontsize=8, va='center', ha='left', color='#555')
for d in ENC: ax.add_patch(plt.Rectangle((ix[d] - .45, -1.35), .9, .4, color='#2E8B57'))
ax.text(-.5, -1.15, 'encoder\npretraining', fontsize=7, ha='right', va='center')
for d in gaps: ax.plot(ix[d], 15.85, 'v', color='#C0392B', ms=7)
ax.text(-.5, 15.85, 'trade-feed outage', fontsize=7, ha='right', va='center', color='#C0392B')
ax.set_xticks(range(len(days))); ax.set_xticklabels([d[5:] for d in days], rotation=60, fontsize=8)
ax.set_yticks(range(16)); ax.set_ylabel('fold'); ax.set_xlim(-.6, len(days) + 1.6); ax.set_ylim(16.3, -1.7)
ax.set_title('Rolling walk-forward split: 3 training days (blue), 1 test day (orange; volatility tercile BTC/ETH/SOL)', fontsize=10)
fig.tight_layout(); fig.savefig(REPO / 'figures/training_results/03_fold_timeline.png', dpi=150)
