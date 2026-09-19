"""
Order-book reconstruction validation (Report 03, Section 2.1): the first one-second reconstruction (lob_snapshots_highfreq) against the
corrected one (lob_snapshots_highfreq_v2) on the same trading day, per coin:
  (a) share of snapshots with a crossed book (best bid >= best ask);
  (b) distribution of the quoted spread in ticks (log x, cumulative);
(The trade-price-inside-book check quoted in the report is computed at trade time, not against start-of-second snapshots, and is not repeated here.)
Run from repo root.  Figure: figures/training_results/02_lob_validation.png; numbers printed.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[3]
P = REPO / 'data/processed'
DAY = '2025-12-10'
TICK = {'BTC': 1.0, 'ETH': 0.1, 'SOL': 0.01}
COLS = {'BTC': '#F7931A', 'ETH': '#627EEA', 'SOL': '#14A56A'}


def stats(d, coin):
    df = pd.read_parquet(P / d / f'{DAY}_{coin}_1000ms.parquet', columns=['bid_px_0', 'ask_px_0'])
    z = np.load(REPO / f'experiments/guo_control/cache/{DAY}_{coin}.npz')
    b, a = df.bid_px_0.to_numpy(float), df.ask_px_0.to_numpy(float)
    ok = np.isfinite(a) & np.isfinite(b)
    crossed = (b >= a)[ok].mean(); sp = ((a - b) / TICK[coin])[ok & (a > b)]
    T = len(df); kbin = np.repeat(np.arange(T), np.diff(z['tr_ptr'])); px = z['tr_px']
    inside = ((px >= b[kbin] - TICK[coin] - 1e-9) & (px <= a[kbin] + TICK[coin] + 1e-9))[ok[kbin]].mean()
    return crossed, sp, inside


def main():
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.2)); res = {}
    for i, coin in enumerate(COLS):
        for j, (d, lab) in enumerate((('lob_snapshots_highfreq', 'first version'), ('lob_snapshots_highfreq_v2', 'corrected'))):
            cr, sp, ins = stats(d, coin); res[(coin, lab)] = (cr, np.median(sp), np.percentile(sp, 95), ins)
            ax[0].bar(i + (j - .5) * .38, cr * 100, .34, color=COLS[coin], alpha=.45 if j == 0 else 1)
            x = np.sort(sp); ax[1].plot(x, np.arange(1, len(x) + 1) / len(x), color=COLS[coin], ls='--' if j == 0 else '-', label=f'{coin} {lab}')
            print(coin, lab, 'crossed %.3f%% | spread ticks median %.1f p95 %.1f | trades inside %.1f%%' % (cr * 100, np.median(sp), np.percentile(sp, 95), ins * 100), flush=True)
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(list(COLS))
    ax[0].set_ylabel('% of snapshots crossed'); ax[0].set_title('(a) Crossed books (light: first version)', fontsize=10)
    ax[1].set_xscale('log'); ax[1].set_xlabel('quoted spread (ticks)'); ax[1].set_ylabel('cumulative share'); ax[1].legend(fontsize=7)
    ax[1].set_title('(b) Spread distribution', fontsize=10)
    for a_ in ax: a_.grid(alpha=.25)
    fig.suptitle(f'Order-book reconstruction: first version vs corrected ({DAY})', fontweight='bold'); fig.tight_layout()
    fig.savefig(REPO / 'figures/training_results/02_lob_validation.png', dpi=150)


if __name__ == '__main__':
    main()
