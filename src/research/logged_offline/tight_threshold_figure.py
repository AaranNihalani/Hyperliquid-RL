"""
Empirical support for the tight-quoter selection threshold (Report 03, Section 4.5).

For every candidate (address, coin) with episodes_v2 data, computes on the fold-5 training days (2025-12-08..10) and on
the held-out day (2025-12-11): the share of rows in which both own quotes are within X bps of the mid ('tightness'),
fills per 1,000 seconds, traded notional, trading PnL and the 0.3 bp maker rebate. Four panels:
  (a) ranked tightness (2 bps) per candidate with the 10% and 25% thresholds: is there a natural break?
  (b) threshold sensitivity: candidates selected, share of all fills, median fills rate and share with positive
      trading PnL incl. rebate, as a function of the threshold;
  (c) out-of-sample persistence: tightness on the training days vs the held-out day (Spearman, selected highlighted);
  (d) robustness to the definition: number selected at 25% for 1, 2, 5 bps.
Run from repo root.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO))

TRAIN = ['2025-12-08', '2025-12-09', '2025-12-10']
VAL = ['2025-12-11']
BPS = [1, 2, 5]
REBATE = 0.3e-4
OUT = REPO / 'figures' / 'training_results' / '06_tight_quoter_threshold.png'


def per_candidate(days, cset):
    acc = {}
    for d in days:
        for f in sorted(glob.glob(str(REPO / f'data/processed/episodes_v2/{d}_*_h*_1s.parquet'))):
            coin = f.split('_')[-3]
            e = pd.read_parquet(f, columns=['address', 'half_spread_bps', 'reservation_offset_bps', 'fill_buy_sz',
                                            'fill_sell_sz', 'fill_buy_vwap', 'fill_sell_vwap', 'trading_pnl_raw'])
            e = e[[(a, coin) in cset for a in e.address]]
            two = e.half_spread_bps.notna()
            bd = e.half_spread_bps - e.reservation_offset_bps
            ad = e.half_spread_bps + e.reservation_offset_bps
            cols = {'n': np.ones(len(e))}
            for b in BPS:
                cols[f't{b}'] = (two & (bd <= b) & (ad <= b)).to_numpy(float)
            cols['fills'] = ((e.fill_buy_sz.fillna(0) > 0) | (e.fill_sell_sz.fillna(0) > 0)).to_numpy(float)
            cols['notional'] = (e.fill_buy_sz.fillna(0) * e.fill_buy_vwap.fillna(0)
                                + e.fill_sell_sz.fillna(0) * e.fill_sell_vwap.fillna(0)).to_numpy(float)
            cols['pnl'] = e.trading_pnl_raw.fillna(0).to_numpy(float)
            g = pd.DataFrame(cols, index=e.address.to_numpy()).groupby(level=0).sum()
            for a, r in g.iterrows():
                k = (a, coin)
                acc[k] = acc.get(k, 0) + r
    df = pd.DataFrame(acc).T
    for b in BPS:
        df[f'share{b}'] = df[f't{b}'] / df['n']
    df['fills_rate'] = df['fills'] / df['n'] * 1000
    df['pnl_reb'] = df['pnl'] + REBATE * df['notional']
    return df


def main():
    cand = pd.read_csv(REPO / 'data/processed/market_maker_candidates.csv')
    cset = set(zip(cand.address, cand.coin))
    tr, va = per_candidate(TRAIN, cset), per_candidate(VAL, cset)
    both = tr.index.intersection(va.index)
    tr.to_csv(REPO / 'data/processed/tight_threshold_train.csv')
    print(f'{len(tr)} candidates on train days, {len(both)} present on the held-out day')

    fig, ax = plt.subplots(2, 2, figsize=(11.5, 8.2))
    # (a) ranked tightness
    s = tr['share2'].sort_values(ascending=False).to_numpy()
    a = ax[0, 0]
    a.plot(np.arange(1, len(s) + 1), s, 'o-', ms=3, color='#3B6EA8')
    for thr, c, lab in [(0.25, '#C0392B', '25%'), (0.10, '#E39A2D', '10%')]:
        a.axhline(thr, color=c, ls='--', lw=1)
        n = int((s >= thr).sum()); a.axvline(n + 0.5, color=c, ls=':', lw=1)
        a.text(38, thr + 0.012, f'threshold {lab}: {n} candidates', color=c, fontsize=9)
    a.set_xlim(0, 80); a.set_xlabel('candidate rank'); a.set_ylabel('share of seconds, both quotes within 2 bps')
    a.set_title('(a) Ranked tightness: a steep head, then a long tail', fontsize=10)
    # (b) sensitivity
    thr = np.linspace(0.02, 0.75, 60)
    n_sel, share_f, med_rate, pos = [], [], [], []
    for t in thr:
        m = tr['share2'] >= t
        n_sel.append(m.sum()); share_f.append(tr.loc[m, 'fills'].sum() / tr['fills'].sum())
        med_rate.append(tr.loc[m, 'fills_rate'].median() if m.any() else np.nan)
        pos.append((tr.loc[m, 'pnl_reb'] > 0).mean() if m.any() else np.nan)
    b = ax[0, 1]; b2 = b.twinx()
    b.plot(thr * 100, n_sel, color='#3B6EA8', label='candidates selected'); b.set_ylabel('candidates selected', color='#3B6EA8')
    b2.plot(thr * 100, np.array(share_f) * 100, color='#2E8B57', label='share of all fills (%)')
    b2.plot(thr * 100, np.array(pos) * 100, color='#8E44AD', ls='--', label='% with positive PnL incl. rebate')
    b2.set_ylabel('%'); b2.set_ylim(0, 105)
    for t in (10, 25): b.axvline(t, color='grey', ls=':')
    b.set_xlabel('tightness threshold (% of seconds within 2 bps)')
    b.set_title('(b) Sensitivity to the threshold', fontsize=10)
    h1, l1 = b.get_legend_handles_labels(); h2, l2 = b2.get_legend_handles_labels()
    b.legend(h1 + h2, l1 + l2, fontsize=8, loc='upper right')
    # (c) persistence
    c = ax[1, 0]
    x, y = tr.loc[both, 'share2'], va.loc[both, 'share2']
    sel = x >= 0.25
    c.scatter(x[~sel], y[~sel], s=14, color='#9AA5B1', label='other candidates')
    c.scatter(x[sel], y[sel], s=26, color='#C0392B', label='selected (>=25%)')
    rho = spearmanr(x, y).correlation
    c.plot([0, 1], [0, 1], color='k', lw=0.6); c.set_xlim(-0.02, 1); c.set_ylim(-0.02, 1)
    c.set_xlabel('tightness, training days (12-08 to 10)'); c.set_ylabel('tightness, held-out day (12-11)')
    c.set_title(f'(c) Persistence on the held-out day (Spearman {rho:.2f}, n={len(both)})', fontsize=10); c.legend(fontsize=8)
    # (d) definition robustness
    d = ax[1, 1]
    ns = {f'{bps} bps': [int((tr[f'share{bps}'] >= t).sum()) for t in (0.10, 0.25, 0.50)] for bps in BPS}
    w = 0.25; xs = np.arange(3)
    for i, (k, v) in enumerate(ns.items()):
        d.bar(xs + (i - 1) * w, v, w, label=f'within {k}')
        for xi, vi in zip(xs + (i - 1) * w, v): d.text(xi, vi + 1, str(vi), ha='center', fontsize=8)
    d.set_xticks(xs); d.set_xticklabels(['>=10%', '>=25%', '>=50%'])
    d.set_xlabel('threshold on tight share'); d.set_ylabel('candidates selected')
    d.set_title('(d) Dependence on the tightness definition', fontsize=10); d.legend(fontsize=8)
    for a_ in ax.ravel(): a_.grid(alpha=0.25)
    fig.suptitle('Selecting the tight quoters: evidence for the threshold', y=0.995, fontweight='bold')
    fig.tight_layout(); fig.savefig(OUT, dpi=150); print('saved', OUT)
    print('rho persistence: %.3f' % rho)
    for t in (0.10, 0.25, 0.50):
        m = tr['share2'] >= t
        print(f'threshold {t:.2f}: n={m.sum()} share_fills={tr.loc[m, "fills"].sum()/tr["fills"].sum():.3f} '
              f'median_rate={tr.loc[m, "fills_rate"].median():.1f} positive={(tr.loc[m, "pnl_reb"]>0).mean():.2f}')
    m25 = tr['share2'] >= 0.25
    print('selected on train, fraction still >=25%% on 12-11: %.2f' % (va.loc[tr.index[m25].intersection(va.index), 'share2'] >= 0.25).mean())


if __name__ == '__main__':
    main()
