"""
Figures for Report 01: (17) Binance lead-lag and market-maker event study, (18) descriptive tests from the literature.  Reads the (masked) outputs of
src/research/binance/*.py and src/research/cartea_tests/*.  Run from repo root.  Figures: figures/order_flow/17_binance_leadlag.png, 18_literature_tests.png
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[3]; OUT = R / 'figures/order_flow'
COL = {'BTC': '#F7931A', 'ETH': '#627EEA', 'SOL': '#14A56A'}; COINS = ['BTC', 'ETH', 'SOL']

# ---- 17 Binance
C = pd.read_pickle(R / 'experiments/binance/ccf_arrays.pkl'); ev = pd.read_csv(R / 'experiments/binance/mm_event_study.csv')
fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9))
for c in COINS:
    m = np.mean(C[(c, 'trade100')], 0); ks = np.arange(-300, 301) * 0.1; s = (ks >= -3) & (ks <= 3); ax[0].plot(ks[s], m[s], color=COL[c], label=c)
    ax[1].plot(np.arange(-3, 4), np.mean(C[(c, 'mid1s')], 0), 'o-', color=COL[c], label=c)
for a in ax[:2]: a.axvline(0, color='grey', lw=.6); a.legend(fontsize=8); a.set_xlabel('lag k (s); k > 0: Binance leads'); a.set_ylabel('correlation of returns')
ax[0].set_title('(a) 100 ms trade-price returns', fontsize=10); ax[1].set_title('(b) 1 s returns, book mid vs Binance', fontsize=10)
e = ev[(ev.kind == 'event') & (ev.coin == 'BTC')]
for g, col, lab in (('fast', '#C0392B', 'fast market makers\' own mid'), ('slow', '#8E44AD', 'slow market makers\' own mid')):
    d = e[e.group == g]; ax[2].plot(d.tau, d.OWNmid, color=col, label=lab)
d = e[e.group == 'fast']; ax[2].plot(d.tau, d.HLmid, 'k--', label='Hyperliquid book mid'); ax[2].plot(d.tau, d.BN, ':', color='#1f77b4', label='Binance')
ax[2].axvline(0, color='grey', lw=.6); ax[2].set_xlabel('seconds from a Binance move above 2 bps'); ax[2].set_ylabel('move vs t = -1 (bps, sign-normalised)')
ax[2].legend(fontsize=7); ax[2].set_title('(c) BTC event study', fontsize=10)
for a in ax: a.grid(alpha=.25)
fig.tight_layout(); fig.savefig(OUT / '17_binance_leadlag.png', dpi=150)

# ---- 18 literature tests
A = pd.read_csv(R / 'experiments/cartea_tests/partA_by_day.csv'); Cm = pd.read_csv(R / 'experiments/cartea_tests/partC_i_by_makertype.csv')
N = pd.read_csv(R / 'experiments/cartea_tests/neutrinos_summary.csv'); P = pd.read_csv(R / 'experiments/cartea_tests/neutrinos_predict.csv')
fig, ax = plt.subplots(2, 2, figsize=(11, 7.4)); w = .36; x = np.arange(3)
a = ax[0, 0]
for j, (md, lab, al) in enumerate((('candidates', 'Report 00 candidates', 1), ('top10_all', 'ten highest-volume addresses', .5))):
    v = [A[(A.coin == c) & (A.mmdef == md)].cnt_ratio.mean() for c in COINS]; a.bar(x + (j - .5) * w, v, w, color='#3B6EA8', alpha=al, label=lab)
a.axhline(1, color='k', ls='--', lw=.8); a.set_xticks(x); a.set_xticklabels(COINS); a.set_ylabel('observed / independent share of trades'); a.legend(fontsize=8)
a.set_title('(a) Trades with the set on both sides (ratio 1: independence)', fontsize=9)
a = ax[0, 1]
for j, (flag, lab, al) in enumerate(((True, 'candidate makers', 1), (False, 'other makers', .5))):
    v = [Cm[(Cm.coin == c) & (Cm.mk_mm == flag)].b1_cnt.iloc[0] * 100 for c in COINS]; a.bar(x + (j - .5) * w, v, w, color='#2E8B57', alpha=al, label=lab)
a.set_xticks(x); a.set_xticklabels(COINS); a.set_ylabel('% of maker fills within one block of placement'); a.legend(fontsize=8); a.set_title('(b) Age of the resting order when it is hit', fontsize=9)
a = ax[1, 0]; b = N[N.day == 'both'].set_index('coin')
a.bar(x - w / 2, [b.loc[c.lower(), 'share_all_msgs'] * 100 for c in COINS], w, color='#C0392B', label='post-only rejected, share of all messages')
a.bar(x + w / 2, [b.loc[c.lower(), 'top8'] * 100 for c in COINS], w, color='#E39A2D', label='eight most active addresses, share of records')
a.set_xticks(x); a.set_xticklabels(COINS); a.set_ylabel('%'); a.legend(fontsize=7); a.set_title('(c) Rejected post-only flow, 2025-12-15 and 16', fontsize=9)
a = ax[1, 1]
for c in COINS:
    d = P[(P.coin == c.lower()) & (P.subset == 'all')].sort_values('offset'); a.plot(d.offset, d.acc * 100, 'o-', color=COL[c], label=c)
    a.axhline(P[(P.coin == c.lower()) & P.subset.str.startswith('placebo')].acc.iloc[0] * 100, color=COL[c], ls=':', lw=.8)
a.set_xlabel('block offset of the imbalance relative to the price change'); a.set_ylabel('% sign agreement'); a.legend(fontsize=8)
a.set_title('(d) Message imbalance vs next price change (dotted: placebo)', fontsize=9)
for a in ax.ravel(): a.grid(alpha=.25)
fig.tight_layout(); fig.savefig(OUT / '18_literature_tests.png', dpi=150)
