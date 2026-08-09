"""
Generates the ACF-vs-lag figure for Report 01's order-flow autocorrelation section:
shows the actual power-law fit (not just its summary statistics) for the validation day,
all three coins. of_daily_acf_fit.parquet only stores the fitted summary (gamma, R^2,
n_sig_lags), not the underlying ACF array, so it's recomputed here from raw trades for
this one day only -- cheap (single day, ~20-60s/coin).

Run from repo root.
"""

import sys
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO    = Path(__file__).resolve().parent.parent.parent
TRADES  = REPO / 'data' / 'trades'
FIG_DIR = REPO / 'notebooks' / 'figures' / 'order_flow'

sys.path.insert(0, str(REPO / 'scripts'))

import numpy as np
import pandas as pd
from read_data import read_trades
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': '#EBEBEB', 'grid.linewidth': 0.5,
    'font.family': 'sans-serif', 'font.size': 10, 'axes.titlesize': 11,
    'axes.titleweight': 'bold', 'axes.labelsize': 10,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
    'figure.dpi': 120, 'savefig.dpi': 150, 'savefig.bbox': 'tight',
})
COIN_COLORS = {'BTC': '#F7931A', 'ETH': '#627EEA', 'SOL': '#14F195'}
COINS = ['BTC', 'ETH', 'SOL']
DATE = '2025-12-15'
MAX_LAG = 5000


def acf_and_fit(sign, max_lag=MAX_LAG):
    n = len(sign)
    sign_c = sign - sign.mean()
    var = (sign_c ** 2).sum()
    acf = np.empty(max_lag)
    for lag in range(1, max_lag + 1):
        acf[lag - 1] = (sign_c[:-lag] * sign_c[lag:]).sum() / var
    sig_bound = 2 / np.sqrt(n)
    valid = acf > sig_bound
    first_invalid = int(np.argmax(~valid)) if not valid.all() else max_lag
    lags = np.arange(1, first_invalid + 1)
    slope, intercept = np.polyfit(np.log(lags), np.log(acf[:first_invalid]), 1)
    return acf, sig_bound, first_invalid, -slope, intercept


fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
for ax, coin in zip(axes, COINS):
    df = read_trades(str(TRADES), date=DATE, coins=[coin])
    df = df.sort_values('time', kind='mergesort').reset_index(drop=True)
    sign = np.where(df['side'].values == 'B', 1.0, -1.0)
    acf, sig_bound, n_sig, gamma, intercept = acf_and_fit(sign)

    lags = np.arange(1, MAX_LAG + 1)
    ax.loglog(lags, acf, color=COIN_COLORS[coin], lw=1, alpha=0.5, label='ACF (empirical)')
    fit_lags = np.arange(1, n_sig + 1)
    fit_line = np.exp(intercept) * fit_lags ** (-gamma)
    ax.loglog(fit_lags, fit_line, color='black', lw=1.8, ls='--',
              label=f'power-law fit ($\\gamma$={gamma:.3f})')
    ax.axhline(sig_bound, color='gray', lw=0.8, ls=':', label='significance bound')
    ax.axvline(n_sig, color='gray', lw=0.8, ls=':')
    ax.set_title(coin)
    ax.set_xlabel('lag (trades)')
    if coin == COINS[0]:
        ax.set_ylabel('trade-sign ACF')
    ax.legend(frameon=False, fontsize=8, loc='lower left')
    print(f"{coin}: gamma={gamma:.3f}, n_sig_lags={n_sig}, sig_bound={sig_bound:.5f}")

fig.suptitle(f'Trade-Sign Autocorrelation and Power-Law Fit — {DATE}', y=1.03)
plt.tight_layout()
plt.savefig(FIG_DIR / '06_acf_fit_example.png')
plt.close()
print("saved 06_acf_fit_example.png")
