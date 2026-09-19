"""
Avellaneda-Stoikov benchmark: finite- vs. infinite-horizon comparison, per the professor's
feedback that T is arbitrarily anchored to the volume-trough day boundary while trading is
actually continuous 24h. Runs BOTH quoting variants on the exact same out-of-sample test days,
train-fitted A/k, and per-coin eta/gamma (same risk-aversion parameter, same calibration --
Guo's gamma is the finite-horizon paper's eta), for a direct side-by-side comparison.

Formulas:
    finite:   see as_benchmark_pilot.py's run_as_backtest
    infinite: see as_benchmark_pilot.py's run_as_backtest_infinite (Gueant, Lehalle &
              Fernandez-Tapia 2013, Theorem 2 / Proposition 3)

Run from repo root. NOTE: A/k are re-fit on the same train pool as as_benchmark_full.py (not
candidate-dependent, so unaffected by the 1% threshold change); eta/gamma must match whatever
as_benchmark_full.py's ETA dict currently holds -- keep the two in sync.
"""

import sys
import time
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO   = Path(__file__).resolve().parent.parent.parent.parent
TRADES = REPO / 'data' / 'trades'
PROC   = REPO / 'data' / 'processed'
FIG_DIR = REPO / 'figures' / 'order_flow'

sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
from src.data.read_data import read_trades
from src.research.benchmark.as_calibration_pilot import fit_kappa_A
from src.research.benchmark.as_benchmark_pilot import run_as_backtest, run_as_backtest_infinite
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
COINS = ['BTC', 'ETH', 'SOL']
# must match as_benchmark_full.py's ETA dict -- same per-coin risk-aversion calibration, reused
# here as gamma for the infinite-horizon formula (same parameter, different paper's notation).
# Recalibrated against the 169-candidate (top-1%) set (as_eta_calibration.py rerun).
ETA = {'BTC': 2.666280e-05, 'ETH': 5.917645e-04, 'SOL': 9.761214e-03}
LOT_SIZES = {'BTC': 0.01, 'ETH': 0.1, 'SOL': 2.0}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


terciles = pd.read_parquet(PROC / 'of_day_volatility_terciles.parquet')
day_agg = pd.read_parquet(PROC / 'of_trading_days.parquet')

results = []

for coin in COINS:
    log(f"\n{'='*70}\n{coin}\n{'='*70}")
    coin_terciles = terciles[terciles['coin'] == coin]
    train_days = coin_terciles[coin_terciles['vol_tercile'].isin(['low', 'med'])]['trading_day']
    test_days = coin_terciles[coin_terciles['vol_tercile'] == 'high']['trading_day']

    train_frames = []
    for d in train_days:
        date_str = d.strftime('%Y-%m-%d')
        next_date_str = (d + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        day_frames = []
        try:
            day_frames.append(read_trades(str(TRADES), date=date_str, coins=[coin]))
        except ValueError:
            continue
        try:
            day_frames.append(read_trades(str(TRADES), date=next_date_str, coins=[coin]))
        except ValueError:
            pass
        df_d = pd.concat(day_frames, ignore_index=True)
        window_start = d + pd.Timedelta(hours=6)
        window_end = window_start + pd.Timedelta(days=1)
        df_d = df_d[(df_d['time'] >= window_start) & (df_d['time'] < window_end)]
        train_frames.append(df_d)
    train_pool = pd.concat(train_frames, ignore_index=True)

    A, k, _, _, r2 = fit_kappa_A(train_pool)
    ref_price = train_pool['px'].median()
    gamma = ETA[coin]
    log(f"  A={A:.2f}, k={k:.6f}, R^2={r2:.3f}, gamma={gamma:.2e}, ref_price=${ref_price:,.2f}")

    for d in test_days:
        date_str = d.strftime('%Y-%m-%d')
        day_sigma_rel = day_agg[(day_agg['trading_day'] == d) & (day_agg['coin'] == coin)]['realized_vol'].iloc[0]
        day_sigma = day_sigma_rel * ref_price
        try:
            bt_fin = run_as_backtest(date_str, coin, A, k, gamma, day_sigma, lot_size=LOT_SIZES[coin])
            bt_inf = run_as_backtest_infinite(date_str, coin, A, k, gamma, day_sigma, lot_size=LOT_SIZES[coin])
        except (ValueError, IndexError) as e:
            log(f"  {date_str}: skipped ({e})")
            continue
        if bt_fin.empty or bt_inf.empty:
            continue
        row = {
            'coin': coin, 'date': date_str, 'A': A, 'k': k, 'gamma': gamma,
            'finite_mean_spread': bt_fin['spread'].mean(),
            'finite_mean_abs_inventory': bt_fin['inventory'].abs().mean(),
            'finite_final_equity': bt_fin['mtm_equity'].iloc[-1],
            'infinite_mean_spread': bt_inf['spread'].mean(),
            'infinite_mean_abs_inventory': bt_inf['inventory'].abs().mean(),
            'infinite_final_equity': bt_inf['mtm_equity'].iloc[-1],
        }
        results.append(row)
        log(f"  {date_str}: finite spread=${row['finite_mean_spread']:.2f} equity=${row['finite_final_equity']:.2f} | "
            f"infinite spread=${row['infinite_mean_spread']:.2f} equity=${row['infinite_final_equity']:.2f}")

results_df = pd.DataFrame(results)
results_df.to_csv(PROC / 'as_benchmark_infinite_results.csv', index=False)
log(f"\nSaved as_benchmark_infinite_results.csv ({len(results_df)} rows)")

log("\n" + "=" * 70)
log("SUMMARY BY COIN (out-of-sample, high-volatility test days)")
log("=" * 70)
summary = results_df.groupby('coin').agg(
    n_days=('date', 'count'),
    finite_mean_spread=('finite_mean_spread', 'mean'),
    infinite_mean_spread=('infinite_mean_spread', 'mean'),
    finite_mean_final_equity=('finite_final_equity', 'mean'),
    infinite_mean_final_equity=('infinite_final_equity', 'mean'),
    finite_pct_profitable=('finite_final_equity', lambda x: (x > 0).mean()),
    infinite_pct_profitable=('infinite_final_equity', lambda x: (x > 0).mean()),
)
log(summary.to_string())

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, coin in zip(axes, COINS):
    sub = results_df[results_df['coin'] == coin].sort_values('date')
    x = np.arange(len(sub))
    w = 0.35
    ax.bar(x - w/2, sub['finite_final_equity'], width=w, label='finite-horizon', color='#2980B9', alpha=0.85)
    ax.bar(x + w/2, sub['infinite_final_equity'], width=w, label='infinite-horizon', color='#E67E22', alpha=0.85)
    ax.axhline(0, color='gray', lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(sub['date'], rotation=45, ha='right')
    ax.set_title(coin)
    if coin == COINS[0]:
        ax.set_ylabel('final mark-to-market equity (USD)')
        ax.legend(frameon=False, fontsize=8)
fig.suptitle('AS Benchmark: Finite- vs. Infinite-Horizon Out-of-Sample P&L', y=1.03)
plt.tight_layout()
plt.savefig(FIG_DIR / '16_as_finite_vs_infinite.png')
log("saved 16_as_finite_vs_infinite.png")
