"""
Avellaneda-Stoikov benchmark, step 3: full train/test evaluation, per coin.

Train: pool trades from the low+medium volatility-tercile weekdays (Report 01,
data/processed/of_day_volatility_terciles.parquet) to fit kappa/A once per coin.
Test: run the backtest with those fixed, train-fitted kappa/A (but each test day's own
sigma) on every high-volatility-tercile day, out of sample.

eta is calibrated independently per coin (as_eta_calibration.py) against that coin's own real
median market-maker spread, not derived by rescaling BTC's eta by a price ratio -- that
algebraic approach assumed q's dollar exposure was price-invariant across coins, which does not
hold given each coin's own lot size already carries its own price-dependence (chosen to keep
notional roughly comparable across coins in the first place). See ETA in this file and
as_eta_calibration.py's docstring for the full derivation.

Run from repo root. Pilot-validated methodology (as_calibration_pilot.py, as_benchmark_pilot.py)
applied here at scale; expect a few minutes given per-trade event-driven backtesting across
19 days x 3 coins.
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
from scipy.optimize import curve_fit
from src.data.read_data import read_trades
from src.research.benchmark.as_calibration_pilot import fit_kappa_A
from src.research.benchmark.as_benchmark_pilot import run_as_backtest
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
# eta calibrated independently per coin (src/research/benchmark/as_eta_calibration.py), each against
# that coin's OWN real median market-maker spread on 2025-12-11 (a med-vol day for all three,
# not a test day for any of them) -- not derived by rescaling BTC's eta by a price ratio. That
# algebraic rescaling assumed q's dollar exposure was price-invariant across coins, which does
# not hold given each coin's own lot size (below) already carries its own price-dependence;
# calibrating each coin directly against its own observed spread sidesteps the ambiguity about
# which quantity should be held constant across coins entirely. See as_eta_calibration.py's
# module docstring for the full derivation.
ETA = {'BTC': 7.741985e-06, 'ETH': 1.226350e-04, 'SOL': 2.692843e-03}
LOT_SIZES = {'BTC': 0.01, 'ETH': 0.1, 'SOL': 2.0}  # roughly comparable notional per coin


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


terciles = pd.read_parquet(PROC / 'of_day_volatility_terciles.parquet')
day_agg = pd.read_parquet(PROC / 'of_trading_days.parquet')

results = []
ref_prices = {}

for coin in COINS:
    log(f"\n{'='*70}\n{coin}\n{'='*70}")
    coin_terciles = terciles[terciles['coin'] == coin]
    train_days = coin_terciles[coin_terciles['vol_tercile'].isin(['low', 'med'])]['trading_day']
    test_days = coin_terciles[coin_terciles['vol_tercile'] == 'high']['trading_day']
    log(f"Train days (low+med vol): {len(train_days)}, test days (high vol): {len(test_days)}")

    log("Pooling train-day trades for kappa/A calibration...")
    # Each 6:00-UTC trading day spans two calendar-date files (the last 6h fall on d+1); loading
    # only `d` silently drops that quarter of every training day -- caught by comparing a loaded
    # file's actual timestamp span against the window this was assumed to cover, not trusted from
    # the date arithmetic alone. Also filters each day to its own exact window: an earlier version
    # pooled whole unfiltered calendar-day files, which double-counts hours 0-6 of `d` (they
    # belong to the *previous* trading day, not this one).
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
    log(f"  pooled {len(train_pool):,} trades across {len(train_frames)} train days")

    A, k, _, _, r2 = fit_kappa_A(train_pool)
    log(f"  Fitted on train pool: A={A:.2f}, k={k:.6f}, R^2={r2:.3f}")

    ref_price = train_pool['px'].median()
    ref_prices[coin] = ref_price
    eta = ETA[coin]
    log(f"  ref_price=${ref_price:,.2f}, eta={eta:.2e} (calibrated directly against {coin}'s own real MM spread)")

    log(f"Running out-of-sample backtest on {len(test_days)} high-vol test days...")
    for d in test_days:
        date_str = d.strftime('%Y-%m-%d')
        day_sigma_rel = day_agg[(day_agg['trading_day'] == d) & (day_agg['coin'] == coin)]['realized_vol'].iloc[0]
        day_sigma = day_sigma_rel * ref_price
        try:
            bt = run_as_backtest(date_str, coin, A, k, eta, day_sigma, lot_size=LOT_SIZES[coin])
        except (ValueError, IndexError) as e:
            log(f"  {date_str}: skipped ({e})")
            continue
        if bt.empty:
            continue
        total_fills = bt['n_buy_fills'].iloc[-1] + bt['n_sell_fills'].iloc[-1]
        results.append({
            'coin': coin, 'date': date_str, 'A': A, 'k': k, 'eta': eta,
            'mean_spread': bt['spread'].mean(), 'mean_abs_inventory': bt['inventory'].abs().mean(),
            'max_abs_inventory': bt['inventory'].abs().max(), 'total_fills': total_fills,
            'final_equity': bt['mtm_equity'].iloc[-1], 'min_equity': bt['mtm_equity'].min(),
            'max_equity': bt['mtm_equity'].max(),
        })
        log(f"  {date_str}: spread=${bt['spread'].mean():.2f}, mean|q|={bt['inventory'].abs().mean():.4f}, "
            f"fills={total_fills:.0f}, final_equity=${bt['mtm_equity'].iloc[-1]:.2f}")

results_df = pd.DataFrame(results)
results_df.to_csv(PROC / 'as_benchmark_results.csv', index=False)
log(f"\nSaved as_benchmark_results.csv ({len(results_df)} rows)")

log("\n" + "=" * 70)
log("SUMMARY BY COIN (out-of-sample, high-volatility test days)")
log("=" * 70)
summary = results_df.groupby('coin').agg(
    n_days=('date', 'count'),
    mean_spread=('mean_spread', 'mean'),
    mean_abs_inv=('mean_abs_inventory', 'mean'),
    mean_final_equity=('final_equity', 'mean'),
    std_final_equity=('final_equity', 'std'),
    pct_profitable_days=('final_equity', lambda x: (x > 0).mean()),
)
log(summary.to_string())

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
for ax, coin in zip(axes, COINS):
    sub = results_df[results_df['coin'] == coin].sort_values('date')
    colors = ['#27AE60' if e > 0 else '#C0392B' for e in sub['final_equity']]
    ax.bar(sub['date'], sub['final_equity'], color=colors, alpha=0.85)
    ax.axhline(0, color='gray', lw=0.5)
    ax.set_title(coin)
    ax.tick_params(axis='x', rotation=45)
    if coin == COINS[0]:
        ax.set_ylabel('final mark-to-market equity (USD)')
fig.suptitle('AS Benchmark: Out-of-Sample P&L on High-Volatility Test Days', y=1.03)
plt.tight_layout()
plt.savefig(FIG_DIR / '13_as_oos_results.png')
log("saved 13_as_oos_results.png")
