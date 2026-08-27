"""
Report 02 addition, per the professor's feedback: "produce the same figure but instead of the
spread you put the bid and ask quotes vs the best bid/asks from the data, something like
figure 8 of report 0." Companion to as_vs_real_mm_spread.py's spread-WIDTH comparison (Fig. 14):
this instead plots individual quote price LEVELS over time -- the AS model's own bid and ask
against the real market's best bid and best ask, reconstructed from book_diffs (Report 00,
Section on LOB reconstruction; Fig. 8's style).

Same three representative day/coin pairs as as_vs_real_mm_spread.py: BTC 2025-12-17 (its only
losing day), ETH 2025-12-10 (largest loss), SOL 2025-12-09 (previously diagnosed in detail).
Real best bid/ask comes from data/processed/lob_snapshots/{date}_{coin}.parquet (30-second
snapshots, built by lob_reconstruction_full.py --pairs). AS's own bid/ask comes from running
the same event-driven backtest as the benchmark itself (as_benchmark_pilot.run_as_backtest),
snapshotted at the same 30-second cadence for a like-for-like comparison.

Run from repo root -- fast, reads only the pre-built LOB snapshot parquets and re-runs one
day's backtest per coin (a few seconds each).
"""

import sys
import time
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent.parent
TRADES = REPO / 'data' / 'trades'
PROC = REPO / 'data' / 'processed'
LOB_SNAPSHOTS = PROC / 'lob_snapshots'
FIG_DIR = REPO / 'figures' / 'order_flow'

sys.path.insert(0, str(REPO))

import pandas as pd
from src.data.read_data import read_trades
from src.research.benchmark.as_benchmark_pilot import run_as_backtest
from src.research.benchmark.as_vs_real_mm_spread import COIN_PARAMS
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


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


day_agg = pd.read_parquet(PROC / 'of_trading_days.parquet')
# must match as_benchmark_full.py's LOT_SIZES -- run_as_backtest's default lot_size (0.01, BTC's
# own value) would otherwise silently apply to ETH and SOL too, understating their inventory
# accumulation and therefore the reservation-price skew this figure is meant to show correctly
LOT_SIZES = {'BTC': 0.01, 'ETH': 0.1, 'SOL': 2.0}

results = {}
for coin, p in COIN_PARAMS.items():
    date, A, k, eta = p['date'], p['A'], p['K'], p['ETA']
    log(f"{coin} {date}")

    snap = pd.read_parquet(LOB_SNAPSHOTS / f'{date}_{coin}.parquet')
    snap = snap.set_index('tick_time')

    day_sigma_rel = day_agg[(day_agg['trading_day'] == pd.Timestamp(date)) &
                             (day_agg['coin'] == coin)]['realized_vol'].iloc[0]
    ref_trades = read_trades(str(TRADES), date=date, coins=[coin])
    ref_price = ref_trades['px'].median()
    day_sigma = day_sigma_rel * ref_price

    bt = run_as_backtest(date, coin, A, k, eta, day_sigma, lot_size=LOT_SIZES[coin],
                          snapshot_s=30).set_index('time')

    results[coin] = dict(date=date, real_bid=snap['bid_px_0'], real_ask=snap['ask_px_0'],
                          as_bid=bt['bid'], as_ask=bt['ask'])

fig, axes = plt.subplots(3, 1, figsize=(9, 11))
for ax, coin in zip(axes, COIN_PARAMS):
    r = results[coin]
    ax.plot(r['real_bid'].index, r['real_bid'], color='#5DA5DA', linewidth=1.0, label='real best bid')
    ax.plot(r['real_ask'].index, r['real_ask'], color='#2C6FA8', linewidth=1.0, label='real best ask')
    ax.plot(r['as_bid'].index, r['as_bid'], color='#F0A868', linewidth=1.0, linestyle='--', label='AS bid')
    ax.plot(r['as_ask'].index, r['as_ask'], color='#C0642E', linewidth=1.0, linestyle='--', label='AS ask')
    ax.set_ylabel('price (USD)')
    ax.set_title(f'{coin} {r["date"]}: AS quoted bid/ask vs.\\ real market best bid/ask')
    ax.legend(loc='upper left', frameon=False, fontsize=8)
axes[-1].set_xlabel('time (UTC)')

fig.tight_layout()
out = FIG_DIR / '15_as_quotes_vs_market.png'
fig.savefig(out)
log(f"saved {out}")
