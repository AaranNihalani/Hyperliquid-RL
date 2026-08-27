"""
Diagnose why the AS benchmark loses money on every SOL out-of-sample test day (0/6 profitable),
using the worst day (2025-12-09) as the example. Reuses the train-fitted kappa/A and the
per-coin, day-average-calibrated eta from as_benchmark_full.py's corrected run (logged:
A=13391826.55, k=55.330967, eta=5.385778e-03, calibrated so the model's spread averaged over a
full trading day matches SOL's own real median MM spread -- see as_eta_calibration.py) -- no
re-pooling needed, single-day backtest only takes ~20-30s. Loads both the trading day's own
calendar date and date+1 (the 6:00-UTC trading day spans two calendar-date files), matching the
fix already applied to as_benchmark_pilot.py/as_benchmark_full.py.

Checks two things: (1) fill balance (buy vs sell), (2) adverse selection -- does the mid-price
move against our position in the minute after each fill, i.e. are we systematically filled just
before the market moves further in the crossing direction?

Run from repo root.
"""

import sys
import time
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO   = Path(__file__).resolve().parent.parent.parent.parent
TRADES = REPO / 'data' / 'trades'
PROC   = REPO / 'data' / 'processed'

sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
from src.data.read_data import read_trades

DATE = '2025-12-09'
COIN = 'SOL'
A, K, ETA = 13391826.552866379, 55.330966799868904, 9.761214e-03  # eta recalibrated on the
# 169-candidate (top-1%) set, as_eta_calibration.py rerun
LOT_SIZE = 2.0


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


log(f"Loading {COIN} trades for {DATE}...")
next_date = (pd.Timestamp(DATE) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
frames = [read_trades(str(TRADES), date=DATE, coins=[COIN])]
try:
    frames.append(read_trades(str(TRADES), date=next_date, coins=[COIN]))
except ValueError:
    pass
df = pd.concat(frames, ignore_index=True)
df = df.sort_values('time', kind='mergesort').reset_index(drop=True)

day_agg = pd.read_parquet(PROC / 'of_trading_days.parquet')
day_sigma_rel = day_agg[(day_agg['trading_day'] == pd.Timestamp(DATE)) & (day_agg['coin'] == COIN)]['realized_vol'].iloc[0]
ref_price = df['px'].median()
day_sigma = day_sigma_rel * ref_price
log(f"ref_price=${ref_price:.2f}, day_sigma=${day_sigma:.4f}")

day_start = pd.Timestamp(DATE) + pd.Timedelta(hours=6)
day_end = day_start + pd.Timedelta(days=1)
df = df[(df['time'] >= day_start) & (df['time'] < day_end)].reset_index(drop=True)

q, cash, mid = 0.0, 0.0, df['px'].iloc[0]
fills = []  # (time, side, fill_price, mid_at_fill)

for row in df.itertuples(index=False):
    t, px = row.time, row.px
    time_left_frac = max((day_end - t).total_seconds(), 0) / 86400.0
    r = mid - q * ETA * (day_sigma ** 2) * time_left_frac
    spread = ETA * (day_sigma ** 2) * time_left_frac + (2 / ETA) * np.log(1 + ETA / K)
    bid, ask = r - spread / 2, r + spread / 2

    if px <= bid:
        q += LOT_SIZE; cash -= bid * LOT_SIZE
        fills.append({'time': t, 'side': 'buy', 'fill_px': bid, 'mid_at_fill': mid})
    elif px >= ask:
        q -= LOT_SIZE; cash += ask * LOT_SIZE
        fills.append({'time': t, 'side': 'sell', 'fill_px': ask, 'mid_at_fill': mid})
    mid = px

fills_df = pd.DataFrame(fills)
log(f"Total fills: {len(fills_df)} ({(fills_df['side']=='buy').sum()} buy, "
    f"{(fills_df['side']=='sell').sum()} sell)")
log(f"Final inventory: {q:.2f}, final cash: {cash:.2f}, final mtm equity: {cash+q*mid:.2f}")

# Adverse selection check: mid-price 60s after each fill, vs the fill price itself.
# For a BUY fill, adverse selection means mid tends to be LOWER 60s later (we bought right
# before a drop). For a SELL fill, adverse selection means mid tends to be HIGHER 60s later.
mid_series = df.set_index('time')['px']
future_mid = []
for t in fills_df['time']:
    window = mid_series.loc[t:t + pd.Timedelta(seconds=60)]
    future_mid.append(window.iloc[-1] if len(window) else np.nan)
fills_df['mid_60s_later'] = future_mid
fills_df['adverse_move'] = np.where(
    fills_df['side'] == 'buy',
    fills_df['fill_px'] - fills_df['mid_60s_later'],   # positive = bought too high (price fell after)
    fills_df['mid_60s_later'] - fills_df['fill_px'],   # positive = sold too low (price rose after)
)
log(f"\nAdverse-selection check (positive = systematically on the wrong side after 60s):")
log(f"  Mean adverse move: {fills_df['adverse_move'].mean():.4f} USD "
    f"({fills_df['adverse_move'].mean()/ref_price*1e4:.2f} bps of price)")
log(f"  Fraction of fills with adverse move > 0: {(fills_df['adverse_move']>0).mean():.1%}")
log(f"  Mean half-spread captured per fill (fill_px vs mid_at_fill): "
    f"{(fills_df['fill_px']-fills_df['mid_at_fill']).abs().mean():.4f} USD")

log(f"\nComparison: mean half-spread captured ({(fills_df['fill_px']-fills_df['mid_at_fill']).abs().mean():.4f}) "
    f"vs mean adverse move over next 60s ({fills_df['adverse_move'].mean():.4f})")
