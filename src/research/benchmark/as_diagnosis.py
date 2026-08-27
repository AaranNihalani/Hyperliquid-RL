"""
Diagnose the AS benchmark's fill mechanism on all three coins, not just SOL (the report
previously asserted a qualitative "informed-trade selection" mechanism for BTC and a "drift
following" mechanism for ETH/SOL, but only ever empirically checked SOL -- caught on review and
fixed here by running the same fill-level diagnostic for all three).

Reuses each coin's train-fitted kappa/A and 169-candidate-set-calibrated eta (as_benchmark_full.py's
corrected run), on the same representative test day already used elsewhere in Report 02 Section 8
for consistency (BTC 2025-12-17, ETH 2025-12-10, SOL 2025-12-09). Checks two things per coin:
(1) fill balance (buy vs sell), (2) adverse selection -- does the mid-price move against the
position in the minute after each fill -- and additionally, for BTC specifically, whether fills
are disproportionately from LARGE trades (the "selected by who fills you" mechanism), by
comparing the trade size that triggered each fill against that day's overall trade-size
distribution.

Run from repo root -- single-day backtests, seconds each.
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

# same representative test day per coin already used for Figs. 14/15/16 in Report 02 Section 8
COIN_PARAMS = {
    'BTC': dict(date='2025-12-17', A=42312.70912372557, K=0.1540479806920967, ETA=2.666280e-05, LOT_SIZE=0.01),
    'ETH': dict(date='2025-12-10', A=1210138.8880018585, K=2.976649268511238, ETA=3.281289e-04, LOT_SIZE=0.1),
    'SOL': dict(date='2025-12-09', A=13391826.552866379, K=55.330966799868904, ETA=9.761214e-03, LOT_SIZE=2.0),
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


for coin, p in COIN_PARAMS.items():
    date, A, K, ETA, LOT_SIZE = p['date'], p['A'], p['K'], p['ETA'], p['LOT_SIZE']
    log(f"\n{'='*60}\n{coin} {date}\n{'='*60}")

    next_date = (pd.Timestamp(date) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    frames = [read_trades(str(TRADES), date=date, coins=[coin])]
    try:
        frames.append(read_trades(str(TRADES), date=next_date, coins=[coin]))
    except ValueError:
        pass
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values('time', kind='mergesort').reset_index(drop=True)

    day_agg = pd.read_parquet(PROC / 'of_trading_days.parquet')
    day_sigma_rel = day_agg[(day_agg['trading_day'] == pd.Timestamp(date)) & (day_agg['coin'] == coin)]['realized_vol'].iloc[0]
    ref_price = df['px'].median()
    day_sigma = day_sigma_rel * ref_price

    day_start = pd.Timestamp(date) + pd.Timedelta(hours=6)
    day_end = day_start + pd.Timedelta(days=1)
    df = df[(df['time'] >= day_start) & (df['time'] < day_end)].reset_index(drop=True)
    day_median_sz = df['sz'].median()

    q, cash, mid = 0.0, 0.0, df['px'].iloc[0]
    fills = []

    for row in df.itertuples(index=False):
        t, px, sz = row.time, row.px, row.sz
        time_left_frac = max((day_end - t).total_seconds(), 0) / 86400.0
        r = mid - q * ETA * (day_sigma ** 2) * time_left_frac
        spread = ETA * (day_sigma ** 2) * time_left_frac + (2 / ETA) * np.log(1 + ETA / K)
        bid, ask = r - spread / 2, r + spread / 2

        if px <= bid:
            q += LOT_SIZE; cash -= bid * LOT_SIZE
            fills.append({'time': t, 'side': 'buy', 'fill_px': bid, 'mid_at_fill': mid, 'trigger_sz': sz})
        elif px >= ask:
            q -= LOT_SIZE; cash += ask * LOT_SIZE
            fills.append({'time': t, 'side': 'sell', 'fill_px': ask, 'mid_at_fill': mid, 'trigger_sz': sz})
        mid = px

    fills_df = pd.DataFrame(fills)
    log(f"Total fills: {len(fills_df)} ({(fills_df['side']=='buy').sum()} buy, "
        f"{(fills_df['side']=='sell').sum()} sell)")
    log(f"Final inventory: {q:.4f}, final cash: {cash:.2f}, final mtm equity: {cash+q*mid:.2f}")

    mid_series = df.set_index('time')['px']
    future_mid = []
    for t in fills_df['time']:
        window = mid_series.loc[t:t + pd.Timedelta(seconds=60)]
        future_mid.append(window.iloc[-1] if len(window) else np.nan)
    fills_df['mid_60s_later'] = future_mid
    fills_df['adverse_move'] = np.where(
        fills_df['side'] == 'buy',
        fills_df['fill_px'] - fills_df['mid_60s_later'],
        fills_df['mid_60s_later'] - fills_df['fill_px'],
    )
    log(f"Adverse-selection check (positive = systematically on the wrong side after 60s):")
    log(f"  Mean adverse move: {fills_df['adverse_move'].mean():.4f} USD "
        f"({fills_df['adverse_move'].mean()/ref_price*1e4:.2f} bps of price)")
    log(f"  Fraction of fills with adverse move > 0: {(fills_df['adverse_move']>0).mean():.1%}")
    log(f"  Mean half-spread captured per fill: "
        f"{(fills_df['fill_px']-fills_df['mid_at_fill']).abs().mean():.4f} USD")

    # "selected by who fills you": is the trade that triggers our fill larger than a typical
    # trade that day? A ratio well above 1 supports the "wide spread only crossed by large,
    # informed flow" mechanism claimed qualitatively for BTC.
    trigger_median = fills_df['trigger_sz'].median()
    log(f"  Trigger-trade size: median {trigger_median:.4f} vs. day's own median trade size "
        f"{day_median_sz:.4f} -- ratio {trigger_median/day_median_sz:.2f}x")
