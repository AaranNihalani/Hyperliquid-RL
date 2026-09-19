"""
Report 01 revision: redefine the trading day as 6:00 UTC to 6:00 UTC (not per-coin volume
troughs, not UTC midnight), exclude weekends, flag suspect holiday dates, and classify the
remaining weekdays into volatility terciles at the day level (not hour level).

Reuses of_hourly.parquet (already extracted, no raw re-parsing needed): variance is additive,
so day-level realized vol = sqrt(sum of hourly realized_vol^2) over the 6am-6am window is exact,
not an approximation.

Run from repo root.
"""

import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent.parent
PROC = REPO / 'data' / 'processed'

import numpy as np
import pandas as pd
from scipy import stats

hourly = pd.read_parquet(PROC / 'of_hourly.parquet')
hourly['date'] = pd.to_datetime(hourly['date'])

# Trading day = 6:00 UTC to 6:00 UTC, labeled by its start date. Hour h belongs to the trading
# day starting at (date) if h>=6, else the trading day starting at (date - 1 day).
hourly['trading_day'] = np.where(
    hourly['hour'] >= 6, hourly['date'], hourly['date'] - pd.Timedelta(days=1)
)
hourly['trading_day'] = pd.to_datetime(hourly['trading_day'])

# Only fully-covered trading days: both the (date, hours>=6) half and the (date+1, hours<6) half
# must be present. This drops the partial day at each end of the raw calendar range.
day_hour_counts = hourly.groupby(['trading_day', 'coin']).size()
full_days = day_hour_counts[day_hour_counts == 24].reset_index()['trading_day'].unique()
hourly_full = hourly[hourly['trading_day'].isin(full_days)].copy()

print(f"Trading days with full 6am-6am coverage: {sorted(pd.Series(full_days).dt.date.astype(str))}")
print(f"Total: {len(full_days)} trading days")

# Day-level aggregates: variance is additive across hours, so day_vol = sqrt(sum(hour_vol^2))
day_agg = hourly_full.groupby(['trading_day', 'coin']).agg(
    trade_count=('trade_count', 'sum'),
    notional=('notional', 'sum'),
    realized_vol=('realized_vol', lambda x: np.sqrt((x ** 2).sum())),
).reset_index()
day_agg['dow'] = day_agg['trading_day'].dt.dayofweek  # 0=Mon .. 6=Sun
day_agg['dow_name'] = day_agg['trading_day'].dt.day_name()

print(f"\nDay-of-week distribution (trading days, all coins pooled 1x each date):")
print(day_agg[day_agg['coin'] == 'BTC'].groupby('dow_name').size().reindex(
    ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']))

# ---------------------------------------------------------------------------
# Exclude weekends
# ---------------------------------------------------------------------------
weekday_agg = day_agg[day_agg['dow'] < 5].copy()
print(f"\nWeekday trading days: {weekday_agg['trading_day'].nunique()} (expected 22)")
# The three suspect holiday days (Report 01 Section 5: bottom third of both volume and volatility on every
# coin) are excluded from the tercile classification, leaving the 19-day clean universe.
EXCLUDED_HOLIDAYS = pd.to_datetime(['2025-12-24', '2025-12-25', '2025-12-30'])
weekday_agg = weekday_agg[~weekday_agg['trading_day'].isin(EXCLUDED_HOLIDAYS)].copy()
print(f"Clean trading days after excluding the holiday days: {weekday_agg['trading_day'].nunique()} (expected 19)")

# ---------------------------------------------------------------------------
# Special-day check: Dec 24, 25, 31 (and the trading day started on those dates)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("SPECIAL-DAY CHECK (Dec 24, 25, 31)")
print("=" * 70)
special_dates = ['2025-12-24', '2025-12-25', '2025-12-31']
for coin in ['BTC', 'ETH', 'SOL']:
    sub = day_agg[day_agg['coin'] == coin].set_index('trading_day')
    print(f"\n{coin}: trading-day notional volume, percentile rank within the month")
    ranks = sub['notional'].rank(pct=True)
    for d in special_dates:
        d_ts = pd.Timestamp(d)
        if d_ts in sub.index:
            print(f"  {d} (start, {sub.loc[d_ts, 'dow_name']}): notional=${sub.loc[d_ts,'notional']/1e6:.1f}M, "
                  f"percentile={ranks.loc[d_ts]:.1%}, vol={sub.loc[d_ts,'realized_vol']:.5f} "
                  f"(vol percentile={sub['realized_vol'].rank(pct=True).loc[d_ts]:.1%})")
        else:
            print(f"  {d}: not a covered trading-day start (falls inside an adjacent trading day)")

# ---------------------------------------------------------------------------
# Day-level volatility terciles (weekdays only)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("DAY-LEVEL VOLATILITY TERCILES (weekdays only, per coin)")
print("=" * 70)
tercile_labels = ['low', 'med', 'high']
all_terciles = []
for coin in ['BTC', 'ETH', 'SOL']:
    sub = weekday_agg[weekday_agg['coin'] == coin].copy()
    sub['vol_tercile'] = pd.qcut(sub['realized_vol'], 3, labels=tercile_labels)
    print(f"\n{coin} ({len(sub)} weekdays):")
    print(sub.groupby('vol_tercile', observed=True)[['realized_vol']].agg(['count', 'min', 'max']))
    all_terciles.append(sub[['trading_day', 'coin', 'realized_vol', 'vol_tercile']])

terciles_df = pd.concat(all_terciles, ignore_index=True)
terciles_df.to_parquet(PROC / 'of_day_volatility_terciles.parquet')
day_agg.to_parquet(PROC / 'of_trading_days.parquet')
print(f"\nSaved of_day_volatility_terciles.parquet ({len(terciles_df)} rows) "
      f"and of_trading_days.parquet ({len(day_agg)} rows)")
