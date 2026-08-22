"""
Order-flow regime pilot: validates the periodicity, volatility, and autocorrelation
methodology for Report 01 on a single day (BTC, 2025-12-15) before committing to a
full-month x 3-coin run. Mirrors the pilot-before-scale pattern used for market maker
identification (market_makers.py).

Validates:
  - hourly volume/trade-count aggregation logic
  - realized volatility from 1-min log returns
  - trade-sign autocorrelation + power-law exponent fit (Barone & Lillo methodology)

Run from repo root.
"""

import sys
import time
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO   = Path(__file__).resolve().parent.parent.parent.parent
TRADES = REPO / 'data' / 'trades'

sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
from src.data.read_data import read_trades

DATE = '2025-12-15'
COIN = 'BTC'


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


log(f"Loading {COIN} trades for {DATE}...")
df = read_trades(str(TRADES), date=DATE, coins=[COIN])
df = df.sort_values('time', kind='mergesort').reset_index(drop=True)
log(f"  {len(df):,} trades")

# ---------------------------------------------------------------------------
# Hourly aggregation (periodicity / trough methodology)
# ---------------------------------------------------------------------------
df['notional'] = df['px'] * df['sz']
df['hour'] = df['time'].dt.hour
hourly = df.groupby('hour').agg(trade_count=('px', 'size'), notional=('notional', 'sum'))
log("Hourly trade count / notional volume:")
log(hourly.to_string())

# ---------------------------------------------------------------------------
# Realized volatility from 1-min log returns
# ---------------------------------------------------------------------------
px_1m = df.set_index('time')['px'].resample('1min').last().ffill()
logret_1m = np.log(px_1m).diff().dropna()
hourly_rv = (logret_1m ** 2).groupby(logret_1m.index.hour).sum().pow(0.5)
log("Hourly realized volatility (sqrt sum of squared 1-min log returns):")
log(hourly_rv.to_string())

# ---------------------------------------------------------------------------
# Trade-sign autocorrelation + power-law exponent fit
# ---------------------------------------------------------------------------
sign = np.where(df['side'].values == 'B', 1.0, -1.0)
n = len(sign)
sign_c = sign - sign.mean()
var = (sign_c ** 2).sum()

MAX_LAG = 5000
acf = np.empty(MAX_LAG)
for lag in range(1, MAX_LAG + 1):
    acf[lag - 1] = (sign_c[:-lag] * sign_c[lag:]).sum() / var

# Standard significance bound for ACF of an n-sample series
sig_bound = 2 / np.sqrt(n)
log(f"Trade count: {n:,}, significance bound (2/sqrt(n)): {sig_bound:.5f}")
log(f"ACF at lag 1/2/5/10/50/100/500/1000/5000: "
    f"{acf[0]:.4f} / {acf[1]:.4f} / {acf[4]:.4f} / {acf[9]:.4f} / "
    f"{acf[49]:.4f} / {acf[99]:.4f} / {acf[499]:.4f} / {acf[999]:.4f} / {acf[4999]:.4f}")

# Fit power law log(ACF) = log(A) - gamma*log(lag) over the range where ACF is
# positive and above the significance bound (standard truncation in this literature).
lags = np.arange(1, MAX_LAG + 1)
valid = (acf > sig_bound)
# require contiguous-from-lag-1 validity (stop at first insignificant lag)
first_invalid = np.argmax(~valid) if not valid.all() else MAX_LAG
fit_range = slice(0, max(first_invalid, 2))
log(f"Contiguous significant range: lag 1 to {first_invalid}")

log_lag = np.log(lags[fit_range])
log_acf = np.log(acf[fit_range])
slope, intercept = np.polyfit(log_lag, log_acf, 1)
gamma = -slope
pred = slope * log_lag + intercept
ss_res = ((log_acf - pred) ** 2).sum()
ss_tot = ((log_acf - log_acf.mean()) ** 2).sum()
r2 = 1 - ss_res / ss_tot
log(f"Power-law fit: gamma = {gamma:.3f}, R^2 = {r2:.3f}, n_lags_fit = {first_invalid}")

log("")
log("PILOT COMPLETE")
