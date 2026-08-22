"""
Order-flow regime characterization — full scope: all 3 coins, full month
(configs/base.yaml's data.date_start/date_end), parallelized across days.

Methodology validated in order_flow_pilot.py (BTC, 2025-12-15): hourly volume/trade-count
aggregation, 1-min realized volatility, trade-sign autocorrelation with a power-law exponent
fit over the range where the ACF stays above the standard 2/sqrt(n) significance bound
(Barone & Lillo's order-flow-autocorrelation methodology, papers/Impact and Adverse Selection
on Hyperliquid.pdf).

Two independent phases, each written incrementally so a partial run is not lost:
  Phase A (trades, light): per (date, coin) hourly trade_count/notional/realized_vol, plus
    the daily trade-sign ACF power-law fit (gamma, R^2, significant-lag count).
  Phase B (order_statuses, heavy): per (date, coin) per-minute total event count (every
    open/cancel/fill/reject record), the standard message-intensity measure -- this is the
    expensive pass (order_statuses is ~38GB gz for the month, vs ~6.3GB gz for trades).

Run from repo root. Expect Phase B to be the long-running part; size N_WORKERS the same way
market_makers_full.py did (profile one day with /usr/bin/time -v, then pick a worker count
that keeps worst-case RSS well under the box's available memory).
"""

import sys
import time
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO    = Path(__file__).resolve().parent.parent.parent.parent
DATA    = REPO / 'data'
ORDERS  = DATA / 'order_statuses'
TRADES  = DATA / 'trades'
MAPDIR  = DATA / 'mapdir'
OUT_DIR = REPO / 'data' / 'processed'
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO))

import yaml
import numpy as np
import pandas as pd
from src.data.read_data import read_orders, read_trades

CONFIG     = yaml.safe_load(open(REPO / 'configs' / 'base.yaml'))
COINS      = CONFIG['data']['coins']
DATE_START = CONFIG['data']['date_start']
DATE_END   = CONFIG['data']['date_end']
DATES      = [d.strftime('%Y-%m-%d') for d in pd.date_range(DATE_START, DATE_END)]

N_WORKERS_TRADES = 16  # measured peak RSS ~2.1GB/day-worker (all 3 coins) -- profiled empirically
N_WORKERS_ORDERS  = 12  # measured peak RSS ~7.75GB/day-worker (ts-only columns, all 3 coins);
                        # worst case ~93GB on this 251GB box, well within budget

MAX_LAG = 5000  # trade-sign ACF lag ceiling (event-time, i.e. number of trades) -- pilot showed
                # BTC 2025-12-15 decays below significance around lag ~2200, well inside this ceiling


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Phase A: trades -- hourly aggregation, realized vol, sign-ACF power-law fit
# ---------------------------------------------------------------------------

def acf_power_law_fit(sign, max_lag=MAX_LAG):
    n = len(sign)
    sign_c = sign - sign.mean()
    var = (sign_c ** 2).sum()
    if var == 0 or n < max_lag * 2:
        return None

    acf = np.empty(max_lag)
    for lag in range(1, max_lag + 1):
        acf[lag - 1] = (sign_c[:-lag] * sign_c[lag:]).sum() / var

    sig_bound = 2 / np.sqrt(n)
    valid = acf > sig_bound
    first_invalid = int(np.argmax(~valid)) if not valid.all() else max_lag
    if first_invalid < 5:
        return None  # too few significant lags to fit a stable exponent

    lags = np.arange(1, first_invalid + 1)
    log_lag = np.log(lags)
    log_acf = np.log(acf[:first_invalid])
    slope, intercept = np.polyfit(log_lag, log_acf, 1)
    pred = slope * log_lag + intercept
    ss_res = ((log_acf - pred) ** 2).sum()
    ss_tot = ((log_acf - log_acf.mean()) ** 2).sum()
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return {
        'gamma': -slope, 'r2': r2, 'n_sig_lags': first_invalid,
        'n_trades': n, 'acf_lag1': acf[0],
    }


def process_day_trades(date):
    t0 = time.time()
    hourly_rows, acf_rows = [], []

    for coin in COINS:
        try:
            df = read_trades(str(TRADES), date=date, coins=[coin])
        except ValueError:
            continue
        df = df.sort_values('time', kind='mergesort').reset_index(drop=True)

        df['notional'] = df['px'] * df['sz']
        df['hour'] = df['time'].dt.hour
        hourly = df.groupby('hour').agg(trade_count=('px', 'size'), notional=('notional', 'sum'))

        px_1m = df.set_index('time')['px'].resample('1min').last().ffill()
        logret_1m = np.log(px_1m).diff().dropna()
        hourly_rv = (logret_1m ** 2).groupby(logret_1m.index.hour).sum().pow(0.5)

        for h in range(24):
            hourly_rows.append({
                'date': date, 'coin': coin, 'hour': h,
                'trade_count': int(hourly['trade_count'].get(h, 0)),
                'notional': float(hourly['notional'].get(h, 0.0)),
                'realized_vol': float(hourly_rv.get(h, np.nan)),
            })

        sign = np.where(df['side'].values == 'B', 1.0, -1.0)
        fit = acf_power_law_fit(sign)
        if fit is not None:
            acf_rows.append({'date': date, 'coin': coin, **fit})

    log(f"  [trades] {date}: {time.time() - t0:.1f}s")
    return pd.DataFrame(hourly_rows), pd.DataFrame(acf_rows)


# ---------------------------------------------------------------------------
# Phase B: order_statuses -- per-minute total event count (message intensity)
# ---------------------------------------------------------------------------

def process_day_orders(date):
    t0 = time.time()
    rows = []
    for coin in COINS:
        try:
            orders = read_orders(
                str(ORDERS), str(MAPDIR), date=date, coin=coin.lower(),
                columns=['ts'], apply_labels=False,
            )
        except ValueError:
            continue
        ts = pd.to_datetime(orders['ts'].values.astype('int64'))
        minute_counts = pd.Series(1, index=ts).resample('1min').sum()
        for minute, count in minute_counts.items():
            rows.append({'date': date, 'coin': coin, 'minute': minute, 'event_count': int(count)})

    log(f"  [orders] {date}: {time.time() - t0:.1f}s")
    return pd.DataFrame(rows)


def main():
    log("=" * 70)
    log("PHASE A: trades (hourly aggregation, realized vol, sign-ACF fit)")
    log("=" * 70)
    log(f"Dates: {DATES[0]} .. {DATES[-1]}, coins: {COINS}, workers: {N_WORKERS_TRADES}")

    hourly_frames, acf_frames = [], []
    with ProcessPoolExecutor(max_workers=N_WORKERS_TRADES) as ex:
        futures = {ex.submit(process_day_trades, d): d for d in DATES}
        for i, fut in enumerate(as_completed(futures), 1):
            h, a = fut.result()
            hourly_frames.append(h)
            acf_frames.append(a)
            log(f"  progress: {i}/{len(DATES)} days")

    hourly_df = pd.concat(hourly_frames, ignore_index=True)
    acf_df = pd.concat(acf_frames, ignore_index=True)
    hourly_df.to_parquet(OUT_DIR / 'of_hourly.parquet')
    acf_df.to_parquet(OUT_DIR / 'of_daily_acf_fit.parquet')
    log(f"Saved of_hourly.parquet ({len(hourly_df):,} rows) and "
        f"of_daily_acf_fit.parquet ({len(acf_df):,} rows)")

    log("=" * 70)
    log("PHASE B: order_statuses (per-minute message-intensity counts)")
    log("=" * 70)
    log(f"Dates: {DATES[0]} .. {DATES[-1]}, coins: {COINS}, workers: {N_WORKERS_ORDERS}")

    minute_frames = []
    with ProcessPoolExecutor(max_workers=N_WORKERS_ORDERS) as ex:
        futures = {ex.submit(process_day_orders, d): d for d in DATES}
        for i, fut in enumerate(as_completed(futures), 1):
            minute_frames.append(fut.result())
            log(f"  progress: {i}/{len(DATES)} days")

    minute_df = pd.concat(minute_frames, ignore_index=True)
    minute_df.to_parquet(OUT_DIR / 'of_minute_intensity.parquet')
    log(f"Saved of_minute_intensity.parquet ({len(minute_df):,} rows)")

    log("")
    log("ORDER FLOW REGIME EXTRACTION COMPLETE")


if __name__ == '__main__':
    main()
