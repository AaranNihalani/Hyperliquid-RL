"""
Report 02 correction: how should the Avellaneda-Stoikov risk-aversion parameter eta be set
per coin? The original design picked eta_BTC=1e-5 by matching the model's own spread to one
BTC candidate's observed real quoted spread ($64.82, Report 02 Section 7.1), then propagated
it to ETH/SOL by an algebraic rule (eta_coin = eta_BTC * price_BTC/price_coin).

That rule does not hold up under scrutiny: working through what it would actually take for a
FIXED eta to represent a comparable risk preference across coins (given each coin's lot size,
0.01 BTC / 0.1 ETH / 2.0 SOL, was chosen to keep dollar notional per lot roughly comparable,
which makes lot size implicitly proportional to 1/price) shows the correct compensating
relationship depends on which quantity is held invariant across coins -- dollar skew vs.
percentage-of-price skew give DIFFERENT scaling laws (1/price*sigma^2 vs 1/price^2*sigma^2),
and there is no clean way to decide between them from first principles alone.

The actual robust fix: stop deriving a scaling LAW at all, and instead calibrate eta
independently per coin, matching the model's own spread to that coin's OWN real observed
market-maker spread, solved numerically (no assumed proportionality). This sidesteps the
scaling ambiguity entirely.

A second issue surfaced on review: matching only the model's start-of-day (T-t=1) point to a
whole-day real-spread statistic systematically undershoots, since the model's spread decays
linearly toward a floor over the rest of the day. The calibration target below is the model's
spread AVERAGED OVER THE FULL TRADING DAY, not its start-of-day peak, matched against that
coin's real median spread.

Reference spread per coin: median quoted spread (own_ask - own_bid) across every Report 00
candidate for that coin with a live two-sided quote, on 2025-12-11 -- a medium-volatility day for
all three coins simultaneously (not a high-vol test day for any of them, so this calibration
step cannot leak test-set information), reconstructed the same way as in the episode and spread
comparison pipelines elsewhere in this project.

Run from repo root -- reads a full day of book_diffs for all 3 coins, heaviest for BTC.
"""

import sys
import time
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent.parent
DATA = REPO / 'data'
TRADES = DATA / 'trades'
ORDERS = DATA / 'order_statuses'
BOOKDIFFS = DATA / 'book_diffs'
MAPDIR = DATA / 'mapdir'
PROC = DATA / 'processed'

sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from src.data.read_data import read_trades, read_orders, read_book_diffs

DATE = '2025-12-11'
next_date = '2025-12-12'
day_start = pd.Timestamp(DATE) + pd.Timedelta(hours=6)
day_end = day_start + pd.Timedelta(days=1)

# already-fitted k/A per coin (train-pooled, from as_benchmark_full.py's corrected run)
FITTED = {
    'BTC': dict(A=42312.70912372557, k=0.1540479806920967),
    'ETH': dict(A=1210138.8880018585, k=2.976649268511238),
    'SOL': dict(A=13391826.552866379, k=55.330966799868904),
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


candidates = pd.read_csv(PROC / 'market_maker_candidates.csv')
terciles = pd.read_parquet(PROC / 'of_day_volatility_terciles.parquet')

results = {}
for coin in ['BTC', 'ETH', 'SOL']:
    t0 = time.time()
    addrs = set(candidates.loc[candidates['coin'] == coin, 'address'])
    log(f"{coin}: {len(addrs)} candidates")

    tr_frames = [read_trades(str(TRADES), date=DATE, coins=[coin])]
    try:
        tr_frames.append(read_trades(str(TRADES), date=next_date, coins=[coin]))
    except ValueError:
        pass
    trades = pd.concat(tr_frames, ignore_index=True)
    trades = trades[(trades['time'] >= day_start) & (trades['time'] < day_end)]
    trades = trades.sort_values('time', kind='mergesort').reset_index(drop=True)
    ref_price = trades['px'].median()

    day_sigma_rel = terciles[(terciles['trading_day'] == pd.Timestamp(DATE)) &
                              (terciles['coin'] == coin)]['realized_vol'].iloc[0]
    day_sigma = day_sigma_rel * ref_price

    order_frames = []
    for d in [DATE, next_date]:
        try:
            order_frames.append(read_orders(str(ORDERS), str(MAPDIR), date=d, coin=coin.lower(),
                                             columns=['ts', 'oid'], apply_labels=False))
        except ValueError:
            continue
    orders = pd.concat(order_frames, ignore_index=True)

    bd_frames = []
    for d, hours in [(DATE, range(6, 24)), (next_date, range(0, 6))]:
        for h in hours:
            try:
                bd_h = read_book_diffs(str(BOOKDIFFS), date=d, hour=h, coins=[coin])
            except ValueError:
                continue
            bd_h = bd_h[bd_h['user'].isin(addrs) & (bd_h['diff_type'] == 'new')]
            if len(bd_h):
                bd_frames.append(bd_h)
    quotes = pd.concat(bd_frames, ignore_index=True)
    log(f"  {coin}: {len(quotes):,} candidate quote events, {time.time()-t0:.1f}s")

    relevant_oids = set(quotes['oid'].unique())
    ts_orders = orders[orders['oid'].isin(relevant_oids)]
    open_ts = ts_orders.sort_values('ts', kind='mergesort').groupby('oid')['ts'].first()
    quotes['ts'] = pd.to_datetime(quotes['oid'].map(open_ts).astype('int64'))
    quotes = quotes.dropna(subset=['ts'])

    ticks = pd.date_range(day_start, day_end, freq='30s', inclusive='left')
    spreads = {}
    for addr in addrs & set(quotes['user'].unique()):
        addr_quotes = quotes[quotes['user'] == addr]
        bids = addr_quotes[addr_quotes['side'] == 'B'].groupby('ts')['px'].last()
        asks = addr_quotes[addr_quotes['side'] == 'A'].groupby('ts')['px'].last()
        own_bid = bids.reindex(ticks, method='ffill')
        own_ask = asks.reindex(ticks, method='ffill')
        spreads[addr] = own_ask - own_bid
    spread_df = pd.DataFrame(spreads, index=ticks)
    real_spread = spread_df.median(axis=1)
    n_quoting = spread_df.notna().sum(axis=1)
    valid = real_spread.notna() & (n_quoting >= 5)
    target_spread = real_spread[valid].median()
    bps = target_spread / ref_price * 1e4

    log(f"  {coin}: ref_price=${ref_price:,.2f}, day_sigma=${day_sigma:.4f}, "
        f"real median MM spread=${target_spread:.4f} ({bps:.1f} bps), "
        f"{time.time()-t0:.1f}s total")

    results[coin] = dict(ref_price=ref_price, day_sigma=day_sigma, target_spread=target_spread,
                          k=FITTED[coin]['k'])

# ---------------------------------------------------------------------------
# solve for eta per coin: the model's spread AVERAGED OVER THE TRADING DAY should equal
# that coin's own real median MM spread. Matching only the start-of-day (T-t=1) point, as an
# earlier version of this did, systematically undershoots: since the model's spread decays
# linearly to a floor as T-t -> 0, matching its peak to a whole-day statistic leaves the day
# average 34-39% narrower than the calibration target (checked directly: BTC's day average
# came out at $35.49 against a $58 target, ETH $1.49 against $2.30, SOL $0.073 against $0.11).
# Averaging spread = floor + eta*sigma^2*(T-t) uniformly over T-t in [0,1] gives
# floor + 0.5*eta*sigma^2, so the day-average target below uses a factor of 0.5 instead of 1.0.
# ---------------------------------------------------------------------------
log("\nSolving for eta per coin (target: model spread averaged over the trading day == real median MM spread):")
for coin, r in results.items():
    sigma, k, target = r['day_sigma'], r['k'], r['target_spread']

    def spread_gap(eta):
        model_spread = eta * (sigma ** 2) * 0.5 + (2 / eta) * np.log(1 + eta / k)
        return model_spread - target

    # bracket a wide range and solve
    eta_lo, eta_hi = 1e-10, 1.0
    try:
        eta_star = brentq(spread_gap, eta_lo, eta_hi, xtol=1e-14, rtol=1e-12)
    except ValueError:
        log(f"  {coin}: could not bracket a root in [{eta_lo},{eta_hi}] -- check bounds")
        continue
    log(f"  {coin}: eta*={eta_star:.6e} (target spread ${target:.4f}, sigma=${sigma:.4f}, k={k:.4f})")
